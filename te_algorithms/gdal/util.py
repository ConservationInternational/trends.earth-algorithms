import contextvars
import json
import logging
import math
import os
import pathlib
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional
from xml.sax.saxutils import escape

import marshmallow_dataclass
import numpy as np
from defusedxml.ElementTree import parse
from osgeo import gdal, ogr, osr

from ..common.band_names import (
    generate_sanitized_band_names,  # noqa: F401 - re-exported
)
from ..common.checksum import file_checksum
from .land_deg.config import NODATA_VALUE
from .util_numba import _accumulate_dicts

try:
    import psutil
except ImportError:
    psutil = None

logger = logging.getLogger(__name__)

gdal.UseExceptions()

MAX_DISCOVERED_CATEGORIES = 60
STATS_SAMPLE_PIXELS = 512
VECTOR_STATS_FEATURE_LIMIT = 10000


class ContextThreadPoolExecutor(ThreadPoolExecutor):
    """ThreadPoolExecutor that runs each task in a copy of the submitter's context.

    Worker threads do not inherit ``contextvars`` by default, so callers that
    attach per-job state (for example, routing log records to a job's log
    file) would lose it inside the pool.
    """

    def submit(self, fn, /, *args, **kwargs):
        return super().submit(contextvars.copy_context().run, fn, *args, **kwargs)


def geojson_bounds(geojson: dict) -> tuple[float, float, float, float]:
    """Return (minx, miny, maxx, maxy) for GeoJSON geometries or features.

    Coordinates are returned without reprojection. Empty, unparseable, or
    non-finite geometries are rejected; topology is not validated.
    """
    geometry_type = geojson.get("type", "")
    if geometry_type == "FeatureCollection":
        geometries = [
            (feature or {}).get("geometry") for feature in geojson.get("features", [])
        ]
    elif geometry_type == "Feature":
        geometries = [geojson.get("geometry")]
    else:
        geometries = [geojson]
    envelopes = []
    for geometry in geometries:
        if not geometry:
            raise ValueError("GeoJSON contains an empty geometry.")
        ogr_geometry = ogr.CreateGeometryFromJson(json.dumps(geometry))
        if ogr_geometry is None or ogr_geometry.IsEmpty():
            raise ValueError("GeoJSON contains an invalid or empty geometry.")
        envelope = ogr_geometry.GetEnvelope()
        if not all(math.isfinite(value) for value in envelope):
            raise ValueError("GeoJSON contains non-finite coordinates.")
        envelopes.append(envelope)
    if not envelopes:
        raise ValueError(f"Could not extract bounds from GeoJSON ({geometry_type}).")
    return (
        min(envelope[0] for envelope in envelopes),
        min(envelope[2] for envelope in envelopes),
        max(envelope[1] for envelope in envelopes),
        max(envelope[3] for envelope in envelopes),
    )


def _is_pam_sidecar(filename) -> bool:
    return str(filename).lower().endswith(".aux.xml")


def _vrt_checksum(filename) -> str:
    """Return a digest of a VRT's definition, ignoring cached statistics.

    A VRT has no ``.aux.xml``: GDAL rewrites the VRT itself, reformatted and
    with statistics and histograms, after QGIS displays it. Hashing GDAL's
    serialization without those elements keeps the digest stable.
    """
    import hashlib
    import xml.etree.ElementTree as ET

    from defusedxml.ElementTree import fromstring

    dataset = gdal.OpenEx(str(filename), gdal.OF_RASTER)
    root = fromstring(dataset.GetMetadata("xml:VRT")[0])
    dataset = None
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "Histograms":
                parent.remove(child)
            elif child.tag == "Metadata" and not child.get("domain"):
                for item in list(child):
                    if item.get("key", "").startswith("STATISTICS_"):
                        child.remove(item)
                if not len(child):
                    parent.remove(child)
    canonical = ET.canonicalize(ET.tostring(root, encoding="unicode"), strip_text=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _input_file_checksum(filename) -> str:
    if str(filename).lower().endswith(".vrt"):
        return _vrt_checksum(filename)
    return file_checksum(filename)


def dataset_checksums(path):
    """Return SHA-256 digests keyed by the dataset's GDAL-reported local paths.

    Statistics that GDAL and QGIS cache when a layer is merely displayed are
    ignored: ``.aux.xml`` sidecars are excluded, and VRTs, which store them
    inline, are hashed without them.
    """
    dataset = gdal.OpenEx(str(path), gdal.OF_RASTER | gdal.OF_VECTOR)
    if dataset is None:
        raise ValueError(f"Cannot open spatial input: {path}")
    files = [name for name in dataset.GetFileList() or [] if not _is_pam_sidecar(name)]
    dataset = None
    if not files:
        raise ValueError(f"Spatial input has no reproducible local files: {path}")
    return {filename: _input_file_checksum(filename) for filename in sorted(files)}


def _without_pam_sidecars(value):
    if isinstance(value, dict):
        return {
            key: _without_pam_sidecars(item)
            for key, item in value.items()
            if not _is_pam_sidecar(key)
        }
    return value


def checksums_match(expected, actual) -> bool:
    """Compare (possibly nested) checksum records from ``dataset_checksums``.

    Records saved before sidecars were excluded may list ``.aux.xml`` files;
    those entries are ignored on both sides.
    """
    return _without_pam_sidecars(expected) == _without_pam_sidecars(actual)


def inspect_source(path: str) -> dict:
    """Identify bands or layers and fields, preferring raster when both exist."""
    info: dict = {"raster": None, "vector": None}
    try:
        dataset = gdal.OpenEx(str(path), gdal.OF_RASTER | gdal.OF_VECTOR)
    except RuntimeError as error:
        raise ValueError(f"Cannot open spatial input: {path}") from error
    if dataset is None:
        raise ValueError(f"Cannot open spatial input: {path}")
    if dataset.RasterCount > 0:
        bands = []
        for index in range(1, dataset.RasterCount + 1):
            band = dataset.GetRasterBand(index)
            bands.append(
                {
                    "band_index": index,
                    "description": band.GetDescription() or f"Band {index}",
                    "data_type": gdal.GetDataTypeName(band.DataType),
                    "no_data_value": band.GetNoDataValue(),
                }
            )
        info["raster"] = {"bands": bands}
        return info
    if dataset.GetLayerCount():
        layers = []
        for index in range(dataset.GetLayerCount()):
            layer = dataset.GetLayer(index)
            definition = layer.GetLayerDefn()
            numeric_fields = []
            for field_index in range(definition.GetFieldCount()):
                field = definition.GetFieldDefn(field_index)
                if field.GetType() in (ogr.OFTReal, ogr.OFTInteger, ogr.OFTInteger64):
                    alias = field.GetAlternativeName() or ""
                    label = field.GetName() + (f" ({alias})" if alias else "")
                    numeric_fields.append({"name": field.GetName(), "label": label})
            layers.append(
                {
                    "name": layer.GetName(),
                    "feature_count": layer.GetFeatureCount(),
                    "numeric_fields": numeric_fields,
                }
            )
        info["vector"] = {"layers": layers}
    return info


def valid_raster_mask(values: np.ndarray, nodata: float | None) -> np.ndarray:
    """Exclude non-finite values, the Trends.Earth sentinel and declared nodata."""
    valid = np.isfinite(values) & (values != NODATA_VALUE)
    if nodata is not None:
        valid &= values != nodata
    return valid


def _sampled_band_values(band: gdal.Band) -> dict:
    xsize = min(band.XSize, STATS_SAMPLE_PIXELS)
    ysize = min(band.YSize, STATS_SAMPLE_PIXELS)
    values = band.ReadAsArray(buf_xsize=xsize, buf_ysize=ysize).astype(np.float64)
    valid = valid_raster_mask(values, band.GetNoDataValue())
    if not band.GetMaskFlags() & gdal.GMF_ALL_VALID:
        valid &= band.GetMaskBand().ReadAsArray(buf_xsize=xsize, buf_ysize=ysize) != 0
    return {
        "values": values[valid],
        "sampled": (xsize, ysize) != (band.XSize, band.YSize),
    }


def observed_band_stats(path: str, band_index: int) -> dict:
    """Return statistics of the same valid sample used by raster histograms."""
    dataset = gdal.Open(str(path))
    if dataset is None:
        raise ValueError(f"Cannot open raster: {path}")
    band = dataset.GetRasterBand(band_index)
    if band is None:
        raise ValueError(f"Raster has no band {band_index}: {path}")
    sample = _sampled_band_values(band)
    values = sample["values"]
    if values.size == 0:
        raise ValueError(f"Raster band {band_index} has no valid values in its sample.")
    return {
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "mean": float(values.mean()),
        "sampled": sample["sampled"],
        "no_data_value": band.GetNoDataValue(),
    }


def observed_field_stats(path: str, field: str) -> dict:
    """Return stats for up to 10,000 features from the first vector layer."""
    dataset = ogr.Open(str(path), 0)
    if dataset is None:
        raise ValueError(f"Cannot open vector: {path}")
    layer = dataset.GetLayer(0)
    index = layer.GetLayerDefn().GetFieldIndex(field)
    if index < 0:
        raise ValueError(f"Vector has no field named {field!r}.")
    values = []
    nulls = 0
    scanned = 0
    for feature in layer:
        scanned += 1
        if scanned > VECTOR_STATS_FEATURE_LIMIT:
            break
        if feature.IsFieldSetAndNotNull(index):
            values.append(float(feature.GetField(index)))
        else:
            nulls += 1
    del dataset
    if not values:
        raise ValueError(f"Field {field!r} has no non-null numeric values.")
    return {
        "minimum": min(values),
        "maximum": max(values),
        "mean": sum(values) / len(values),
        "null_count": nulls,
        "sampled": scanned > VECTOR_STATS_FEATURE_LIMIT,
    }


def sampled_raster_values(path: str, band_index: int) -> dict:
    """Sample at most 512x512 pixels, excluding sentinel, declared and masked nodata."""
    dataset = gdal.Open(str(path))
    if dataset is None:
        raise ValueError(f"Cannot open raster: {path}")
    band = dataset.GetRasterBand(band_index)
    if band is None:
        raise ValueError(f"Raster has no band {band_index}: {path}")
    return _sampled_band_values(band)


def sampled_field_values(path: str, field: str) -> dict:
    """Return non-null values from up to 10,000 features of the first layer."""
    dataset = ogr.Open(str(path), 0)
    if dataset is None:
        raise ValueError(f"Cannot open vector: {path}")
    layer = dataset.GetLayer(0)
    index = layer.GetLayerDefn().GetFieldIndex(field)
    if index < 0:
        raise ValueError(f"Vector has no field named {field!r}.")
    values = []
    scanned = 0
    for feature in layer:
        scanned += 1
        if scanned > VECTOR_STATS_FEATURE_LIMIT:
            break
        if feature.IsFieldSetAndNotNull(index):
            values.append(float(feature.GetField(index)))
    del dataset
    return {
        "values": np.array(values, dtype=np.float64),
        "sampled": scanned > VECTOR_STATS_FEATURE_LIMIT,
    }


def discover_categories(
    path: str, input_kind: str, band_index: int = 1, field: str = ""
) -> dict:
    """Count sampled categories, keeping at most the 60 most frequent."""
    if input_kind == "vector":
        sample = sampled_field_values(path, field)
        counts = {}
        for value in sample["values"]:
            value = float(value)
            counts[value] = counts.get(value, 0) + 1
    elif input_kind == "raster":
        sample = sampled_raster_values(path, band_index)
        unique, unique_counts = np.unique(sample["values"], return_counts=True)
        counts = {
            float(value): int(count) for value, count in zip(unique, unique_counts)
        }
    else:
        raise ValueError("input_kind must be 'raster' or 'vector'.")
    truncated = len(counts) > MAX_DISCOVERED_CATEGORIES
    if truncated:
        counts = dict(
            sorted(counts.items(), key=lambda item: -item[1])[
                :MAX_DISCOVERED_CATEGORIES
            ]
        )
    return {"counts": counts, "sampled": sample["sampled"], "truncated": truncated}


def log_system_resources(
    context_message="System resource usage",
    error_logger=None,
    additional_paths=None,
    input_file=None,
    output_file=None,
    src_win=None,
):
    """
    Log comprehensive system resource information for debugging.

    Args:
        context_message (str): Context message to include in logs
        error_logger: Logger instance to use (defaults to module logger)
        additional_paths (list): Additional paths to check for disk usage
        input_file (str): Input file path to log information about
        output_file (str): Output file path to log information about
        src_win (tuple): Source window information (x_off, y_off, x_size, y_size)
    """
    if error_logger is None:
        error_logger = logger

    error_logger.error(f"{context_message}:")

    if psutil is None:
        error_logger.error(
            "psutil not available - cannot gather system resource information"
        )
        return

    try:
        from pathlib import Path

        # Get memory information
        memory = psutil.virtual_memory()
        error_logger.error("Memory usage:")
        error_logger.error(f"  - Total memory: {memory.total / (1024**3):.2f} GB")
        error_logger.error(
            f"  - Available memory: {memory.available / (1024**3):.2f} GB"
        )
        error_logger.error(
            f"  - Used memory: {memory.used / (1024**3):.2f} GB ({memory.percent:.1f}%)"
        )
        error_logger.error(f"  - Free memory: {memory.free / (1024**3):.2f} GB")

        # Get disk space information for standard paths
        standard_paths = [
            ("Working directory", "/work"),
            ("Tmp", "/tmp"),
            ("Downloads", "/downloads"),
        ]
        if additional_paths:
            standard_paths.extend(additional_paths)

        for path_name, path_str in standard_paths:
            path = Path(path_str)
            if path.exists():
                try:
                    disk_usage = shutil.disk_usage(path)
                    total_gb = disk_usage.total / (1024**3)
                    free_gb = disk_usage.free / (1024**3)
                    used_gb = (disk_usage.total - disk_usage.free) / (1024**3)
                    used_percent = (used_gb / total_gb) * 100

                    error_logger.error(f"Disk usage for {path_name} ({path}):")
                    error_logger.error(f"  - Total: {total_gb:.2f} GB")
                    error_logger.error(
                        f"  - Used: {used_gb:.2f} GB ({used_percent:.1f}%)"
                    )
                    error_logger.error(f"  - Free: {free_gb:.2f} GB")
                except Exception as disk_err:
                    error_logger.error(
                        f"Could not get disk usage for {path_name} ({path}): {disk_err}"
                    )

        # Get CPU information
        cpu_percent = psutil.cpu_percent(interval=1)
        cpu_count = psutil.cpu_count()
        error_logger.error(f"CPU usage: {cpu_percent:.1f}% (cores: {cpu_count})")

        # Log file information if provided
        if input_file or output_file or src_win:
            error_logger.error("File/operation details:")

            if input_file:
                error_logger.error(f"  - Input file: {input_file}")
                try:
                    input_path = Path(input_file)
                    if input_path.exists():
                        file_size = input_path.stat().st_size / (1024**2)  # MB
                        error_logger.error(f"  - Input file size: {file_size:.2f} MB")
                    else:
                        error_logger.error("  - Input file does not exist")
                except Exception as file_err:
                    error_logger.error(f"  - Could not get input file info: {file_err}")

            if output_file:
                error_logger.error(f"  - Output file: {output_file}")

            if src_win:
                error_logger.error(
                    f"  - Source window (x_off, y_off, x_size, y_size): {src_win}"
                )

    except Exception as resource_err:
        error_logger.error(
            f"Could not gather system resource information: {resource_err}"
        )


@marshmallow_dataclass.dataclass
class ImageInfo:
    x_size: int
    y_size: int
    x_block_size: int
    y_block_size: int
    pixel_width: float
    pixel_height: float

    def get_n_blocks(self):
        return len([*range(0, self.x_size, self.x_block_size)]) * len(
            [*range(0, self.y_size, self.y_block_size)]
        )


def get_image_info(path: pathlib.Path):
    ds = gdal.Open(str(path))
    gt = ds.GetGeoTransform()
    band = ds.GetRasterBand(1)
    block_sizes = band.GetBlockSize()

    return ImageInfo(
        band.XSize, band.YSize, block_sizes[0], block_sizes[1], gt[1], gt[5]
    )


def setup_output_image(
    in_file: pathlib.Path | str,
    out_file: pathlib.Path | str,
    n_bands: int,
    image_info: ImageInfo,
    datatype: int = gdal.GDT_Int16,
):
    driver = gdal.GetDriverByName("GTiff")
    dst_ds = driver.Create(
        str(out_file),
        image_info.x_size,
        image_info.y_size,
        n_bands,
        datatype,
        options=["COMPRESS=LZW"],
    )
    src_ds = gdal.Open(str(in_file))
    src_gt = src_ds.GetGeoTransform()
    dst_ds.SetGeoTransform(src_gt)
    dst_srs = osr.SpatialReference()
    dst_srs.ImportFromWkt(src_ds.GetProjectionRef())
    dst_ds.SetProjection(dst_srs.ExportToWkt())

    return dst_ds


def get_sourcefiles_in_vrt(vrt):
    vrt_tree = parse(vrt)
    vrt_root = vrt_tree.getroot()
    filenames = []

    for band in vrt_root.findall("VRTRasterBand"):
        sources = band.findall("SimpleSource")

        for source in sources:
            filenames.append(source.find("SourceFilename").text)

    return list(set(filenames))


def _get_vrt_source_path(
    in_file: str | pathlib.PurePath,
    out_file: pathlib.PurePath,
    is_relative: bool,
) -> tuple[str, int]:
    source_path = str(in_file)
    relative = 0
    if is_relative and not source_path.startswith("/vsi"):
        try:
            source_path = os.path.relpath(source_path, str(out_file.parent))
            relative = 1
        except ValueError:
            # Windows paths on different drives cannot be made relative.
            pass
    return escape(source_path), relative


def combine_all_bands_into_vrt(
    in_files: List[pathlib.Path],
    out_file: pathlib.Path,
    is_relative=True,
    aws_access_key_id=None,
    aws_secret_access_key=None,
    band_names: Optional[List[str]] = None,
):
    """creates a vrt file combining all bands of in_files

    All bands must have the same extent, resolution, and crs.

    If band_names is provided it must list a description for every band across
    all in_files (in order).  These names are used as the VRT band
    Description, taking precedence over any Description already embedded in
    the source files.  If band_names is not provided the source band's
    Description is copied (which may be empty for files exported by older
    versions of the GEE pipeline).
    """

    logger.debug("Making %s", out_file)

    logger.debug("In files: %s", in_files)

    if aws_access_key_id is not None:
        gdal.SetConfigOption("AWS_ACCESS_KEY_ID", aws_access_key_id)

    if aws_secret_access_key is not None:
        gdal.SetConfigOption("AWS_SECRET_ACCESS_KEY", aws_secret_access_key)

    simple_source_raw = """    <SimpleSource>
        <SourceFilename relativeToVRT="{is_relative}">{source_path}</SourceFilename>
        <SourceBand>{source_band_num}</SourceBand>
        <SrcRect xOff="0" yOff="0" xSize="{out_Xsize}" ySize="{out_Ysize}"/>
        <DstRect xOff="0" yOff="0" xSize="{out_Xsize}" ySize="{out_Ysize}"/>
    </SimpleSource>"""

    gdal.VSICurlClearCache()

    for file_num, in_file in enumerate(in_files):
        logger.debug("Adding %s (file number %s)", in_file, file_num)
        source_path, relative = _get_vrt_source_path(in_file, out_file, is_relative)
        in_ds = gdal.Open(str(in_file))
        this_gt = in_ds.GetGeoTransform()
        logger.debug("this_gt %s", this_gt)
        this_proj = in_ds.GetProjectionRef()

        if file_num == 0:
            out_gt = this_gt
            out_proj = this_proj
            logger.debug("out_gt %s", out_gt)
        else:
            out_gt_rounded = [round(x, 6) for x in out_gt]
            this_gt_rounded = [round(x, 6) for x in this_gt]
            assert out_gt_rounded == this_gt_rounded, (
                f"base file ({in_files[0]}) geotransform ({out_gt_rounded}) doesn't "
                f"match geotransform in {in_file} ({this_gt_rounded})"
            )
            assert out_proj == this_proj

        for band_num in range(1, in_ds.RasterCount + 1):
            this_dt = in_ds.GetRasterBand(band_num).DataType
            this_band = in_ds.GetRasterBand(band_num)
            this_Xsize = this_band.XSize
            this_Ysize = this_band.YSize

            if band_num == 1:
                out_Xsize = this_Xsize
                out_Ysize = this_Ysize

                if file_num == 0:
                    # If this is the first band of the first file, need to
                    # create the output VRT file
                    driver = gdal.GetDriverByName("VRT")
                    out_ds = driver.Create(
                        str(out_file),
                        out_Xsize,
                        out_Ysize,
                        0,
                    )
                    out_ds.SetGeoTransform(out_gt)
                    out_srs = osr.SpatialReference()
                    out_srs.ImportFromWkt(out_proj)
                    out_ds.SetProjection(out_srs.ExportToWkt())

            if file_num > 0:
                assert this_Xsize == out_Xsize
                assert this_Ysize == out_Ysize

            out_ds.AddBand(this_dt)
            # The new band will always be last band in out_ds
            band = out_ds.GetRasterBand(out_ds.RasterCount)
            nodata = this_band.GetNoDataValue()
            if nodata is not None:
                band.SetNoDataValue(nodata)
            out_band_index = out_ds.RasterCount - 1  # 0-based index of this band
            if band_names and out_band_index < len(band_names):
                band.SetDescription(band_names[out_band_index])
            else:
                band.SetDescription(this_band.GetDescription())

            md = {}
            md["source_0"] = simple_source_raw.format(
                is_relative=relative,
                source_path=source_path,
                source_band_num=band_num,
                out_Xsize=out_Xsize,
                out_Ysize=out_Ysize,
            )
            band.SetMetadata(md, "vrt_sources")

        in_ds = None
    out_ds = None

    return True


def save_vrt(source_path: pathlib.Path, source_band_index: int) -> str:
    temporary_file = tempfile.NamedTemporaryFile(suffix=".vrt", delete=False)
    temporary_file.close()
    gdal.BuildVRT(temporary_file.name, str(source_path), bandList=[source_band_index])

    return temporary_file.name


def save_vrt2(
    source_path: pathlib.Path,
    source_band_indices: List[int],
    output_path: pathlib.Path | None = None,
) -> str:
    """Select bands into a persistent output path, or a temporary VRT if omitted."""
    if output_path is None:
        temporary_file = tempfile.NamedTemporaryFile(suffix=".vrt", delete=False)
        temporary_file.close()
        output_path = pathlib.Path(temporary_file.name)
    dataset = gdal.BuildVRT(
        str(output_path), str(source_path), bandList=source_band_indices
    )
    if dataset is None:
        raise RuntimeError(f"Could not build band-selection VRT: {output_path}")
    dataset.FlushCache()
    dataset = None
    return str(output_path)


def wkt_geom_to_geojson_file_string(wkt):
    out_file = tempfile.NamedTemporaryFile(suffix=".geojson").name
    out_ds = ogr.GetDriverByName("GeoJSON").CreateDataSource(out_file)
    out_layer = out_ds.CreateLayer("wkt_geom", geom_type=ogr.wkbPolygon)
    feature_def = out_layer.GetLayerDefn()
    out_feat = ogr.Feature(feature_def)

    out_feat.SetGeometry(ogr.CreateGeometryFromWkt(wkt))
    out_layer.CreateFeature(out_feat)
    out_layer = None
    out_ds = None

    with open(out_file) as f:
        return json.load(f)


def accumulate_dicts(z):
    # allow to handle items that may be None (comes up with
    # lc_trans_prod_bizonal for example, when initial year of cover is not
    # available to match with productivity data)
    z = [item for item in z if (item is not None and item != {})]

    if len(z) == 0:
        return {}
    elif len(z) == 1:
        return z[0]
    else:
        return _accumulate_dicts(z)


def accumulate_nested_dicts(a, b):
    """Merge two nested dicts {outer_key: {inner_key: float}} by summing values.

    Either *a* or *b* may be ``None``, in which case the other is returned.
    """
    if a is None or a == {}:
        return b
    if b is None or b == {}:
        return a
    out = {k: dict(v) for k, v in a.items()}
    for outer_key, inner_dict in b.items():
        if outer_key not in out:
            out[outer_key] = dict(inner_dict)
        else:
            for inner_key, val in inner_dict.items():
                out[outer_key][inner_key] = out[outer_key].get(inner_key, 0.0) + val
    return out


def log_progress(fraction, message=None, data=None):
    # Add more informative progress logging with reduced precision for cleaner output
    logger.info("%s - %.1f%%", message, 100 * fraction)
