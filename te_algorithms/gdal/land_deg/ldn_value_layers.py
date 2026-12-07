"""Value layers for LDN planning goals: validation, legends and reading.

A value layer gives each pixel a value per hectare (for example t C/ha, or a
unitless score), which the optimizer multiplies by pixel area. Categorical
layers map class codes to such values. Readers align layers to the ARR grid and
return float64 arrays with NaN where the layer has no data.
The Trends.Earth -32768 sentinel is excluded even when GDAL nodata metadata
is missing, before resampling and subsequent value-class binning.
"""

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from osgeo import gdal, ogr, osr

from ..util import valid_raster_mask
from . import config, ldn_planning

gdal.UseExceptions()

VALUE_KINDS = ("density_per_ha", "score", "categorical")
NODATA = int(config.NODATA_VALUE)
BLOCK_SIZE = 256


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number.")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a finite number.") from error
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def _category_key(value: Any) -> str:
    number = _finite_number(value, "Category code")
    return str(int(number)) if number.is_integer() else str(number)


def validate_value_layer(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Check and normalize a value-layer definition (see ``LDNValueLayer``)."""
    layer = dict(spec)
    if not layer.get("id"):
        raise ValueError("A value layer needs an ID.")
    kind = layer.get("kind", "density_per_ha")
    if kind not in VALUE_KINDS:
        raise ValueError(f"Unsupported value-layer kind: {kind!r}.")
    layer["kind"] = kind
    if not layer.get("path"):
        raise ValueError(f"Value layer {layer['id']!r} has no data source.")
    layer["band_index"] = int(layer.get("band_index") or 1)
    if layer["band_index"] < 1:
        raise ValueError("Value-layer band indexes start at 1.")
    categories = layer.get("categories") or {}
    if kind == "categorical":
        if not categories:
            raise ValueError(
                f"Categorical value layer {layer['id']!r} needs a category table."
            )
        layer["categories"] = {
            _category_key(code): _finite_number(value, f"Value for category {code}")
            for code, value in categories.items()
        }
    elif categories:
        raise ValueError("Only categorical value layers take a category table.")
    else:
        layer["categories"] = {}
    return layer


def land_cover_legend_classes(nesting) -> List[Dict[str, Any]]:
    """Return a stored land-cover legend's child classes for category tables."""
    from te_schemas.land_cover import LCLegendNesting

    schema = LCLegendNesting.Schema()
    if isinstance(nesting, str):
        nesting = schema.loads(nesting)
    elif isinstance(nesting, dict):
        nesting = schema.load(nesting)
    if not isinstance(nesting, LCLegendNesting):
        raise ValueError("Land-cover legend metadata is invalid.")
    return [
        {
            "code": int(lc_class.code),
            "name": lc_class.get_name_long() or str(lc_class.code),
            "color": lc_class.color,
        }
        for lc_class in nesting.child.key
    ]


def land_cover_category_values(nesting, values: Mapping[Any, Any]) -> Dict[str, float]:
    """Validate per-class values against a stored legend and normalize the keys."""
    valid_codes = {item["code"] for item in land_cover_legend_classes(nesting)}
    result = {}
    for code, value in values.items():
        if isinstance(code, bool):
            raise ValueError(f"Invalid land-cover class code: {code!r}.")
        try:
            numeric_code = int(code)
        except (TypeError, ValueError) as error:
            raise ValueError("Land-cover codes must be integers.") from error
        if str(numeric_code) != str(code) and not isinstance(code, int):
            raise ValueError(f"Invalid land-cover class code: {code!r}.")
        if numeric_code not in valid_codes:
            raise ValueError(
                f"Land-cover class code {numeric_code} is not in the legend."
            )
        result[str(numeric_code)] = _finite_number(
            value, f"Value for land-cover class {numeric_code}"
        )
    return result


def _prepare_vector(
    path: str, target_projection: str, field: str
) -> List[Tuple[ogr.Geometry, float]]:
    datasource = ogr.Open(path, 0)
    if datasource is None:
        raise RuntimeError(f"Cannot open vector source: {path}")
    layer = datasource.GetLayer(0)
    source_srs = layer.GetSpatialRef()
    if source_srs is None:
        raise ValueError(f"Vector source {path} has no CRS.")
    source_srs = source_srs.Clone()
    target_srs = osr.SpatialReference()
    if not target_projection or target_srs.ImportFromWkt(target_projection) != 0:
        raise ValueError("Reference raster has no valid CRS.")
    source_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    target_srs.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    transform = (
        None
        if source_srs.IsSame(target_srs)
        else osr.CoordinateTransformation(source_srs, target_srs)
    )
    field_index = layer.GetLayerDefn().GetFieldIndex(field)
    if field_index < 0:
        raise ValueError(f"Vector source {path} has no field named {field!r}.")
    features = []
    for feature in layer:
        geometry = feature.GetGeometryRef()
        if geometry is None or geometry.IsEmpty():
            continue
        if not geometry.IsValid():
            raise ValueError(f"Vector source {path} contains an invalid geometry.")
        if not feature.IsFieldSetAndNotNull(field_index):
            continue
        value = _finite_number(feature.GetField(field_index), f"{field} field")
        geometry = geometry.Clone()
        if transform is not None and geometry.Transform(transform) != 0:
            raise ValueError(f"Could not transform vector feature from {path}.")
        features.append((geometry, value))
    datasource = None
    return features


def _rasterize_vector_block(
    features: Sequence[Tuple[ogr.Geometry, float]],
    gt: Tuple,
    projection: str,
    y_off: int,
    x_size: int,
    y_size: int,
) -> np.ndarray:
    """Burn feature values into one row block; NaN where no feature falls."""
    block_gt = (gt[0], gt[1], gt[2], gt[3] + y_off * gt[5], gt[4], gt[5])
    dataset = gdal.GetDriverByName("MEM").Create(
        "", x_size, y_size, 1, gdal.GDT_Float64
    )
    dataset.SetGeoTransform(block_gt)
    dataset.SetProjection(projection)
    band = dataset.GetRasterBand(1)
    band.Fill(np.nan)
    vector_ds = ogr.GetDriverByName("Memory").CreateDataSource("")
    srs = osr.SpatialReference()
    srs.ImportFromWkt(projection)
    layer = vector_ds.CreateLayer("values", srs=srs, geom_type=ogr.wkbUnknown)
    layer.CreateField(ogr.FieldDefn("value", ogr.OFTReal))
    definition = layer.GetLayerDefn()
    xmin = block_gt[0]
    xmax = block_gt[0] + x_size * block_gt[1]
    ymax = block_gt[3]
    ymin = block_gt[3] + y_size * block_gt[5]
    for geometry, value in features:
        envelope = geometry.GetEnvelope()
        if (
            envelope[1] < xmin
            or envelope[0] > xmax
            or envelope[3] < ymin
            or envelope[2] > ymax
        ):
            continue
        feature = ogr.Feature(definition)
        feature.SetField("value", value)
        feature.SetGeometry(geometry)
        layer.CreateFeature(feature)
    if gdal.RasterizeLayer(dataset, [1], layer, options=["ATTRIBUTE=value"]) != 0:
        raise RuntimeError("Could not rasterize a vector value layer.")
    values = band.ReadAsArray().astype(np.float64)
    dataset = None
    vector_ds = None
    return values


def _apply_categories(
    raw: np.ndarray, valid: np.ndarray, categories: Mapping[str, float]
) -> np.ndarray:
    """Map class codes to values. Codes missing from the table count as zero."""
    values = np.where(valid, 0.0, np.nan)
    for code, value in categories.items():
        values[valid & (raw == float(code))] = float(value)
    return values


def read_value_layer(spec: Mapping[str, Any], reference_ds: gdal.Dataset) -> np.ndarray:
    """Read a value layer onto the reference grid as values per hectare.

    Rasters are warped with average resampling (density and score layers) or
    mode resampling (categorical layers). Vector layers burn ``field`` values
    into pixels whose centre falls in a feature. Nodata and pixels outside the
    source become NaN; categorical codes absent from the table become zero.
    """
    layer = validate_value_layer(spec)
    categorical = layer["kind"] == "categorical"
    if layer.get("field"):
        projection = reference_ds.GetProjection()
        gt = reference_ds.GetGeoTransform()
        features = _prepare_vector(str(layer["path"]), projection, layer["field"])
        x_size, y_size = reference_ds.RasterXSize, reference_ds.RasterYSize
        raw = np.empty((y_size, x_size), dtype=np.float64)
        for y_off in range(0, y_size, BLOCK_SIZE):
            rows = min(BLOCK_SIZE, y_size - y_off)
            raw[y_off : y_off + rows] = _rasterize_vector_block(
                features, gt, projection, y_off, x_size, rows
            )
        valid = np.isfinite(raw)
    else:
        _source_ds, band = ldn_planning._aligned_band(
            str(layer["path"]),
            layer["band_index"],
            reference_ds,
            resample_alg=gdal.GRA_Mode if categorical else gdal.GRA_Average,
            additional_nodata=NODATA,
        )
        raw = band.ReadAsArray().astype(np.float64)
        valid = valid_raster_mask(raw, band.GetNoDataValue())
        if not band.GetMaskFlags() & gdal.GMF_ALL_VALID:
            valid &= band.GetMaskBand().ReadAsArray() != 0
    if categorical:
        return _apply_categories(raw, valid, layer["categories"])
    return np.where(valid, raw, np.nan)


def read_value_layers(
    specs: Sequence[Mapping[str, Any]],
    reference_ds: gdal.Dataset,
    layer_ids: Optional[Sequence[str]] = None,
) -> Dict[str, np.ndarray]:
    """Read the listed value layers (all of them when ``layer_ids`` is None)."""
    by_id = {}
    for spec in specs:
        layer = validate_value_layer(spec)
        if layer["id"] in by_id:
            raise ValueError(f"Duplicate value-layer ID {layer['id']!r}.")
        by_id[layer["id"]] = layer
    wanted = list(by_id) if layer_ids is None else list(dict.fromkeys(layer_ids))
    missing = [layer_id for layer_id in wanted if layer_id not in by_id]
    if missing:
        raise ValueError(f"Unknown value layers: {missing}")
    return {
        layer_id: read_value_layer(by_id[layer_id], reference_ds) for layer_id in wanted
    }


def value_layer_summary(
    values: np.ndarray, pixel_areas_km2: np.ndarray, mask: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """Total value, covered area and nodata area of a layer inside ``mask``."""
    inside = np.ones(values.shape, dtype=bool) if mask is None else mask.astype(bool)
    covered = inside & np.isfinite(values)
    return {
        "total_value": float(
            np.sum(values[covered] * pixel_areas_km2[covered] * 100.0)
        ),
        "covered_area_km2": float(np.sum(pixel_areas_km2[covered])),
        "nodata_area_km2": float(np.sum(pixel_areas_km2[inside & ~covered])),
    }
