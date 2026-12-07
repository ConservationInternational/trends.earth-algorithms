import numpy as np
import pytest

pytest.importorskip("osgeo.gdal")
from osgeo import gdal, ogr, osr
from te_schemas import land_cover

from te_algorithms.gdal.land_deg import ldn_value_layers as values

GT = (0.0, 1.0, 0.0, 4.0, 0.0, -1.0)


def _srs():
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(3857)
    return srs


def _raster(path, array, gt=GT, nodata=None):
    ds = gdal.GetDriverByName("GTiff").Create(
        str(path), array.shape[1], array.shape[0], 1, gdal.GDT_Float32
    )
    ds.SetGeoTransform(gt)
    ds.SetProjection(_srs().ExportToWkt())
    band = ds.GetRasterBand(1)
    if nodata is not None:
        band.SetNoDataValue(nodata)
    band.WriteArray(array)
    ds = None
    return str(path)


def _reference(tmp_path, size=4, pixel=1.0):
    gt = (0.0, pixel, 0.0, 4.0, 0.0, -pixel)
    return gdal.Open(_raster(tmp_path / "ref.tif", np.zeros((size, size)), gt))


def test_density_layers_average_onto_coarser_grid_and_keep_nodata(tmp_path):
    fine = np.arange(16, dtype=np.float32).reshape(4, 4)
    fine[2:, 2:] = -9999
    path = _raster(tmp_path / "soc.tif", fine, nodata=-9999)
    reference = _reference(tmp_path, size=2, pixel=2.0)
    result = values.read_value_layer({"id": "soc", "path": path}, reference)
    # Each 2x2 block averages; the all-nodata block is NaN.
    assert result[0].tolist() == pytest.approx([2.5, 4.5])
    assert result[1, 0] == pytest.approx(10.5)
    assert np.isnan(result[1, 1])


def test_categorical_layers_map_codes_and_zero_unlisted_classes(tmp_path):
    codes = np.array([[1, 2], [3, 255]], dtype=np.float32)
    path = _raster(tmp_path / "lc.tif", codes, gt=(0, 2, 0, 4, 0, -2), nodata=255)
    reference = _reference(tmp_path, size=2, pixel=2.0)
    spec = {
        "id": "carbon",
        "kind": "categorical",
        "path": path,
        "categories": {1: 50, "2": 10.5},
    }
    result = values.read_value_layer(spec, reference)
    assert result[0].tolist() == [50.0, 10.5]
    assert result[1, 0] == 0.0
    assert np.isnan(result[1, 1])


def test_vector_fields_burn_values_and_leave_gaps_as_nodata(tmp_path):
    path = str(tmp_path / "zones.gpkg")
    ds = ogr.GetDriverByName("GPKG").CreateDataSource(path)
    layer = ds.CreateLayer("zones", srs=_srs(), geom_type=ogr.wkbPolygon)
    layer.CreateField(ogr.FieldDefn("soc", ogr.OFTReal))
    feature = ogr.Feature(layer.GetLayerDefn())
    feature.SetField("soc", 7.5)
    feature.SetGeometry(ogr.CreateGeometryFromWkt("POLYGON((0 0,2 0,2 4,0 4,0 0))"))
    layer.CreateFeature(feature)
    ds = None
    reference = _reference(tmp_path)
    result = values.read_value_layer(
        {"id": "soc", "path": path, "field": "soc"}, reference
    )
    assert np.all(result[:, :2] == 7.5)
    assert np.all(np.isnan(result[:, 2:]))


def test_validation_and_reading_only_requested_layers(tmp_path):
    with pytest.raises(ValueError, match="kind"):
        values.validate_value_layer({"id": "a", "path": "x", "kind": "other"})
    with pytest.raises(ValueError, match="category table"):
        values.validate_value_layer({"id": "a", "path": "x", "kind": "categorical"})
    with pytest.raises(ValueError, match="Only categorical"):
        values.validate_value_layer({"id": "a", "path": "x", "categories": {1: 2}})
    path = _raster(tmp_path / "soc.tif", np.ones((4, 4), dtype=np.float32))
    reference = _reference(tmp_path)
    specs = [{"id": "soc", "path": path}, {"id": "unused", "path": "missing.tif"}]
    assert list(values.read_value_layers(specs, reference, ["soc"])) == ["soc"]
    with pytest.raises(ValueError, match="Unknown value layers"):
        values.read_value_layers(specs, reference, ["other"])
    with pytest.raises(ValueError, match="Duplicate"):
        values.read_value_layers([specs[0], specs[0]], reference)


def test_land_cover_legends_supply_category_codes():
    legend = land_cover.LCLegend(
        "Test",
        [land_cover.LCClass(1, "Forest"), land_cover.LCClass(3, "Cropland")],
        land_cover.LCClass(-32768, "No data"),
    )
    nesting = land_cover.LCLegendNesting(
        legend, legend, {1: [1], 3: [3], -32768: [-32768]}
    )
    serialized = land_cover.LCLegendNesting.Schema().dumps(nesting)
    classes = values.land_cover_legend_classes(serialized)
    assert [(row["code"], row["name"]) for row in classes] == [
        (1, "Forest"),
        (3, "Cropland"),
    ]
    assert values.land_cover_category_values(serialized, {"1": 80, 3: 0}) == {
        "1": 80.0,
        "3": 0.0,
    }
    with pytest.raises(ValueError, match="not in the legend"):
        values.land_cover_category_values(serialized, {2: 1})


def test_value_layer_summary_reports_totals_in_layer_units():
    soc = np.array([[1.0, np.nan], [3.0, 4.0]])
    areas = np.full(soc.shape, 2.0)
    summary = values.value_layer_summary(soc, areas, soc != 4.0)
    assert summary == pytest.approx(
        {"total_value": 800.0, "covered_area_km2": 4.0, "nodata_area_km2": 2.0}
    )
