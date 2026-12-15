"""Tests for reusable LDN planning input and reporting utilities."""

import copy
import hashlib
import json

import numpy as np
import pytest
from openpyxl import load_workbook

pytest.importorskip("osgeo.gdal")
from osgeo import gdal

from te_algorithms.common.checksum import file_checksum
from te_algorithms.gdal import util
from te_algorithms.gdal.land_deg import (
    ldn_planning,
    ldn_planning_inputs as inputs,
    ldn_planning_report as report,
)


@pytest.mark.parametrize("nodata", [None, -9999])
def test_raster_samples_and_statistics_exclude_nodata(tmp_path, nodata):
    path = tmp_path / "values.tif"
    dataset = gdal.GetDriverByName("GTiff").Create(str(path), 7, 1, 1, gdal.GDT_Float32)
    band = dataset.GetRasterBand(1)
    if nodata is not None:
        band.SetNoDataValue(nodata)
    band.WriteArray(
        np.array([[-32768, np.nan if nodata is None else nodata, -5, 0, 5, 10, 99]])
    )
    band.CreateMaskBand(gdal.GMF_PER_DATASET)
    band.GetMaskBand().WriteArray(
        np.array([[255, 255, 255, 255, 255, 255, 0]], dtype=np.uint8)
    )
    band = dataset = None

    sample = util.sampled_raster_values(str(path), 1)
    assert sample["values"].tolist() == [-5, 0, 5, 10]
    assert sample["sampled"] is False
    assert util.observed_band_stats(str(path), 1) == {
        "minimum": -5,
        "maximum": 10,
        "mean": 2.5,
        "sampled": False,
        "no_data_value": nodata,
    }


def test_raster_statistics_report_an_empty_valid_sample(tmp_path):
    path = tmp_path / "nodata.tif"
    dataset = gdal.GetDriverByName("GTiff").Create(str(path), 2, 1, 1, gdal.GDT_Int16)
    dataset.GetRasterBand(1).Fill(-32768)
    dataset = None
    assert util.sampled_raster_values(str(path), 1)["values"].size == 0
    with pytest.raises(ValueError, match="no valid values"):
        util.observed_band_stats(str(path), 1)


def test_checksums_include_vrt_sources_and_geojson(tmp_path):
    raster = tmp_path / "source.tif"
    vrt = tmp_path / "source.vrt"
    ds = gdal.GetDriverByName("GTiff").Create(str(raster), 1, 1, 1, gdal.GDT_Byte)
    ds.GetRasterBand(1).WriteArray(np.array([[1]], dtype=np.uint8))
    ds = None
    ds = gdal.Translate(str(vrt), str(raster), format="VRT")
    ds = None
    original = util.dataset_checksums(vrt)
    ds = gdal.Open(str(raster), gdal.GA_Update)
    ds.GetRasterBand(1).WriteArray(np.array([[2]], dtype=np.uint8))
    ds = None
    changed = util.dataset_checksums(vrt)
    assert original[str(vrt)] == changed[str(vrt)]
    assert original[str(raster)] != changed[str(raster)]
    assert changed[str(raster)] == file_checksum(raster)
    assert file_checksum(raster) == hashlib.sha256(raster.read_bytes()).hexdigest()
    geometry = {"type": "Point", "coordinates": [1, 2]}
    expected = hashlib.sha256(json.dumps(geometry, sort_keys=True).encode()).hexdigest()
    assert inputs.area_checksum(geometry) == expected


def test_checksums_ignore_statistics_sidecars_written_by_display(tmp_path):
    raster = tmp_path / "status.tif"
    ds = gdal.GetDriverByName("GTiff").Create(str(raster), 2, 2, 1, gdal.GDT_Int16)
    ds.GetRasterBand(1).WriteArray(np.array([[1, 2], [3, 4]], dtype=np.int16))
    ds = None
    legacy = {str(raster): file_checksum(raster), f"{raster}.aux.xml": "stale"}
    original = util.dataset_checksums(raster)
    ds = gdal.Open(str(raster))
    ds.GetRasterBand(1).ComputeStatistics(False)
    ds = None
    assert (tmp_path / "status.tif.aux.xml").exists()

    current = util.dataset_checksums(raster)

    assert current == original
    assert util.checksums_match({"status": legacy}, {"status": current})
    ds = gdal.Open(str(raster), gdal.GA_Update)
    ds.GetRasterBand(1).WriteArray(np.array([[9, 2], [3, 4]], dtype=np.int16))
    ds = None
    assert not util.checksums_match(legacy, util.dataset_checksums(raster))


def test_checksums_ignore_statistics_gdal_writes_into_vrts(tmp_path):
    raster = tmp_path / "status.tif"
    vrt = tmp_path / "status.vrt"
    ds = gdal.GetDriverByName("GTiff").Create(str(raster), 2, 2, 2, gdal.GDT_Int16)
    ds.SetGeoTransform((0, 1, 0, 2, 0, -1))
    ds.SetProjection("EPSG:4326")
    ds.GetRasterBand(1).WriteArray(np.array([[1, 2], [3, 4]], dtype=np.int16))
    ds = None
    util.combine_all_bands_into_vrt([raster], vrt, band_names=["status", "other"])
    original = util.dataset_checksums(vrt)
    original_text = vrt.read_text()
    # VRTs have no .aux.xml; GDAL rewrites the VRT itself with the statistics
    # and histograms QGIS computes for display.
    ds = gdal.Open(str(vrt))
    band = ds.GetRasterBand(1)
    band.ComputeStatistics(True)
    band.GetDefaultHistogram(force=True)
    ds = band = None
    assert vrt.read_text() != original_text
    assert "STATISTICS_" in vrt.read_text()

    assert util.dataset_checksums(vrt) == original
    vrt.write_text(
        vrt.read_text().replace(
            "<SourceBand>1</SourceBand>", "<SourceBand>2</SourceBand>", 1
        )
    )
    assert util.dataset_checksums(vrt)[str(vrt)] != original[str(vrt)]


def test_saved_plan_comparison_requires_matching_provenance():
    projection = dict(
        scenario_gains_km2=3,
        scenario_avoided_losses_km2=2,
        scenario_degraded_km2=5,
        remaining_shortfall_km2=1,
        gap_closed_pct=80,
    )
    previous = {key: value - 1 for key, value in projection.items()}
    old = {"arr_layer_path": "arr.tif", "input_checksums": {"arr.tif": "unchanged"}}
    params = dict(
        old,
        comparison={
            "job_id": "old",
            "task_name": "old scenario",
            "projection": previous,
            "parameters": old,
        },
    )
    comparison = ldn_planning.compare_plans(params, projection)
    assert all(row["difference"] == 1 for row in comparison["metrics"])
    for key, value in (
        ("arr_layer_path", "other"),
        ("status_baseline_type", "3class"),
        ("land_type_band_index", 2),
        ("aoi_checksum", "different"),
        ("input_checksums", {"arr.tif": "changed"}),
    ):
        with pytest.raises(ValueError, match=key):
            ldn_planning.compare_plans(dict(params, **{key: value}), projection)


def test_saved_plan_comparison_accepts_identical_arr_at_a_new_path(tmp_path):
    old_path = tmp_path / "old_arr.tif"
    new_path = tmp_path / "new_arr.tif"
    for path in (old_path, new_path):
        dataset = gdal.GetDriverByName("GTiff").Create(
            str(path), 2, 2, 2, gdal.GDT_Int16
        )
        dataset.GetRasterBand(1).Fill(3)
        dataset = None

    old = {
        "arr_layer_path": str(old_path),
        "arr_band_index": 1,
        "input_checksums": {"arr_layer_path": util.dataset_checksums(old_path)},
    }
    params = {
        **old,
        "arr_layer_path": str(new_path),
        "input_checksums": {"arr_layer_path": util.dataset_checksums(new_path)},
        "comparison": {"parameters": old},
    }
    old_path.unlink()
    ldn_planning.validate_plan_comparison_inputs(params)

    with pytest.raises(ValueError, match="arr_band_index"):
        ldn_planning.validate_plan_comparison_inputs(dict(params, arr_band_index=2))

    unverified = copy.deepcopy(params)
    unverified["input_checksums"]["arr_layer_path"][str(new_path) + ".msk"] = "a" * 64
    with pytest.raises(ValueError, match="arr_layer_path"):
        ldn_planning.validate_plan_comparison_inputs(unverified)

    dataset = gdal.Open(str(new_path), gdal.GA_Update)
    dataset.GetRasterBand(1).Fill(1)
    dataset = None
    params["input_checksums"]["arr_layer_path"] = util.dataset_checksums(new_path)
    with pytest.raises(ValueError, match="arr_layer_path"):
        ldn_planning.validate_plan_comparison_inputs(params)


def test_saved_plan_comparison_uses_geojson_jurisdiction_checksums(tmp_path):
    boundary = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"shapeName": "District"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]],
                },
            }
        ],
    }
    old_path = tmp_path / "old_admin_zones.geojson"
    new_path = tmp_path / "new_admin_zones.geojson"
    for path in (old_path, new_path):
        path.write_text(json.dumps(boundary))
    old_admin_path = tmp_path / "old_scope_admin_zones.geojson"
    new_admin_path = tmp_path / "new_scope_admin_zones.geojson"
    for path in (old_admin_path, new_admin_path):
        path.write_text(json.dumps(boundary))

    projection = dict.fromkeys(
        (
            "scenario_gains_km2",
            "scenario_avoided_losses_km2",
            "scenario_degraded_km2",
            "remaining_shortfall_km2",
            "gap_closed_pct",
        ),
        0,
    )
    old = {
        "arr_layer_path": "arr.tif",
        "jurisdictions_path": str(old_path),
        "admin_jurisdictions_path": str(old_admin_path),
        "input_checksums": {
            "arr_layer_path": {"arr.tif": "unchanged"},
            "jurisdictions_path": util.dataset_checksums(old_path),
            "admin_jurisdictions_path": util.dataset_checksums(old_admin_path),
        },
    }
    params = {
        **old,
        "jurisdictions_path": str(new_path),
        "admin_jurisdictions_path": str(new_admin_path),
        "input_checksums": {
            "arr_layer_path": {"arr.tif": "unchanged"},
            "jurisdictions_path": util.dataset_checksums(new_path),
            "admin_jurisdictions_path": util.dataset_checksums(new_admin_path),
        },
        "comparison": {
            "job_id": "old",
            "task_name": "old scenario",
            "projection": projection,
            "parameters": old,
        },
    }
    original = copy.deepcopy(params)
    old_path.unlink()
    old_admin_path.unlink()
    assert ldn_planning.compare_plans(params, projection)["previous_job_id"] == "old"
    assert params == original

    identical = copy.deepcopy(params)
    identical["admin_jurisdictions_path"] = str(new_path)
    identical["input_checksums"]["admin_jurisdictions_path"] = util.dataset_checksums(
        new_path
    )
    assert ldn_planning.compare_plans(identical, projection)

    boundary["features"][0]["properties"]["shapeName"] = "Changed"
    new_admin_path.write_text(json.dumps(boundary))
    changed_admin = copy.deepcopy(params)
    changed_admin["input_checksums"]["admin_jurisdictions_path"] = (
        util.dataset_checksums(new_admin_path)
    )
    with pytest.raises(ValueError, match="admin_jurisdictions_path"):
        ldn_planning.compare_plans(changed_admin, projection)

    new_path.write_text(json.dumps(boundary))
    changed = copy.deepcopy(params)
    changed["input_checksums"]["jurisdictions_path"] = util.dataset_checksums(new_path)
    with pytest.raises(ValueError, match="jurisdiction boundary checksums"):
        ldn_planning.compare_plans(changed, projection)

    for invalid_checksums in (
        {},
        {"unrelated.geojson": "a" * 64},
        {str(new_path): ""},
        {str(new_path): "x" * 64},
    ):
        unverified = copy.deepcopy(params)
        unverified["input_checksums"]["jurisdictions_path"] = invalid_checksums
        with pytest.raises(ValueError):
            ldn_planning.compare_plans(unverified, projection)

    multifile = copy.deepcopy(params)
    multifile["input_checksums"]["jurisdictions_path"]["other-file"] = "a" * 64
    with pytest.raises(ValueError, match="jurisdictions_path"):
        ldn_planning.compare_plans(multifile, projection)

    geopackage = copy.deepcopy(params)
    geopackage["jurisdictions_path"] = str(tmp_path / "new.gpkg")
    geopackage["input_checksums"]["jurisdictions_path"] = {
        geopackage["jurisdictions_path"]: "a" * 64
    }
    old_geopackage = geopackage["comparison"]["parameters"]
    old_geopackage["jurisdictions_path"] = str(tmp_path / "old.gpkg")
    old_geopackage["input_checksums"]["jurisdictions_path"] = {
        old_geopackage["jurisdictions_path"]: "a" * 64
    }
    with pytest.raises(ValueError, match="jurisdictions_path"):
        ldn_planning.compare_plans(geopackage, projection)

    same_shapefile = copy.deepcopy(params)
    shapefile = str(tmp_path / "districts.shp")
    shapefile_checksums = {
        shapefile: "a" * 64,
        str(tmp_path / "districts.dbf"): "b" * 64,
    }
    same_shapefile["jurisdictions_path"] = shapefile
    same_shapefile["input_checksums"]["jurisdictions_path"] = shapefile_checksums
    old_shapefile = same_shapefile["comparison"]["parameters"]
    old_shapefile["jurisdictions_path"] = shapefile
    old_shapefile["input_checksums"]["jurisdictions_path"] = shapefile_checksums.copy()
    assert ldn_planning.compare_plans(same_shapefile, projection)
    same_shapefile["input_checksums"]["jurisdictions_path"][
        str(tmp_path / "districts.dbf")
    ] = "c" * 64
    with pytest.raises(ValueError, match="jurisdiction boundary checksums"):
        ldn_planning.compare_plans(same_shapefile, projection)

    changed_arr = copy.deepcopy(params)
    changed_arr["input_checksums"]["arr_layer_path"]["arr.tif"] = "changed"
    with pytest.raises(ValueError, match=r"input_checksums.*arr_layer_path"):
        ldn_planning.compare_plans(changed_arr, projection)

    missing = copy.deepcopy(params)
    missing["comparison"]["parameters"]["jurisdictions_path"] = str(new_path)
    missing["comparison"]["parameters"]["input_checksums"].pop("jurisdictions_path")
    missing["input_checksums"].pop("jurisdictions_path")
    with pytest.raises(ValueError, match="checksum"):
        ldn_planning.compare_plans(missing, projection)


def test_plan_sheet_reports_compactness_solver_outcome(tmp_path):
    def rows(compactness):
        path = tmp_path / "plan.xlsx"
        report.save_ldn_planning_excel(
            path,
            optimization_summary={"status": "optimal", "compactness": compactness},
        )
        sheet = load_workbook(path)["LDN Plan"]
        return {
            row[0]: row[1]
            for row in sheet.iter_rows(values_only=True)
            if row and str(row[0]).startswith(("Compactness", "Exact compactness"))
        }

    early_stop = rows(
        {
            "mode": "standard",
            "method": "milp",
            "milp_status": "feasible_limit",
            "milp_gap": 0.125,
            "mip_rel_gap_target": 0.02,
            "reason": "Best compactness MILP solution within the time limit.",
        }
    )
    assert early_stop == {
        "Compactness mode": "standard",
        "Compactness method": "milp",
        "Exact compactness solve": "Used",
        "Compactness solver status": "feasible_limit",
        "Compactness optimality gap achieved (%)": 12.5,
        "Compactness optimality gap target (%)": 2.0,
        "Compactness note": "Best compactness MILP solution within the time limit.",
    }
    skipped = rows(
        {
            "mode": "slack",
            "method": "greedy",
            "exact_solve_skipped": True,
            "mip_rel_gap_target": 0.02,
            "reason": "The shared deadline expired before the compactness MILP.",
        }
    )
    assert skipped["Exact compactness solve"] == "Skipped"
    assert skipped["Compactness solver status"] == "not run"
    assert skipped["Compactness optimality gap achieved (%)"] is None
    assert rows({"mode": "off"}) == {"Compactness mode": "off"}


def test_plan_sheet_summarizes_compactness_tradeoff(tmp_path):
    path = tmp_path / "plan.xlsx"
    report.save_ldn_planning_excel(
        path,
        optimization_summary={
            "status": "optimal",
            "compactness": {
                "mode": "balanced",
                "method": "milp",
                "strength": 0.4,
                "balance": "auto",
                "maximum_loss_percent": 10.0,
                "primary_objective": "cost",
                "primary_loss_percent": 1.2,
                "boundary_reduction_percent": 38.0,
                "tradeoff_points": [
                    {
                        "label": "balanced",
                        "primary_value": 1.2,
                        "loss": 0.012,
                        "boundary_km": 10.0,
                    }
                ],
            },
        },
    )
    rows = {
        row[0]: row[1]
        for row in load_workbook(path)["LDN Plan"].iter_rows(values_only=True)
        if row
    }

    assert rows["Compactness balance"] == "auto"
    assert rows["Actual primary-objective loss (%)"] == 1.2
    assert rows["Boundary reduction (%)"] == 38.0
    assert (
        rows["Compactness summary"]
        == "Reduced total edge length by 38.0% and increased cost by 1.2%."
    )


def test_reports_preserve_shapes_and_escape_formulas(tmp_path):
    optimization = {
        "status": "optimal",
        "allocation": {
            "goals": [{"name": "=1+1", "measure": "area", "target": 1}],
            "objectives": [
                {"name": "=2+2", "measure": "value", "value_layer_id": "soc"}
            ],
        },
    }
    report.save_ldn_planning_excel(
        tmp_path / "optimization.xlsx", optimization_summary=optimization
    )
    sheet = load_workbook(tmp_path / "optimization.xlsx")["LDN Plan"]
    names = [cell for row in sheet.iter_rows() for cell in row if cell.value]
    formulas = [cell for cell in names if str(cell.value).startswith("=")]
    assert [cell.value for cell in formulas] == ["=1+1", "=2+2"]
    assert all(cell.data_type == "s" for cell in formulas)
    comparison = {
        "metrics": [{"metric": "gain", "previous": 1, "current": 3, "difference": 2}],
        "note": "Planning estimates",
    }
    report.save_ldn_planning_excel(
        tmp_path / "plan.xlsx", saved_plan_comparison=comparison
    )
    workbook = load_workbook(tmp_path / "plan.xlsx")
    assert workbook.sheetnames == ["Saved plan comparison"]
    assert list(workbook.active.values)[1] == ("gain", 1, 3, 2)
    extra = {
        "input_checksums": {},
        "aoi_checksum": "abc",
        "saved_plan_comparison": comparison,
    }
    result = report.save_ldn_planning_json(tmp_path / "scenario.json", extra_data=extra)
    assert json.loads((tmp_path / "scenario.json").read_text()) == result
    assert set(result) == {
        "task_name",
        "generated_at",
        "te_algorithms_version",
        "arr",
        "hotspots",
        "bau",
        "scenario",
        "projection",
        "optimization",
        *extra,
    }
    with pytest.raises(ValueError):
        report.save_ldn_planning_json(
            tmp_path / "invalid.json", extra_data={"x": float("nan")}
        )


def test_geojson_bounds_rejects_empty_or_incomplete_geometries():
    polygon = {"type": "Polygon", "coordinates": [[[1, 2], [4, 2], [4, 5], [1, 2]]]}
    area = {
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": polygon, "properties": {}}],
    }
    assert util.geojson_bounds(area) == (1, 2, 4, 5)
    assert util.geojson_bounds(polygon) == (1, 2, 4, 5)
    assert util.geojson_bounds(area["features"][0]) == (1, 2, 4, 5)
    area["features"].append({"type": "Feature", "geometry": None, "properties": {}})
    with pytest.raises(ValueError):
        util.geojson_bounds(area)
    with pytest.raises(ValueError):
        util.geojson_bounds({"type": "FeatureCollection", "features": []})
