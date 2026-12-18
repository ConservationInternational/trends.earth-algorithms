import json

import numpy as np
import pytest
import te_algorithms.gdal.land_deg.ldn_optimization as optimization
from te_algorithms.gdal.land_deg.ldn_optimization import (
    allocation_patch_metrics,
    build_allocation_arrays,
    build_model,
    build_planning_units,
    compile_exclusion_mask,
    compile_scope_masks,
    compute_stratum_adjacency,
    improve_compactness,
    optimize_allocation,
    quantize,
    solve_model,
)
from te_algorithms.gdal.land_deg.ldn_planning_report import save_ldn_planning_json


def _intervention():
    return {
        "id": "restore",
        "name": "Restore",
        "arr_classes": [3],
        "effectiveness": 1.0,
        "relative_cost_per_km2": 1.0,
    }


def _goal(amount=5, **kwargs):
    goal = {
        "id": "restore-target",
        "name": "Restore target",
        "intervention_ids": ["restore"],
        "amount": amount,
        "unit": "km2",
        "direction": "at_least",
        "counting": "treated_area",
    }
    goal.update(kwargs)
    return goal


def _value_strata(densities=(1.0, 3.0), area=10.0):
    """Two 10 km² strata with SOC densities per km² and their own value bins."""
    return [
        {
            "stratum_id": index,
            "unit_id": index,
            "arr_class": 3,
            "land_type": 1,
            "area_km2": area,
            "region_ids": ("national",),
            "value_codes": (index,),
            "values": {"soc": density * area},
        }
        for index, density in enumerate(densities)
    ]


def _maximize(layer="soc", **kwargs):
    goal = {
        "id": f"max-{layer}",
        "name": f"Most {layer}",
        "intervention_ids": ["restore"],
        "direction": "maximize",
        "unit": "value",
        "value_layer_id": layer,
        "counting": "treated_area",
    }
    goal.update(kwargs)
    return goal


def test_maximize_goal_breaks_lowest_cost_ties_without_raising_cost():
    plain = solve_model(build_model(_value_strata(), [_intervention()], [_goal()]))
    model = build_model(_value_strata(), [_intervention()], [_goal(), _maximize()])
    result = solve_model(model)
    assert result.status == "optimal"
    assert result.objective_cost == pytest.approx(plain.objective_cost)
    assert result.objective_cost == pytest.approx(5)
    assert result.variable_values[1] == pytest.approx(5)
    assert result.variable_values[0] == pytest.approx(0)
    assert result.goals[0]["achieved"] == pytest.approx(5)
    assert result.objectives[0]["value"] == pytest.approx(15)
    assert [stage["kind"] for stage in result.stages] == ["cost", "benefit"]


def test_highspy_backend_matches_scipy_when_installed():
    pytest.importorskip("highspy")
    model = build_model(_value_strata(), [_intervention()], [_goal(), _maximize()])
    scipy_result = solve_model(model)
    highspy_result = solve_model(model, backend="highspy", threads=1)
    assert highspy_result.status == "optimal"
    assert highspy_result.objective_cost == pytest.approx(scipy_result.objective_cost)
    assert highspy_result.objectives[0]["value"] == pytest.approx(
        scipy_result.objectives[0]["value"]
    )


def test_budget_objective_preserves_best_shortfall_before_cost():
    model = build_model(
        _value_strata(),
        [_intervention()],
        [_goal(amount=5), _maximize()],
        objective="best_progress",
        budget=3,
    )
    result = solve_model(model)
    assert result.status == "optimal"
    assert result.objective_cost == pytest.approx(3)
    assert result.weighted_shortfall == pytest.approx(0.4)
    assert result.variable_values[1] == pytest.approx(3)
    assert result.goals[0]["shortfall"] == pytest.approx(2)


def test_budget_mode_spends_spare_budget_on_benefit_before_saving_cost():
    model = build_model(
        _value_strata(),
        [_intervention()],
        [_goal(amount=2), _maximize()],
        objective="best_progress",
        budget=6,
    )
    result = solve_model(model)
    assert [stage["kind"] for stage in result.stages] == [
        "shortfall",
        "benefit",
        "cost",
    ]
    assert result.goals[0]["shortfall"] == pytest.approx(0)
    assert result.objective_cost == pytest.approx(6)
    assert result.objectives[0]["value"] == pytest.approx(18)


def test_budget_mode_without_objective_goals_minimizes_cost_after_shortfall():
    model = build_model(
        _value_strata(),
        [_intervention()],
        [_goal(amount=2)],
        objective="best_progress",
        budget=6,
    )
    result = solve_model(model)
    assert [stage["kind"] for stage in result.stages] == ["shortfall", "cost"]
    assert result.objective_cost == pytest.approx(2)


def test_max_benefit_requires_an_objective_goal_and_warns_without_a_cap():
    with pytest.raises(ValueError, match="at least one objective that maximizes"):
        build_model(
            _value_strata(), [_intervention()], [_goal()], objective="max_benefit"
        )
    model = build_model(
        _value_strata(), [_intervention()], [_maximize()], objective="max_benefit"
    )
    assert model.warnings
    result = solve_model(model)
    assert result.objectives[0]["value"] == pytest.approx(40)


def test_value_goal_needs_a_layer_with_eligible_area():
    with pytest.raises(ValueError, match="not available in the strata"):
        build_model(
            _value_strata(), [_intervention()], [_maximize(layer="biodiversity")]
        )


def test_weighted_objectives_do_not_depend_on_units():
    # Stratum 2 is second best for both layers; with equal weights it wins.
    def strata(b_scale):
        rows = _value_strata((1.0, 0.0, 0.8), area=1.0)
        for row, b in zip(rows, (0.0, 1.0, 0.8)):
            row["values"]["b"] = b * b_scale
        return rows

    goals = [
        _goal(amount=1, direction="at_most", id="cap"),
        _maximize("soc"),
        _maximize("b"),
    ]
    for b_scale in (1.0, 1000.0):
        result = solve_model(
            build_model(
                strata(b_scale), [_intervention()], goals, objective="max_benefit"
            )
        )
        assert result.variable_values[2] == pytest.approx(1)
        assert result.benefit == pytest.approx(1.6)
        assert [row["best"] for row in result.objectives] == pytest.approx(
            [1.0, b_scale]
        )
    weighted = build_model(
        strata(1.0),
        [_intervention()],
        [goals[0], _maximize("soc", weight=9), goals[2]],
        objective="max_benefit",
    )
    assert solve_model(weighted).variable_values[0] == pytest.approx(1)


@pytest.mark.parametrize(("first", "treated"), [("soc", 0), ("b", 1)])
def test_ordered_objectives_optimize_the_first_goal_first(first, treated):
    rows = _value_strata((1.0, 0.0, 0.8), area=1.0)
    for row, b in zip(rows, (0.0, 1.0, 0.8)):
        row["values"]["b"] = b
    order = [_maximize(first), _maximize("b" if first == "soc" else "soc")]
    model = build_model(
        rows,
        [_intervention()],
        [_goal(amount=1, direction="at_most", id="cap"), *order],
        objective="max_benefit",
        combination="ordered",
        tolerance=0,
    )
    result = solve_model(model)
    assert [stage["name"] for stage in result.stages] == [
        order[0]["id"],
        order[1]["id"],
        "cost",
    ]
    assert result.variable_values[treated] == pytest.approx(1)
    assert result.objectives[0]["share_of_best"] == pytest.approx(1)
    assert result.benefit is None


def test_value_goal_units_set_targets_in_layer_units():
    strata = _value_strata()
    at_least = {
        **_goal(amount=None, unit="value", value_layer_id="soc"),
        "amount": 12,
    }
    percent = {
        **_goal(amount=None, unit="percent_value", value_layer_id="soc"),
        "amount": 30,
    }
    for goal in (at_least, percent):
        result = solve_model(build_model(strata, [_intervention()], [goal]))
        # Lowest cost meets the value target on the densest stratum first.
        assert result.goals[0]["target"] == pytest.approx(12)
        assert result.goals[0]["achieved"] == pytest.approx(12)
        assert result.objective_cost == pytest.approx(4)


def test_planning_units_split_region_signatures_and_conserve_area():
    arr = np.full((2, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    region_masks = {"west": np.tile([True, True, False, False], (2, 1))}
    soc = np.arange(arr.size, dtype=np.float64).reshape(arr.shape)
    soc[0, 0] = np.nan
    result = build_planning_units(
        arr,
        areas,
        value_layers={"soc": soc},
        region_masks=region_masks,
        target_cells=1,
    )
    assert result.cell_width_pixels == 3
    assert sum(row["area_km2"] for row in result.strata) == pytest.approx(7)
    assert not result.eligible_mask[0, 0]
    assert result.value_nodata_area_km2 == pytest.approx(1)
    assert {row["region_ids"] for row in result.strata} == {(), ("west",)}
    assert (
        len({row["unit_id"] for row in result.strata if "west" in row["region_ids"]})
        == 1
    )


def test_parallel_planning_unit_quantization_matches_serial():
    arr = np.full((8, 8), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    values = np.arange(arr.size, dtype=np.float64).reshape(arr.shape)
    risk = values / (arr.size - 1)
    effectiveness = 1.0 - risk
    inputs = {
        "arr": arr,
        "pixel_areas_km2": areas,
        "value_layers": {"a": values, "b": values**2},
        "risk_values": risk,
        "intervention_effectiveness": {"restore": effectiveness},
        "target_cells": 8,
    }

    serial = build_planning_units(**inputs, worker_threads=1)
    parallel = build_planning_units(**inputs, worker_threads=3)

    np.testing.assert_array_equal(serial.unit_ids, parallel.unit_ids)
    np.testing.assert_array_equal(serial.stratum_ids, parallel.stratum_ids)
    assert serial.strata == parallel.strata


def test_value_bins_keep_exact_totals_and_split_distinct_values():
    rng = np.random.default_rng(3)
    arr = np.full((20, 20), 3, dtype=np.int16)
    areas = rng.uniform(0.5, 1.5, size=arr.shape)
    soc = rng.gamma(2.0, 30.0, size=arr.shape)
    for bins in (4, 32):
        units = build_planning_units(
            arr,
            areas,
            value_layers={"soc": soc},
            target_cells=1,
            value_layer_bins={"soc": bins},
        )
        assert len(units.strata) == bins
        assert sum(row["values"]["soc"] for row in units.strata) == pytest.approx(
            float(np.sum(soc * areas * 100.0))
        )
    few = np.where(soc > 60, 2.0, 1.0)
    units = build_planning_units(arr, areas, value_layers={"soc": few}, target_cells=1)
    densities = sorted(
        row["values"]["soc"] / row["area_km2"] / 100.0 for row in units.strata
    )
    assert densities == pytest.approx([1.0, 2.0])


def test_quantize_is_exact_for_few_values():
    values = np.array([[1.0, 5.0, 5.0, np.nan]])
    mask = np.isfinite(values)
    codes, representatives = quantize(values, mask, 8)
    assert codes.tolist() == [[0, 1, 1, -1]]
    assert list(representatives) == pytest.approx([1.0, 5.0])


@pytest.mark.parametrize(
    "counts",
    [
        {"soc": 32, "habitat": 32},
        {"soc": 2, "habitat": 32},
        {"soc": 16, "habitat": 8},
        {"soc": 32, "habitat": 32, "slope": 32},
    ],
)
def test_each_value_layer_keeps_its_requested_resolution(counts):
    rows, cols = np.indices((32, 32))
    layers = {"soc": rows, "habitat": cols, "slope": rows + cols}
    arr = np.full(rows.shape, 3, dtype=np.int16)
    units = build_planning_units(
        arr,
        np.ones(arr.shape),
        value_layers={key: layers[key] for key in counts},
        value_layer_bins={key: count for key, count in counts.items() if count != 32},
        target_cells=1,
    )
    assert units.value_bins == counts
    for index, (layer_id, count) in enumerate(counts.items()):
        assert len({row["value_codes"][index] for row in units.strata}) == count
        assert sum(row["values"][layer_id] for row in units.strata) == pytest.approx(
            layers[layer_id].sum() * 100.0
        )


def test_strata_guard_counts_actual_combinations_without_coarsening():
    values = np.arange(64, dtype=np.float64).reshape(8, 8)
    arr = np.full(values.shape, 3, dtype=np.int16)
    kwargs = {
        "value_layers": {"soc": values, "habitat": values, "slope": values},
        "target_cells": 1,
    }
    units = build_planning_units(arr, np.ones(arr.shape), max_strata=32, **kwargs)
    assert len(units.strata) == 32
    assert units.value_bins == {"soc": 32, "habitat": 32, "slope": 32}
    with pytest.raises(
        ValueError, match=r"32 planning strata, exceeding the maximum of 31"
    ):
        build_planning_units(arr, np.ones(arr.shape), max_strata=31, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"value_layer_bins": {"soc": 1}},
        {"value_layer_bins": {"soc": 1025}},
        {"value_layer_bins": {"soc": 4.5}},
        {"value_layer_bins": {"soc": True}},
        {"value_layer_bins": {"unknown": 16}},
        {"risk_bins": 1},
        {"max_strata": 0},
    ],
)
def test_invalid_resolution_settings_are_rejected(kwargs):
    arr = np.full((2, 2), 3, dtype=np.int16)
    with pytest.raises(ValueError):
        build_planning_units(
            arr, np.ones(arr.shape), value_layers={"soc": np.ones(arr.shape)}, **kwargs
        )


def test_risk_bins_are_independent_of_value_layer_bins():
    values = np.arange(64, dtype=np.float64).reshape(8, 8)
    arr = np.full(values.shape, 3, dtype=np.int16)
    units = build_planning_units(
        arr,
        np.ones(arr.shape),
        value_layers={"soc": values},
        value_layer_bins={"soc": 16},
        risk_values=values / 64.0,
        risk_bins=8,
        target_cells=1,
    )
    assert len({row["value_codes"][0] for row in units.strata}) == 16
    assert len({row["risk_code"] for row in units.strata}) == 8


def test_intervention_cost_raster_groups_strata_by_cost_without_splitting_them():
    # Four 2x2 units: the left two average 1.5, the right two cost 3.
    arr = np.full((4, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    costs = np.full(arr.shape, 3.0)
    costs[:, 0] = 1.0
    costs[:, 1] = 2.0
    plain = build_planning_units(arr, areas, target_cells=4)
    units = build_planning_units(
        arr,
        areas,
        intervention_costs={"restore": costs},
        intervention_cost_bins={"restore": 2},
        target_cells=4,
    )
    assert len(units.strata) == len(plain.strata) == 4
    assert sorted(row["intervention_costs"]["restore"] for row in units.strata) == [
        1.5,
        1.5,
        3.0,
        3.0,
    ]
    model = build_model(units.strata, [_intervention()], [_goal(amount=8)])
    assert len(model.group_records) == 2
    result = solve_model(model)
    assert result.objective_cost == pytest.approx(8 * 1.5)


def test_missing_intervention_cost_excludes_only_that_intervention():
    arr = np.full((4, 4), 3, dtype=np.int16)
    costs = np.ones(arr.shape)
    costs[0, :] = np.nan
    other = {**_intervention(), "id": "other", "name": "Other"}
    units = build_planning_units(
        arr,
        np.ones(arr.shape),
        intervention_costs={"restore": costs},
        target_cells=1,
    )
    model = build_model(
        units.strata,
        [_intervention(), other],
        [
            _goal(amount=1),
            _goal(amount=1, id="other-target", intervention_ids=["other"]),
        ],
    )
    eligible_area = {"restore": 0.0, "other": 0.0}
    for variable in model.variable_records:
        group = model.group_records[variable["group_index"]]
        eligible_area[variable["intervention_id"]] += group["area_km2"]
    assert eligible_area == {"restore": 12.0, "other": 16.0}


def test_effectiveness_raster_guides_effective_area_and_reports_written_effect():
    arr = np.full((1, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    effectiveness = np.array([[0.4, 0.41, 0.8, 1.0]], dtype=np.float64)
    intervention = _intervention()
    goal = _goal(amount=0.41, counting="effective_area")
    units = build_planning_units(
        arr,
        areas,
        intervention_effectiveness={"restore": effectiveness},
        intervention_effectiveness_bins={"restore": 2},
        target_cells=1,
    )
    model = build_model(units.strata, [intervention], [goal])
    result = solve_model(model)
    _classes, intervention_ids, _share, summary = build_allocation_arrays(
        arr,
        np.ones(arr.shape, dtype=np.int32),
        areas,
        units,
        model,
        result,
        [intervention],
        intervention_effectiveness={"restore": effectiveness},
    )
    allocated = intervention_ids == 1
    assert np.flatnonzero(allocated).tolist() == [3]
    assert summary["goals"][0]["achieved"] == pytest.approx(1.0)


def test_effectiveness_raster_nodata_and_range_validation():
    arr = np.full((1, 3), 3, dtype=np.int16)
    effectiveness = np.array([[0.2, np.nan, 0.8]])
    units = build_planning_units(
        arr,
        np.ones(arr.shape),
        intervention_effectiveness={"restore": effectiveness},
        target_cells=1,
    )
    model = build_model(units.strata, [_intervention()], [_goal(amount=1)])
    eligible_area = sum(
        group["area_km2"]
        for variable in model.variable_records
        if variable["intervention_id"] == "restore"
        for group in [model.group_records[variable["group_index"]]]
    )
    assert eligible_area == pytest.approx(2)
    with pytest.raises(ValueError, match="between zero and one"):
        build_planning_units(
            arr,
            np.ones(arr.shape),
            intervention_effectiveness={"restore": np.array([[0.2, 1.2, 0.8]])},
        )


def test_effectiveness_raster_is_combined_with_risk_for_net_bau_goals():
    arr = np.full((1, 4), 1, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    risk = np.array([[0.1, 0.2, 0.8, 1.0]])
    effectiveness = np.array([[0.1, 0.2, 0.8, 1.0]])
    intervention = {**_intervention(), "arr_classes": [1]}
    goal = _goal(amount=0.9, counting="net_bau")
    units = build_planning_units(
        arr,
        areas,
        risk_values=risk,
        risk_bins=4,
        intervention_effectiveness={"restore": effectiveness},
        intervention_effectiveness_bins={"restore": 4},
        target_cells=1,
    )
    model = build_model(units.strata, [intervention], [goal])
    result = solve_model(model)
    _classes, intervention_ids, _share, summary = build_allocation_arrays(
        arr,
        np.ones(arr.shape, dtype=np.int32),
        areas,
        units,
        model,
        result,
        [intervention],
        intervention_effectiveness={"restore": effectiveness},
        risk_values=risk,
    )
    assert np.flatnonzero(intervention_ids == 1).tolist() == [3]
    assert summary["goals"][0]["achieved"] == pytest.approx(1.0)


def test_exclusion_mask_unions_regions_and_land_cover_classes():
    regions = {"park": np.array([[True, False, False, False]])}
    land_cover = np.array([[10, 20, 30, 20]])
    mask = compile_exclusion_mask(
        {"region_ids": ["park"], "land_cover_classes": [20]},
        (1, 4),
        regions,
        land_cover,
    )
    assert mask.tolist() == [[True, True, False, True]]
    assert compile_exclusion_mask({}, (1, 4)) is None
    with pytest.raises(ValueError, match="unavailable"):
        compile_exclusion_mask({"region_ids": ["missing"]}, (1, 4))


def test_scope_masks_union_regions_and_intersect_land_cover():
    region_masks = {
        "north": np.array([[True, True, False, False]]),
        "south": np.array([[False, False, True, True]]),
    }
    land_cover = np.array([[10, 20, 10, 20]])
    interventions, goals, masks = compile_scope_masks(
        [
            {
                **_intervention(),
                "region_ids": ["north", "south"],
                "land_cover_classes": [10],
            }
        ],
        [
            {
                **_goal(amount=1),
                "region_ids": ["north"],
                "land_cover_classes": [10],
            }
        ],
        region_masks=region_masks,
        land_cover=land_cover,
    )
    intervention_mask = masks[interventions[0]["_scope_id"]]
    goal_mask = masks[goals[0]["_scope_id"]]
    assert intervention_mask.tolist() == [[True, False, True, False]]
    assert goal_mask.tolist() == [[True, False, False, False]]


def test_scope_masks_compile_more_than_62_regions_into_distinct_row_scopes():
    region_masks = {
        f"region-{index}": np.array([[index == 0, index == 1]]) for index in range(63)
    }
    interventions, _goals, masks = compile_scope_masks(
        [{**_intervention(), "region_ids": list(region_masks)}],
        [],
        region_masks=region_masks,
    )
    units = build_planning_units(
        np.full((1, 2), 3, dtype=np.int16),
        np.ones((1, 2), dtype=np.float64),
        region_masks=masks,
    )
    assert len(masks) == 1
    assert interventions[0]["_scope_id"] in {
        region_id for row in units.strata for region_id in row["region_ids"]
    }


def test_scoped_intervention_and_goal_are_applied_to_scope_mask():
    arr = np.full((1, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    land_cover = np.array([[10, 20, 10, 20]])
    interventions, goals, masks = compile_scope_masks(
        [
            {
                **_intervention(),
                "region_ids": ["west"],
                "land_cover_classes": [10],
            }
        ],
        [
            {
                **_goal(amount=1),
                "region_ids": ["west"],
                "land_cover_classes": [10],
            }
        ],
        region_masks={"west": np.array([[True, True, False, False]])},
        land_cover=land_cover,
    )
    units = build_planning_units(
        arr,
        areas,
        land_types=np.ones(arr.shape, dtype=np.int32),
        region_masks=masks,
    )
    model = build_model(units.strata, interventions, goals)
    assert len(model.variable_records) == 1
    assert model.variable_records[0]["intervention_id"] == "restore"
    assert (
        model.group_records[model.variable_records[0]["group_index"]]["area_km2"] == 1
    )


def test_model_rejects_net_goals_without_bounded_risk():
    strata = [
        {
            "stratum_id": 0,
            "unit_id": 0,
            "arr_class": 1,
            "land_type": 1,
            "area_km2": 10,
            "region_ids": ("national",),
        }
    ]
    intervention = {
        "id": "avoid",
        "name": "Avoid",
        "arr_classes": [1],
        "effectiveness": 1.0,
        "relative_cost_per_km2": 1.0,
    }
    goal = _goal(
        intervention_ids=["avoid"],
        counting="net_bau",
        amount=1,
    )
    with pytest.raises(ValueError, match="requires bounded risk data"):
        build_model(strata, [intervention], [goal])


def test_percent_region_uses_the_full_selected_area_denominator():
    model = build_model(
        _value_strata(),
        [_intervention()],
        [_goal(amount=20, unit="percent_region")],
        region_areas_km2={"national": 100},
    )
    goal = model.goal_records[0]
    assert goal["_target"] == pytest.approx(20)
    assert goal["_denominator_area_km2"] == pytest.approx(100)


def test_percent_region_uses_scoped_area_when_goal_has_region_scope():
    strata = _value_strata()
    for stratum in strata:
        stratum["region_ids"] = ("national", "west")
    model = build_model(
        strata,
        [_intervention()],
        [_goal(amount=20, unit="percent_region", _scope_id="west")],
        region_areas_km2={"national": 100, "west": 40},
    )
    goal = model.goal_records[0]
    assert goal["_target"] == pytest.approx(8)
    assert goal["_denominator_area_km2"] == pytest.approx(40)


def test_outcome_response_goal_and_shared_goal_area_are_reported():
    arr = np.full((1, 4), 3, dtype=np.int16)
    land = np.ones(arr.shape, dtype=np.int32)
    areas = np.ones(arr.shape, dtype=np.float64)
    intervention = {
        **_intervention(),
        "outcome_responses": {
            "soc_gain": {
                "value_per_ha": 0.1,
                "unit": "t C",
                "period": "by target year",
            }
        },
    }
    goals = [
        _goal(amount=20, outcome_id="soc_gain", unit="outcome"),
        _goal(id="area-target", amount=2, unit="km2"),
    ]
    units = build_planning_units(arr, areas, land_types=land, target_cells=1)
    model = build_model(units.strata, [intervention], goals)
    result = solve_model(model)
    _classes, intervention_ids, _share, summary = build_allocation_arrays(
        arr, land, areas, units, model, result, [intervention]
    )
    assert np.count_nonzero(intervention_ids == 1) == 2
    assert summary["goals"][0]["achieved"] == pytest.approx(20)
    assert summary["goals"][0]["unit"] == "t C"
    assert summary["goal_overlaps"] == [
        {
            "goal_ids": ["restore-target", "area-target"],
            "allocated_area_km2": pytest.approx(2),
        }
    ]


def test_outcome_goal_rejects_selected_interventions_without_a_response():
    intervention = {
        **_intervention(),
        "outcome_responses": {
            "soc_gain": {
                "value_per_ha": 0.1,
                "unit": "t C",
                "period": "by target year",
            }
        },
    }
    other = {
        **_intervention(),
        "id": "other",
        "name": "Other",
        "outcome_responses": {},
    }
    goal = _goal(
        amount=10,
        unit="outcome",
        outcome_id="soc_gain",
        intervention_ids=["restore", "other"],
    )
    with pytest.raises(ValueError, match="no 'soc_gain' response"):
        build_model(_value_strata(), [intervention, other], [goal])


def test_whole_pixel_writer_reports_realized_goal_and_objective_values():
    arr = np.full((1, 4), 3, dtype=np.int16)
    land = np.ones(arr.shape, dtype=np.int32)
    areas = np.ones(arr.shape, dtype=np.float64)
    soc = np.array([[1.0, 4.0, 2.0, 3.0]])
    units = build_planning_units(
        arr, areas, land_types=land, value_layers={"soc": soc}, target_cells=1
    )
    model = build_model(units.strata, [_intervention()], [_goal(amount=2), _maximize()])
    result = solve_model(model)
    classes, intervention_ids, treated_share, summary = build_allocation_arrays(
        arr,
        land,
        areas,
        units,
        model,
        result,
        [_intervention()],
        value_layers={"soc": soc},
    )
    assert intervention_ids.tolist() == [[0, 1, 0, 1]]
    assert np.all(classes[intervention_ids == 1] == 3)
    assert summary["whole_pixel_feasible"]
    assert summary["goals"][0]["achieved"] == pytest.approx(2)
    # 4 + 3 t/ha on two 1 km² (100 ha) pixels.
    assert summary["objectives"][0]["value"] == pytest.approx(700)
    assert summary["objectives"][0]["share_of_best"] == pytest.approx(1)
    # Two of the unit's four pixels are treated.
    assert np.all(treated_share[intervention_ids == 1] == 50)


def test_writer_meets_value_goals_on_written_pixels():
    arr = np.full((1, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    soc = np.array([[1.0, 2.0, 3.0, 4.0]])
    units = build_planning_units(
        arr, areas, value_layers={"soc": soc}, target_cells=10**9
    )
    goal = {**_goal(unit="value", value_layer_id="soc"), "amount": 500}
    model = build_model(units.strata, [_intervention()], [goal])
    result = solve_model(model)
    # The LP needs 1 km² at 400 plus 1/3 km² at 300; pixels round up to two.
    assert result.objective_cost == pytest.approx(4 / 3)
    _, intervention_ids, _, summary = build_allocation_arrays(
        arr,
        np.ones(arr.shape, dtype=np.int32),
        areas,
        units,
        model,
        result,
        [_intervention()],
        value_layers={"soc": soc},
    )
    assert intervention_ids.tolist() == [[0, 0, 1, 1]]
    assert summary["goals"][0]["achieved"] == pytest.approx(700)
    assert summary["goals"][0]["measure"] == "value"
    assert summary["whole_pixel_feasible"]


def _solved(arr, goals, interventions=None, value_layers=None, **unit_kwargs):
    interventions = interventions or [_intervention()]
    areas = np.ones(arr.shape, dtype=np.float64)
    units = build_planning_units(
        arr, areas, value_layers=value_layers, target_cells=10**9, **unit_kwargs
    )
    model = build_model(units.strata, interventions, goals)
    result = solve_model(model)
    assert result.status == "optimal"
    return units, areas, model, result, interventions


def _partial_strata(units, demands):
    used = {}
    for (stratum_id, _), area in demands.items():
        used[stratum_id] = used.get(stratum_id, 0.0) + area
    return [s for s, area in used.items() if area < units.strata[s]["area_km2"] - 1e-9]


def test_compactness_prefers_block_at_equal_cost():
    arr = np.full((4, 4), 3, dtype=np.int16)
    units, areas, model, result, interventions = _solved(arr, [_goal(amount=4)])
    compact = improve_compactness(units, areas, model, result, interventions)
    boundaries = compact.report["model_boundary_km"]
    # Tie-rule placement is a row-major 1x4 strip; the compact choice is a 2x2 block.
    assert boundaries["tie_rule"] == pytest.approx(10)
    assert boundaries["selected"] == pytest.approx(8)
    assert compact.report["milp_status"] == "optimal"
    assert compact.report["primary_loss_percent"] == pytest.approx(0)
    assert compact.report["cost"] == pytest.approx(result.objective_cost)
    _, _, _, summary = build_allocation_arrays(
        arr,
        np.ones(arr.shape, dtype=np.int32),
        areas,
        units,
        model,
        result,
        interventions,
        stratum_demands=compact.stratum_demands,
        compact_fill="same_intervention",
    )
    assert summary["goals"][0]["achieved"] == pytest.approx(4)
    patches = summary["patches"]["by_intervention"]["restore"]
    assert patches["n_patches"] == 1
    assert patches["boundary_km"] == pytest.approx(8)


def test_action_pair_weights_measure_intervention_boundaries():
    adjacency = compute_stratum_adjacency(
        np.array([[0, 1]], dtype=np.int32), np.ones((1, 2), dtype=np.float64)
    )
    records = [{"intervention_id": "a"}, {"intervention_id": "b"}]
    allocation = {(0, 0): 1.0, (1, 1): 1.0}
    weights = {
        "a": {"a": 1.0, "b": 0.0},
        "b": {"a": 0.0, "b": 1.0},
    }

    neutral = optimization._model_boundary(
        allocation,
        records,
        adjacency,
        np.array([3.0, 3.0]),
        "same_intervention",
        weights,
    )
    weights["a"]["b"] = weights["b"]["a"] = 1.0
    connected = optimization._model_boundary(
        allocation,
        records,
        adjacency,
        np.array([3.0, 3.0]),
        "same_intervention",
        weights,
    )
    weights["a"]["b"] = weights["b"]["a"] = -1.0
    discouraged = optimization._model_boundary(
        allocation,
        records,
        adjacency,
        np.array([3.0, 3.0]),
        "same_intervention",
        weights,
    )
    assert neutral == pytest.approx(6.0)
    assert connected == pytest.approx(4.0)
    assert discouraged == pytest.approx(8.0)


def test_action_pair_weights_are_used_by_the_compactness_milp():
    arr = np.array([[3, 2], [3, 2]], dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    interventions = [
        {**_intervention(), "id": "a", "arr_classes": [3]},
        {**_intervention(), "id": "b", "arr_classes": [2]},
    ]
    units = build_planning_units(arr, areas, target_cells=10**9)
    goals = [
        _goal(amount=2, id="a-target", intervention_ids=["a"]),
        _goal(amount=2, id="b-target", intervention_ids=["b"]),
    ]
    model = build_model(units.strata, interventions, goals)
    result = solve_model(model)
    assert result.status == "optimal"
    weights = {
        "a": {"a": 1.0, "b": 0.75},
        "b": {"a": 0.75, "b": 1.0},
    }

    compact = improve_compactness(
        units,
        areas,
        model,
        result,
        interventions,
        action_pair_weights=weights,
    )

    assert compact.report["milp_status"] == "optimal"
    assert compact.report["adjacency"] == "action_pair_weights"
    assert compact.report["action_pair_weights"] == weights
    assert compact.report["model_boundary_km"]["selected"] == pytest.approx(9.0)
    assert sum(compact.stratum_demands.values()) == pytest.approx(4.0)


def test_fast_compactness_skips_spatial_milp(monkeypatch):
    arr = np.full((4, 4), 3, dtype=np.int16)
    units, areas, model, result, interventions = _solved(arr, [_goal(amount=4)])

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Greedy mode must not construct or solve the MILP.")

    monkeypatch.setattr(optimization, "_solve_milp", fail_if_called)
    compact = improve_compactness(
        units, areas, model, result, interventions, mode="fast"
    )

    assert compact.report["strategy"] == "fast"
    assert compact.report["exact_solve_skipped"] is True
    assert compact.report["reason"] == (
        "Fast mode selected the greedy or tie-rule allocation."
    )
    assert sum(compact.stratum_demands.values()) == pytest.approx(4)


def test_balanced_mode_uses_full_spatial_model_below_safety_limit():
    arr = np.full((4, 4), 3, dtype=np.int16)
    units, areas, model, result, interventions = _solved(arr, [_goal(amount=4)])
    compact = improve_compactness(
        units, areas, model, result, interventions, mode="balanced"
    )
    assert compact.report["strategy"] == "balanced"
    assert compact.report["candidate_scope"] == "all_variables"
    assert compact.report["exact_solve_skipped"] is False
    assert compact.report["optimality_gap_scope"] == "all_eligible_pairs"
    assert sum(compact.stratum_demands.values()) == pytest.approx(4)


def test_balanced_mode_refines_a_bounded_neighborhood_over_limit():
    arr = np.full((4, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    interventions = [_intervention()]
    units = build_planning_units(arr, areas, target_cells=4)
    model = build_model(units.strata, interventions, [_goal(amount=4)])
    result = solve_model(model)
    compact = improve_compactness(
        units,
        areas,
        model,
        result,
        interventions,
        mode="balanced",
        max_candidates=2,
    )
    assert compact.report["candidate_scope"] == "incumbent_neighborhood"
    assert compact.report["candidates"] <= 2
    assert compact.report["optimality_gap_scope"] == "incumbent_neighborhood"
    assert compact.report["candidate_domain_optimality_certified"] is False
    assert compact.report["estimated_milp"]["columns_upper_bound"] > 0
    assert compact.report["estimated_milp"]["rows_upper_bound"] > 0
    assert compact.report["estimated_milp"]["nonzeros_upper_bound"] > 0
    assert sum(compact.stratum_demands.values()) == pytest.approx(4)


def test_adaptive_candidate_search_preserves_incumbent_and_expands_radius():
    adjacency = optimization.StratumAdjacency(
        n_strata=4,
        pair_a=np.array([0, 1, 2], dtype=np.int32),
        pair_b=np.array([1, 2, 3], dtype=np.int32),
        shared_km=np.array([4.0, 3.0, 2.0]),
        outer_km=np.zeros(4),
    )
    groups = [
        {"source_stratum_ids": [0]},
        {"source_stratum_ids": [1]},
        {"source_stratum_ids": [2]},
        {"source_stratum_ids": [3]},
    ]
    variables = [{"group_index": index} for index in range(4)]
    incumbent = {(0, 0): 1.0}

    balanced, balanced_report = optimization._adaptive_spatial_candidate_pairs(
        incumbent, variables, groups, adjacency, 4, 10, 1
    )
    thorough, thorough_report = optimization._adaptive_spatial_candidate_pairs(
        incumbent, variables, groups, adjacency, 4, 10, 2
    )

    assert (0, 0) in balanced
    assert (1, 1) in balanced
    assert (2, 2) not in balanced
    assert (2, 2) in thorough
    assert (3, 3) not in thorough
    assert thorough_report["candidate_radius"] == 2
    assert balanced_report["candidate_scope"] == "incumbent_neighborhood"


def test_full_mode_reports_safety_limit_without_constructing_milp(monkeypatch):
    arr = np.full((4, 4), 3, dtype=np.int16)
    units, areas, model, result, interventions = _solved(arr, [_goal(amount=4)])

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Full mode must not exceed the explicit safety limit.")

    monkeypatch.setattr(optimization, "_solve_milp", fail_if_called)
    compact = improve_compactness(
        units, areas, model, result, interventions, mode="full", max_candidates=0
    )
    assert compact.report["exact_solve_skipped"] is True
    assert "Full mode requested all eligible pairs" in compact.report["reason"]


def test_compactness_never_selects_untreated_units_or_splits_many():
    # Four 2x2 units of 4 km²: 6 km² must be one full unit plus one partial unit,
    # never three partial units or a selected unit with no treatment.
    arr = np.full((4, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    units = build_planning_units(arr, areas, target_cells=4)
    model = build_model(units.strata, [_intervention()], [_goal(amount=6)])
    result = solve_model(model)
    compact = improve_compactness(units, areas, model, result, [_intervention()])
    assert sorted(compact.stratum_demands.values()) == pytest.approx([2, 4])
    assert len(_partial_strata(units, compact.stratum_demands)) == 1


def test_compactness_balances_benefit_and_boundary_with_correct_direction():
    arr = np.full((1, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    values = np.array([[1.0, 0.9, 0.9, 1.0]])
    interventions = [_intervention()]
    units = build_planning_units(
        arr, areas, value_layers={"soc": values}, target_cells=10**9
    )
    model = build_model(
        units.strata,
        interventions,
        [_goal(amount=1), _maximize()],
        objective="max_benefit",
        budget=2,
    )
    result = solve_model(model)
    efficient = improve_compactness(
        units, areas, model, result, interventions, balance="efficient"
    )
    compact = improve_compactness(
        units, areas, model, result, interventions, balance="compact"
    )
    assert efficient.report["strength"] > 0
    assert compact.report["strength"] == pytest.approx(4 * efficient.report["strength"])
    assert compact.report["model_boundary_km"]["selected"] <= (
        efficient.report["model_boundary_km"]["selected"] + 1e-8
    )
    assert compact.report["primary_loss_percent"] <= 10.0 + 1e-8
    assert compact.report["primary_objective"] == "benefit"
    assert compact.report["primary_final"] <= (compact.report["primary_optimum"] + 1e-8)
    assert compact.report["primary_final"] == pytest.approx(0.95, abs=0.06)


def test_compactness_boundary_penalty_can_trade_cost_for_boundary():
    arr = np.full((4, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    costs = np.ones(arr.shape, dtype=np.float64)
    costs[1:3, 1:3] = 2.0
    units = build_planning_units(
        arr, areas, intervention_costs={"restore": costs}, target_cells=10**9
    )
    interventions = [_intervention()]
    model = build_model(units.strata, interventions, [_goal(amount=4)])
    result = solve_model(model)
    efficient = improve_compactness(
        units, areas, model, result, interventions, strength=0
    )
    compact = improve_compactness(
        units,
        areas,
        model,
        result,
        interventions,
        strength=100,
        max_loss_percent=50,
    )

    assert compact.report["cost"] <= result.objective_cost * 1.5 + 1e-8
    assert compact.report["cost"] > result.objective_cost
    assert compact.report["cost"] >= efficient.report["cost"]
    assert compact.report["model_boundary_km"]["selected"] <= (
        efficient.report["model_boundary_km"]["selected"] + 1e-8
    )
    assert compact.report["model_boundary_km"]["selected"] == pytest.approx(8)
    assert compact.report["candidate_set"] == "all_variables"


def test_compactness_zero_cost_optimum_uses_finite_normalization():
    arr = np.full((2, 2), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    free = {**_intervention(), "relative_cost_per_km2": 0.0}
    units = build_planning_units(arr, areas, target_cells=10**9)
    model = build_model(units.strata, [free], [_goal(amount=2)])
    result = solve_model(model)
    compact = improve_compactness(units, areas, model, result, [free])

    assert compact.report["primary_optimum"] == 0
    assert np.isfinite(compact.report["strength"])
    assert compact.report["primary_loss_percent"] == pytest.approx(0)


def test_compactness_never_relaxes_best_progress_shortfall():
    arr = np.full((2, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    values = np.arange(1, 9, dtype=np.float64).reshape(arr.shape)
    interventions = [_intervention()]
    units = build_planning_units(
        arr, areas, value_layers={"soc": values}, target_cells=10**9
    )
    model = build_model(
        units.strata,
        interventions,
        [_goal(amount=4), _maximize()],
        objective="best_progress",
        budget=2,
    )
    result = solve_model(model)
    compact = improve_compactness(
        units,
        areas,
        model,
        result,
        interventions,
        strength=100,
        max_loss_percent=50,
    )

    assert compact.report["stage_values"]["shortfall"] <= (
        result.stages[0]["value"] + 1e-7
    )


def test_compactness_uses_preset_when_calibration_anchor_times_out(monkeypatch):
    arr = np.full((2, 2), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    units, _, model, result, interventions = _solved(arr, [_goal(amount=2)])
    calls = []

    def solve_with_timeout(
        objective,
        integrality,
        lower,
        upper,
        matrix,
        row_lower,
        row_upper,
        backend,
        time_limit,
        threads,
        warm_start,
        killed_callback,
        mip_rel_gap,
        timings=None,
    ):
        calls.append(warm_start)
        if len(calls) == 1:
            return "time_limit", None, None
        if len(calls) == 2:
            return "optimal", warm_start.copy(), 0.0
        return "time_limit", None, None

    monkeypatch.setattr(optimization, "_solve_milp", solve_with_timeout)
    compact = improve_compactness(
        units, areas, model, result, interventions, time_limit=10
    )

    assert compact.report["strength_source"] == "preset_fallback"
    assert compact.report["strength"] == pytest.approx(
        optimization.DEFAULT_COMPACTNESS_STRENGTH
    )
    assert set(compact.report["solver_stages"]) == {
        "anchor_optimal",
        "anchor_compact",
        "balanced",
    }


@pytest.mark.parametrize(
    ("solver_gap", "reported_gap"), [(float("inf"), None), (0.25, 0.25)]
)
def test_compactness_reports_json_safe_gap(
    monkeypatch, tmp_path, solver_gap, reported_gap
):
    arr = np.full((2, 2), 3, dtype=np.int16)
    units, areas, model, result, interventions = _solved(arr, [_goal(amount=2)])

    def time_limited_milp(
        objective,
        integrality,
        lower,
        upper,
        matrix,
        row_lower,
        row_upper,
        backend,
        time_limit,
        threads,
        warm_start,
        killed_callback,
        mip_rel_gap,
        timings=None,
    ):
        return "feasible_limit", warm_start.copy(), solver_gap

    monkeypatch.setattr(optimization, "_solve_milp", time_limited_milp)
    compact = improve_compactness(
        units, areas, model, result, interventions, time_limit=10
    )
    path = tmp_path / "plan.json"
    save_ldn_planning_json(
        path,
        optimization_summary={"compactness": compact.report},
        extra_data={"input_checksums": {}},
    )
    report = json.loads(path.read_text(encoding="utf-8"))["optimization"]["compactness"]
    assert report["milp_status"] == "feasible_limit"
    assert report["milp_gap"] == reported_gap
    assert report["solver_stages"]["anchor_optimal"]["gap"] == reported_gap


def test_greedy_fallback_is_deterministic_with_one_partial_unit_per_group():
    arr = np.full((4, 4), 3, dtype=np.int16)
    other = {**_intervention(), "id": "other", "name": "Other"}
    goals = [
        _goal(amount=3),
        _goal(amount=3, id="other-target", intervention_ids=["other"]),
    ]
    areas = np.ones(arr.shape, dtype=np.float64)
    units = build_planning_units(arr, areas, target_cells=4)
    model = build_model(units.strata, [_intervention(), other], goals)
    result = solve_model(model)
    runs = [
        improve_compactness(
            units, areas, model, result, [_intervention(), other], max_candidates=0
        )
        for _ in range(2)
    ]
    assert runs[0].report["method"] in ("greedy", "tie_rule")
    assert runs[0].report["strength_source"] == "greedy_fallback"
    assert runs[0].stratum_demands == runs[1].stratum_demands
    totals = {}
    for (_, intervention_id), area in runs[0].stratum_demands.items():
        totals[intervention_id] = totals.get(intervention_id, 0.0) + area
    assert totals == pytest.approx({"restore": 3, "other": 3})
    assert len(_partial_strata(units, runs[0].stratum_demands)) <= 1


def test_compact_fill_grows_partial_unit_from_treated_neighbours():
    arr = np.full((2, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    units = build_planning_units(arr, areas, target_cells=2)
    model = build_model(units.strata, [_intervention()], [_goal(amount=6)])
    result = solve_model(model)
    compact = improve_compactness(units, areas, model, result, [_intervention()])
    boundaries = {}
    for fill in (None, "same_intervention"):
        _, _, _, summary = build_allocation_arrays(
            arr,
            np.ones(arr.shape, dtype=np.int32),
            areas,
            units,
            model,
            result,
            [_intervention()],
            stratum_demands=compact.stratum_demands,
            compact_fill=fill,
        )
        boundaries[fill] = summary["patches"]["by_intervention"]["restore"]
    # Row-major fill leaves an L shape; compact fill completes a 2x3 block.
    assert boundaries[None]["boundary_km"] == pytest.approx(12)
    assert boundaries["same_intervention"]["boundary_km"] == pytest.approx(10)
    assert boundaries["same_intervention"]["n_patches"] == 1


def test_patch_metrics_use_eight_connected_patches():
    raster = np.array([[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    metrics = allocation_patch_metrics(
        raster, np.ones(raster.shape), {"a": 1}, min_patch_km2=2
    )["by_intervention"]["a"]
    assert metrics["n_patches"] == 2
    assert metrics["largest_patch_km2"] == pytest.approx(2)
    assert metrics["median_patch_km2"] == pytest.approx(2)
    assert metrics["share_in_large_patches"] == pytest.approx(1)
    assert metrics["boundary_km"] == pytest.approx(14)


def test_blockwise_adjacency_matches_whole_raster():
    rng = np.random.default_rng(1)
    ids = rng.integers(-1, 6, size=(11, 7)).astype(np.int32)
    areas = rng.uniform(0.5, 2.0, size=ids.shape)
    whole = compute_stratum_adjacency(ids, areas, block_rows=100)
    blocks = compute_stratum_adjacency(ids, areas, block_rows=3)
    np.testing.assert_array_equal(whole.pair_a, blocks.pair_a)
    np.testing.assert_array_equal(whole.pair_b, blocks.pair_b)
    np.testing.assert_allclose(whole.shared_km, blocks.shared_km)
    np.testing.assert_allclose(whole.outer_km, blocks.outer_km)
    # Every pixel edge is counted once: total perimeter equals all stratum edges.
    sides = np.sqrt(areas)
    inside = ids >= 0
    expected_outer_border = (
        sides[0][inside[0]].sum()
        + sides[-1][inside[-1]].sum()
        + sides[:, 0][inside[:, 0]].sum()
        + sides[:, -1][inside[:, -1]].sum()
    )
    assert whole.outer_km.sum() >= expected_outer_border - 1e-9


def test_highspy_compactness_matches_scipy_when_installed():
    pytest.importorskip("highspy")
    arr = np.full((4, 4), 3, dtype=np.int16)
    units, areas, model, result, interventions = _solved(arr, [_goal(amount=5)])
    scipy_run = improve_compactness(units, areas, model, result, interventions)
    highs_run = improve_compactness(
        units, areas, model, result, interventions, backend="highspy", threads=1
    )
    assert highs_run.report["model_boundary_km"]["selected"] == pytest.approx(
        scipy_run.report["model_boundary_km"]["selected"]
    )


def test_optimize_allocation_reports_compactness_and_patches(tmp_path):
    pytest.importorskip("osgeo")
    arr = np.full((4, 4), 3, dtype=np.int16)
    report, path = optimize_allocation(
        arr,
        np.ones(arr.shape),
        [_intervention()],
        [_goal(amount=4)],
        geotransform=(0, 1, 0, 0, 0, -1),
        projection="",
        output_path=str(tmp_path / "allocation.tif"),
        settings={
            "planning_unit_target_cells": 10**9,
            "compactness_action_weights": {"restore": {"restore": 1.0}},
        },
    )
    assert path is not None
    assert report["compactness"]["mode"] == "balanced"
    assert report["settings"]["planning_unit_target_cells"] == 10**9
    assert report["settings"]["compactness_max_candidates"] == 100_000
    assert report["settings"]["compactness_mode"] == "balanced"
    assert report["compactness"]["action_pair_weights"] == {"restore": {"restore": 1.0}}
    assert report["runtime_seconds"]["planning_units"] >= 0
    assert report["runtime_seconds"]["lp_model"] >= 0
    assert report["runtime_seconds"]["lp_solve"] >= 0
    assert report["runtime_seconds"]["compactness"] >= 0
    assert (
        report["memory_bytes"]["lp_numeric_arrays"]
        >= report["memory_bytes"]["lp_constraint_matrix"]
    )
    assert report["compactness"]["timings_seconds"]["milp_model_build"] >= 0
    assert "milp_solver_seconds" in report["compactness"]
    assert report["compactness"]["exact_solve_skipped"] is False
    assert not any("compactness" in w.lower() for w in report["warnings"])
    patches = report["allocation"]["patches"]["by_intervention"]["restore"]
    assert patches["n_patches"] == 1
    assert patches["boundary_km"] == pytest.approx(8)


def test_optimize_allocation_warns_when_exact_compactness_is_skipped(tmp_path):
    pytest.importorskip("osgeo")
    arr = np.full((4, 4), 3, dtype=np.int16)
    report, path = optimize_allocation(
        arr,
        np.ones(arr.shape),
        [_intervention()],
        [_goal(amount=4)],
        geotransform=(0, 1, 0, 0, 0, -1),
        projection="",
        output_path=str(tmp_path / "allocation.tif"),
        settings={"compactness_max_candidates": 0},
    )
    assert path is not None
    assert report["compactness"]["exact_solve_skipped"] is True
    assert "exceeds the compactness candidate limit" in report["compactness"]["reason"]
    skipped = [w for w in report["warnings"] if "compactness solve skipped" in w]
    assert len(skipped) == 1
    assert "(4 > 0)" in skipped[0]


def test_optimize_allocation_applies_per_intervention_cost_rasters(tmp_path):
    pytest.importorskip("osgeo")
    arr = np.full((4, 4), 3, dtype=np.int16)
    costs = np.full(arr.shape, 3.0)
    costs[:, :2] = 1.0
    common = {
        "geotransform": (0, 1, 0, 0, 0, -1),
        "projection": "",
        "output_path": str(tmp_path / "allocation.tif"),
        "settings": {"planning_unit_target_cells": 4},
    }
    report, path = optimize_allocation(
        arr,
        np.ones(arr.shape),
        [{**_intervention(), "relative_cost_per_km2": 2.0, "cost_classes": 2}],
        [_goal(amount=8)],
        intervention_costs={"restore": costs},
        **common,
    )
    assert path is not None
    assert report["cost_lp"] == pytest.approx(8 * 2.0 * 1.0)
    with pytest.raises(ValueError, match="unknown interventions"):
        optimize_allocation(
            arr,
            np.ones(arr.shape),
            [_intervention()],
            [_goal(amount=8)],
            intervention_costs={"missing": costs},
            **common,
        )


def test_optimizer_enforces_strata_limit_before_solving(tmp_path):
    arr = np.full((4, 4), 3, dtype=np.int16)
    output = tmp_path / "allocation.tif"
    with pytest.raises(
        ValueError, match=r"16 planning strata, exceeding the maximum of 15"
    ):
        optimize_allocation(
            arr,
            np.ones(arr.shape),
            [_intervention()],
            [_goal(amount=4), _maximize()],
            geotransform=(0, 1, 0, 0, 0, -1),
            projection="",
            output_path=str(output),
            value_layers={"soc": np.arange(16).reshape(arr.shape)},
            settings={"max_strata": 15},
        )
    assert not output.exists()


def test_writer_carries_sub_pixel_remainders_within_a_group():
    # Two units in one group with fractional demands 2.5 + 1.5 must still write 4 km².
    arr = np.full((2, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    units = build_planning_units(arr, areas, target_cells=2)
    model = build_model(units.strata, [_intervention()], [_goal(amount=4)])
    result = solve_model(model)
    _, _, _, summary = build_allocation_arrays(
        arr,
        np.ones(arr.shape, dtype=np.int32),
        areas,
        units,
        model,
        result,
        [_intervention()],
        stratum_demands={(0, "restore"): 2.5, (1, "restore"): 1.5},
        compact_fill="same_intervention",
    )
    assert summary["goals"][0]["achieved"] == pytest.approx(4)
    assert summary["whole_pixel_feasible"]


@pytest.mark.parametrize(
    ("cap", "expected_pixels", "feasible"), [(None, 3, True), (2.6, 2, False)]
)
def test_writer_rounds_up_goal_unless_at_most_goal_blocks(
    cap, expected_pixels, feasible
):
    # A 2.5 km² goal on 1 km² pixels needs a third pixel unless a cap forbids it.
    arr = np.full((1, 6), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    units = build_planning_units(arr, areas, target_cells=10**9)
    goals = [_goal(amount=2.5)]
    if cap is not None:
        goals.append(_goal(amount=cap, id="cap", direction="at_most"))
    model = build_model(units.strata, [_intervention()], goals)
    result = solve_model(model)
    _, intervention_ids, _, summary = build_allocation_arrays(
        arr,
        np.ones(arr.shape, dtype=np.int32),
        areas,
        units,
        model,
        result,
        [_intervention()],
    )
    assert np.count_nonzero(intervention_ids == 1) == expected_pixels
    assert summary["whole_pixel_feasible"] is feasible
    assert summary["actual_cost"] == pytest.approx(expected_pixels)


@pytest.mark.parametrize(("capped", "expected_pixels"), [(False, 3), (True, 2)])
def test_writer_noise_round_up_never_exceeds_at_most_goal(capped, expected_pixels):
    # A demand within 0.1% of a third pixel is solver noise and rounds up,
    # but not when an at-most goal would then be exceeded.
    demand = 2.9995
    arr = np.full((1, 6), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    units = build_planning_units(arr, areas, target_cells=10**9)
    goals = [_goal(amount=demand, id="cap", direction="at_most")] if capped else []
    model = build_model(units.strata, [_intervention()], goals or [_goal(amount=1)])
    _, intervention_ids, _, summary = build_allocation_arrays(
        arr,
        np.ones(arr.shape, dtype=np.int32),
        areas,
        units,
        model,
        solve_model(model),
        [_intervention()],
        stratum_demands={(0, "restore"): demand},
    )
    assert np.count_nonzero(intervention_ids == 1) == expected_pixels
    if capped:
        assert summary["goals"][0]["satisfied"]


@pytest.mark.parametrize(
    ("max_run_seconds", "cap", "expected_limit"),
    [(600, 180, 180), (100, 180, 90), (600, None, 180)],
)
def test_compactness_time_limit_leaves_time_for_writing(
    tmp_path, max_run_seconds, cap, expected_limit
):
    # The MILP gets min(cap, run limit - write reserve - time used so far).
    pytest.importorskip("osgeo")
    arr = np.full((4, 4), 3, dtype=np.int16)
    report, _ = optimize_allocation(
        arr,
        np.ones(arr.shape),
        [_intervention()],
        [_goal(amount=4)],
        geotransform=(0, 1, 0, 0, 0, -1),
        projection="",
        output_path=str(tmp_path / "allocation.tif"),
        settings={
            "planning_unit_target_cells": 10**9,
            "max_run_seconds": max_run_seconds,
            "compactness_time_limit_seconds": cap,
        },
    )
    assert report["compactness"]["time_limit_seconds"] == pytest.approx(
        expected_limit, abs=5
    )
    assert report["compactness"]["time_limit_seconds"] <= expected_limit


def _forest_soc_case(seed=11, shape=(20, 20)):
    rng = np.random.default_rng(seed)
    arr = np.full(shape, 3, dtype=np.int16)
    land_cover = np.where(rng.random(shape) < 0.5, 1, 2)
    soc = rng.gamma(2.0, 40.0, size=shape)
    intervention = {**_intervention(), "land_cover_classes": [1]}
    goals = [
        {
            **_goal(amount=30, unit="percent_eligible", direction="at_most"),
            "land_cover_classes": [1],
        },
        {**_maximize(), "land_cover_classes": [1]},
    ]
    return arr, land_cover, soc, intervention, goals


def test_most_soc_on_30_percent_of_forest_matches_brute_force(tmp_path):
    arr, land_cover, soc, intervention, goals = _forest_soc_case()
    report, path = optimize_allocation(
        arr,
        np.ones(arr.shape),
        [intervention],
        goals,
        geotransform=(0, 1, 0, 0, 0, -1),
        projection="",
        output_path=str(tmp_path / "allocation.tif"),
        land_cover_scope=land_cover,
        value_layers={"soc": soc, "unused": np.full(arr.shape, np.nan)},
        value_layer_bins={"soc": 48, "unused": 2},
        settings={
            "planning_unit_target_cells": 10**9,
            "objective": "max_benefit",
            "compactness": False,
        },
    )
    assert path is not None
    from osgeo import gdal

    ds = gdal.Open(path)
    treated = ds.GetRasterBand(2).ReadAsArray() == 1
    ds = None
    forest = land_cover == 1
    budget_pixels = int(np.floor(0.3 * forest.sum()))
    assert not np.any(treated & ~forest)
    assert treated.sum() == budget_pixels
    best = np.sort(soc[forest])[::-1][:budget_pixels].sum() * 100.0
    captured = report["allocation"]["objectives"][0]["value"]
    assert captured == pytest.approx(soc[treated].sum() * 100.0)
    assert captured >= 0.99 * best
    # The unused layer is not referenced by a goal, so its nodata masks nothing.
    assert report["planning_units"]["value_nodata_area_km2"] == 0
    assert report["planning_units"]["value_bins"] == {"soc": 48}
    assert report["settings"]["value_layer_bins"] == {"soc": 48}
    assert report["settings"]["max_strata"] == 2_000_000
    assert [stage["kind"] for stage in report["stages"]] == ["benefit", "cost"]


def test_value_nodata_and_exclusions_make_pixels_ineligible(tmp_path):
    arr, land_cover, soc, intervention, goals = _forest_soc_case()
    soc[:, :5] = np.nan
    excluded = np.zeros(arr.shape, dtype=bool)
    excluded[:5, :] = True
    report, path = optimize_allocation(
        arr,
        np.ones(arr.shape),
        [intervention],
        goals,
        geotransform=(0, 1, 0, 0, 0, -1),
        projection="",
        output_path=str(tmp_path / "allocation.tif"),
        land_cover_scope=land_cover,
        value_layers={"soc": soc},
        exclusion_mask=excluded,
        settings={
            "planning_unit_target_cells": 10**9,
            "objective": "max_benefit",
            "compactness": False,
        },
    )
    from osgeo import gdal

    ds = gdal.Open(path)
    treated = ds.GetRasterBand(2).ReadAsArray() == 1
    ds = None
    assert not np.any(treated[:, :5]) and not np.any(treated[:5, :])
    assert report["planning_units"]["excluded_area_km2"] == pytest.approx(100)
    assert report["planning_units"]["value_nodata_area_km2"] == pytest.approx(75)
    with pytest.raises(ValueError, match="No intervention is eligible"):
        optimize_allocation(
            arr,
            np.ones(arr.shape),
            [intervention],
            goals,
            geotransform=(0, 1, 0, 0, 0, -1),
            projection="",
            output_path=str(tmp_path / "empty.tif"),
            land_cover_scope=land_cover,
            value_layers={"soc": np.full(arr.shape, np.nan)},
            settings={"objective": "max_benefit", "compactness": False},
        )
    with pytest.raises(ValueError, match="not supplied"):
        optimize_allocation(
            arr,
            np.ones(arr.shape),
            [intervention],
            goals,
            geotransform=(0, 1, 0, 0, 0, -1),
            projection="",
            output_path=str(tmp_path / "missing.tif"),
            land_cover_scope=land_cover,
            settings={"objective": "max_benefit", "compactness": False},
        )


def test_budget_report_shows_unspent_budget(tmp_path):
    arr = np.full((2, 2), 3, dtype=np.int16)
    report, _ = optimize_allocation(
        arr,
        np.ones(arr.shape),
        [_intervention()],
        [_goal(amount=2), _maximize()],
        geotransform=(0, 1, 0, 0, 0, -1),
        projection="",
        output_path=str(tmp_path / "allocation.tif"),
        value_layers={"soc": np.array([[1.0, 2.0], [3.0, 4.0]])},
        settings={
            "objective": "best_progress",
            "budget": 10,
            "compactness": False,
        },
    )
    # Every pixel adds SOC, so the plan treats all 4 km² and leaves 6 unspent.
    assert report["allocation"]["actual_cost"] == pytest.approx(4)
    assert report["allocation"]["unspent_budget"] == pytest.approx(6)
    assert report["settings"]["budget"] == 10
