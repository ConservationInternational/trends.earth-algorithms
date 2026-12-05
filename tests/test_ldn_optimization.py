import numpy as np
import pytest

from te_algorithms.gdal.land_deg.ldn_optimization import (
    allocation_patch_metrics,
    build_allocation_arrays,
    build_model,
    build_planning_units,
    compile_scope_masks,
    compute_stratum_adjacency,
    improve_compactness,
    solve_model,
)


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


def test_priority_prefers_high_band_without_increasing_minimum_cost():
    strata = [
        {
            "stratum_id": 0,
            "unit_id": 0,
            "arr_class": 3,
            "land_type": 1,
            "priority_band": 1,
            "area_km2": 10,
            "region_ids": ("national",),
        },
        {
            "stratum_id": 1,
            "unit_id": 1,
            "arr_class": 3,
            "land_type": 1,
            "priority_band": 3,
            "area_km2": 10,
            "region_ids": ("national",),
        },
    ]
    model = build_model(strata, [_intervention()], [_goal()])
    result = solve_model(model)
    assert result.status == "optimal"
    assert result.objective_cost == pytest.approx(5)
    assert result.preference_score == pytest.approx(15)
    assert result.variable_values[1] == pytest.approx(5)
    assert result.variable_values[0] == pytest.approx(0)
    assert result.goals[0]["achieved_km2"] == pytest.approx(5)


def test_highspy_backend_matches_scipy_when_installed():
    pytest.importorskip("highspy")
    strata = [
        {
            "stratum_id": 0,
            "unit_id": 0,
            "arr_class": 3,
            "land_type": 1,
            "priority_band": 1,
            "area_km2": 10,
            "region_ids": ("national",),
        },
        {
            "stratum_id": 1,
            "unit_id": 1,
            "arr_class": 3,
            "land_type": 1,
            "priority_band": 3,
            "area_km2": 10,
            "region_ids": ("national",),
        },
    ]
    model = build_model(strata, [_intervention()], [_goal()])
    scipy_result = solve_model(model)
    highspy_result = solve_model(model, backend="highspy", threads=1)
    assert highspy_result.status == "optimal"
    assert highspy_result.objective_cost == pytest.approx(scipy_result.objective_cost)
    assert highspy_result.preference_score == pytest.approx(
        scipy_result.preference_score
    )


def test_budget_objective_preserves_best_shortfall_before_cost_and_priority():
    strata = [
        {
            "stratum_id": 0,
            "unit_id": 0,
            "arr_class": 3,
            "land_type": 1,
            "priority_band": 1,
            "area_km2": 10,
            "region_ids": ("national",),
        },
        {
            "stratum_id": 1,
            "unit_id": 1,
            "arr_class": 3,
            "land_type": 1,
            "priority_band": 3,
            "area_km2": 10,
            "region_ids": ("national",),
        },
    ]
    model = build_model(
        strata,
        [_intervention()],
        [_goal(amount=5)],
        objective="best_progress",
        budget=3,
    )
    result = solve_model(model)
    assert result.status == "optimal"
    assert result.objective_cost == pytest.approx(3)
    assert result.weighted_shortfall == pytest.approx(0.4)
    assert result.variable_values[1] == pytest.approx(3)
    assert result.goals[0]["shortfall_km2"] == pytest.approx(2)


def test_planning_units_split_region_signatures_and_conserve_area():
    arr = np.full((2, 4), 3, dtype=np.int16)
    areas = np.ones(arr.shape, dtype=np.float64)
    region_masks = {"west": np.tile([True, True, False, False], (2, 1))}
    scores = np.stack(
        (
            np.zeros(arr.shape),
            np.zeros(arr.shape),
            np.arange(arr.size, dtype=np.float64).reshape(arr.shape),
        )
    )
    coverage = np.ones((3, *arr.shape), dtype=np.uint8)
    coverage[2, 0, 0] = 2
    result = build_planning_units(
        arr,
        areas,
        priority_scores=scores,
        priority_coverage=coverage,
        region_masks=region_masks,
        target_cells=1,
    )
    assert result.cell_width_pixels == 3
    assert sum(row["area_km2"] for row in result.strata) == pytest.approx(7)
    assert result.priority_available
    assert not result.eligible_mask[0, 0]
    assert {row["region_ids"] for row in result.strata} == {(), ("west",)}
    assert (
        len({row["unit_id"] for row in result.strata if "west" in row["region_ids"]})
        == 1
    )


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
        f"region-{index}": np.array([[index == 0, index == 1]])
        for index in range(63)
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
    assert model.group_records[model.variable_records[0]["group_index"]]["area_km2"] == 1


def test_model_rejects_net_goals_without_bounded_risk():
    strata = [
        {
            "stratum_id": 0,
            "unit_id": 0,
            "arr_class": 1,
            "land_type": 1,
            "priority_band": 0,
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


def test_whole_pixel_writer_reports_realized_goal_attainment():
    arr = np.full((1, 4), 3, dtype=np.int16)
    land = np.ones(arr.shape, dtype=np.int32)
    areas = np.ones(arr.shape, dtype=np.float64)
    scores = np.stack(
        (np.zeros(arr.shape), np.zeros(arr.shape), np.array([[1.0, 2.0, 3.0, 4.0]]))
    )
    units = build_planning_units(
        arr,
        areas,
        land_types=land,
        priority_scores=scores,
        target_cells=1,
    )
    model = build_model(units.strata, [_intervention()], [_goal(amount=2)])
    result = solve_model(model)
    classes, intervention_ids, treated_share, summary = build_allocation_arrays(
        arr,
        land,
        areas,
        units,
        model,
        result,
        [_intervention()],
        priority_scores=scores,
    )
    assert np.count_nonzero(intervention_ids == 1) == 2
    assert np.all(classes[intervention_ids == 1] == 3)
    assert summary["whole_pixel_feasible"]
    assert summary["goals"][0]["achieved_km2"] == pytest.approx(2)
    assert np.all(treated_share[intervention_ids == 1] == 100)


def _solved(arr, goals, interventions=None, scores=None, **unit_kwargs):
    interventions = interventions or [_intervention()]
    areas = np.ones(arr.shape, dtype=np.float64)
    units = build_planning_units(
        arr, areas, priority_scores=scores, target_cells=10**9, **unit_kwargs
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


def test_standard_compactness_prefers_block_at_equal_cost():
    arr = np.full((4, 4), 3, dtype=np.int16)
    units, areas, model, result, interventions = _solved(arr, [_goal(amount=4)])
    compact = improve_compactness(units, areas, model, result, interventions)
    boundaries = compact.report["model_boundary_km"]
    # Tie-rule placement is a row-major 1x4 strip; the compact choice is a 2x2 block.
    assert boundaries["tie_rule"] == pytest.approx(10)
    assert boundaries["selected"] == pytest.approx(8)
    assert compact.report["milp_status"] == "optimal"
    assert compact.report["cost"] == pytest.approx(result.objective_cost)
    _, intervention_ids, _, summary = build_allocation_arrays(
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
    assert summary["goals"][0]["achieved_km2"] == pytest.approx(4)
    patches = summary["patches"]["by_intervention"]["restore"]
    assert patches["n_patches"] == 1
    assert patches["boundary_km"] == pytest.approx(8)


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


def test_strong_compactness_trades_priority_but_never_cost():
    arr = np.full((4, 4), 3, dtype=np.int16)
    checker = (np.indices(arr.shape).sum(axis=0) % 2).astype(np.float64)
    scores = np.stack((np.zeros(arr.shape), np.zeros(arr.shape), checker))
    units, areas, model, result, interventions = _solved(
        arr, [_goal(amount=4)], scores=scores
    )
    standard = improve_compactness(units, areas, model, result, interventions)
    strong = improve_compactness(
        units, areas, model, result, interventions, mode="strong", weight=10
    )
    # Standard mode locks priority to the LP value within its 1e-6 relative tolerance.
    assert standard.report["preference_score"] >= result.preference_score * (1 - 1e-6)
    assert standard.report["model_boundary_km"]["selected"] == pytest.approx(16)
    assert strong.report["model_boundary_km"]["selected"] == pytest.approx(8)
    assert strong.report["preference_score"] < result.preference_score
    assert strong.report["cost"] <= result.objective_cost + 1e-6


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
    assert runs[0].report["method"] == "greedy"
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
    from te_algorithms.gdal.land_deg.ldn_optimization import optimize_allocation

    arr = np.full((4, 4), 3, dtype=np.int16)
    report, path = optimize_allocation(
        arr,
        np.ones(arr.shape),
        [_intervention()],
        [_goal(amount=4)],
        geotransform=(0, 1, 0, 0, 0, -1),
        projection="",
        output_path=str(tmp_path / "allocation.tif"),
        settings={"planning_unit_target_cells": 10**9},
    )
    assert path is not None
    assert report["compactness"]["mode"] == "standard"
    assert report["settings"]["planning_unit_target_cells"] == 10**9
    assert report["settings"]["compactness_max_candidates"] == 500_000
    patches = report["allocation"]["patches"]["by_intervention"]["restore"]
    assert patches["n_patches"] == 1
    assert patches["boundary_km"] == pytest.approx(8)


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
    assert summary["goals"][0]["achieved_km2"] == pytest.approx(4)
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


@pytest.mark.parametrize(
    ("max_run_seconds", "cap", "expected_limit"),
    [(600, 180, 180), (100, 180, 90), (600, None, 540)],
)
def test_compactness_time_limit_leaves_time_for_writing(
    tmp_path, max_run_seconds, cap, expected_limit
):
    # The MILP gets min(cap, run limit - write reserve - time used so far).
    pytest.importorskip("osgeo")
    from te_algorithms.gdal.land_deg.ldn_optimization import optimize_allocation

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
