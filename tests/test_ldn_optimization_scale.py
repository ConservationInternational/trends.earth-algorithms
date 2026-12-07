"""Colombia-scale synthetic scenario for the LDN optimizer.

The full-size run is opt-in because it needs several GB of memory and minutes of
run time::

    TE_LDN_SCALE_TEST=1 pytest tests/test_ldn_optimization_scale.py -s

``TE_LDN_SCALE`` (default 1.0) shrinks the country extent while keeping 250 m
pixels; ``TE_LDN_SCALE_REPORT`` writes the stage diagnostics as JSON. Running
this module directly prints the diagnostics::

    python tests/test_ldn_optimization_scale.py [scale] [report.json]

The script also reads ``TE_LDN_MODES``, ``TE_LDN_BACKEND``,
``TE_LDN_MAX_CANDIDATES``, ``TE_LDN_COMPACTNESS_SECONDS`` and ``TE_LDN_MIP_GAP``.
"""

import json
import os
import resource
import sys
import threading
import time

import numpy as np
import pytest

from te_algorithms.gdal.land_deg.ldn_optimization import (
    DEFAULT_COMPACTNESS_MIP_GAP,
    DEFAULT_COMPACTNESS_TIME_LIMIT,
    _write_reserve_seconds,
    build_allocation_arrays,
    build_model,
    build_planning_units,
    compute_stratum_adjacency,
    improve_compactness,
    solve_model,
)

# Colombia: 1,141,748 km² inside a ~1,850 x 1,340 km box; 250 m pixels.
PIXEL_KM2 = 0.0625
FULL_SHAPE = (7400, 5360)
COUNTRY_KM2 = 1_141_748
N_DEPARTMENTS = 33
LAND_TYPES = {
    1: "forest",
    2: "dry forest",
    3: "pasture",
    4: "cropland",
    5: "shrubland",
    6: "wetland",
    7: "other",
}


class _PeakMemory:
    """Sample resident memory so each stage reports its own peak."""

    def __init__(self, interval=0.05):
        self.interval = interval
        self.page = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
        self.peak = 0
        self._stop = threading.Event()
        self._thread = None

    def _rss(self):
        try:
            with open("/proc/self/statm") as handle:
                return int(handle.read().split()[1]) * self.page
        except OSError:
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, self._rss())
            time.sleep(self.interval)

    def __enter__(self):
        self.start = self._rss()
        self.peak = self.start
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, self._rss())


def _smooth_noise(rng, shape, coarse, order=1):
    from scipy import ndimage

    small = (max(2, shape[0] // coarse), max(2, shape[1] // coarse))
    field = ndimage.gaussian_filter(rng.standard_normal(small), 1.5)
    zoomed = ndimage.zoom(
        field, (shape[0] / small[0], shape[1] / small[1]), order=order
    )
    out = np.zeros(shape, dtype=np.float32)
    rows, cols = min(shape[0], zoomed.shape[0]), min(shape[1], zoomed.shape[1])
    out[:rows, :cols] = zoomed[:rows, :cols]
    return (out - out.mean()) / (out.std() + 1e-12)


def _quantile_classes(field, mask, shares):
    """Classes 1..n from a field so that each takes ``shares`` of ``mask``."""
    edges = np.quantile(field[mask], np.cumsum(shares)[:-1])
    return (np.searchsorted(edges, field) + 1).astype(np.int16)


def build_colombia_scenario(scale=1.0, seed=20301):
    """Synthetic rasters, regions, interventions and goals shaped like Colombia.

    The country is an irregular blob (about 46% of its bounding box), divided
    into 33 Voronoi "departments". ARR classes, land types and a soil organic
    carbon value layer (t/ha) are spatially autocorrelated. Goals follow the
    Colombian targets C1-C7 in ILUP_Optimization_Plan.md Section 11, scaled by
    the country area, plus a goal that maximizes SOC on the C7 restoration.
    """
    from scipy import ndimage

    rng = np.random.default_rng(seed)
    shape = tuple(max(40, int(round(n * scale))) for n in FULL_SHAPE)
    rows, cols = shape
    yy = (np.arange(rows, dtype=np.float32)[:, None] / rows) * 2 - 1
    xx = (np.arange(cols, dtype=np.float32)[None, :] / cols) * 2 - 1
    blob = (yy / 0.95) ** 2 + (xx / 0.9) ** 2 + 0.35 * _smooth_noise(rng, shape, 64)
    country = blob < np.quantile(
        blob, COUNTRY_KM2 / (FULL_SHAPE[0] * FULL_SHAPE[1] * PIXEL_KM2)
    )
    del blob

    seeds = np.column_stack(np.nonzero(country))[
        rng.choice(int(country.sum()), N_DEPARTMENTS, replace=False)
    ]
    seeds = seeds[np.lexsort((seeds[:, 1], seeds[:, 0]))]  # north to south
    seed_raster = np.zeros(shape, dtype=np.int32)
    seed_raster[seeds[:, 0], seeds[:, 1]] = np.arange(1, N_DEPARTMENTS + 1)
    _, (near_r, near_c) = ndimage.distance_transform_edt(
        seed_raster == 0, return_indices=True
    )
    departments = seed_raster[near_r, near_c]
    del seed_raster, near_r, near_c
    departments[~country] = 0

    # Land types: dry forest in the north, forest in the south-east, pastures and
    # crops in between, with patchy shrub, wetland and other land.
    north = np.clip(-yy, 0, 1)
    southeast = np.clip((yy + xx) / 2, 0, 1)
    land = np.full(shape, 7, dtype=np.int16)
    tex = _smooth_noise(rng, shape, 24)
    tex2 = _smooth_noise(rng, shape, 12)
    scores = {
        1: 2.5 * southeast + 0.6 * tex,
        2: 2.2 * north - 0.8 * southeast + 0.6 * tex2,
        3: 0.9 - 0.4 * np.abs(tex) + 0.3 * tex2,
        4: 0.6 - 0.6 * southeast + 0.5 * tex,
        5: 0.3 + 0.4 * north + 0.5 * tex2 - 0.3,
        6: -0.2 + 0.9 * _smooth_noise(rng, shape, 8),
        7: np.zeros(shape, dtype=np.float32) + 0.1,
    }
    best = np.full(shape, -np.inf, dtype=np.float32)
    for code, score in scores.items():
        better = score > best
        land[better] = code
        best[better] = score[better]
    del scores, best, tex, tex2, north, southeast
    land[~country] = -1

    # ARR: 1 avoid (~70%), 2 reduce (~15%), 3 reverse (~15%); degradation is
    # concentrated where pressure is high.
    pressure = _smooth_noise(rng, shape, 16) + 0.5 * _smooth_noise(rng, shape, 4)
    arr = np.full(shape, -32768, dtype=np.int16)
    arr[country] = _quantile_classes(pressure, country, [0.70, 0.15, 0.15])[country]
    del pressure

    soc = (
        60.0 + 20.0 * _smooth_noise(rng, shape, 10) + 6.0 * _smooth_noise(rng, shape, 3)
    ).clip(1.0)
    soc[~country] = np.nan

    pixel_areas = np.full(shape, PIXEL_KM2, dtype=np.float64)
    caribe_ids = range(1, 8)
    region_masks = {
        f"department_{d}": departments == d for d in range(1, N_DEPARTMENTS + 1)
    }
    region_masks["caribe"] = np.isin(departments, list(caribe_ids))
    region_masks["la_guajira"] = departments == 1
    region_masks["sucre_santander_boyaca"] = np.isin(departments, [5, 12, 14])

    area_scale = float(country.sum()) * PIXEL_KM2 / COUNTRY_KM2
    reverse = [3]
    interventions = [
        dict(
            id="pasture_forest",
            name="Pasture to forest",
            arr_classes=reverse,
            land_types=[3],
            relative_cost_per_km2=3.0,
        ),
        dict(
            id="silvopastoral",
            name="Silvopastoral systems",
            arr_classes=[2, 3],
            land_types=[3],
            relative_cost_per_km2=1.5,
        ),
        dict(
            id="agroforestry",
            name="Agroforestry",
            arr_classes=[2, 3],
            land_types=[3, 4],
            relative_cost_per_km2=1.2,
        ),
        dict(
            id="conserve",
            name="Conserve dry forest",
            arr_classes=[1],
            land_types=[2],
            relative_cost_per_km2=0.3,
        ),
        dict(
            id="planting",
            name="Forest-species planting",
            arr_classes=reverse,
            relative_cost_per_km2=2.0,
        ),
        dict(
            id="dry_restoration",
            name="Dry-forest restoration",
            arr_classes=reverse,
            land_types=[2],
            relative_cost_per_km2=4.0,
        ),
        dict(
            id="restoration",
            name="Restoration (other)",
            arr_classes=reverse,
            relative_cost_per_km2=2.5,
        ),
    ]

    def goal(gid, ids, ha, region=None, land_types=None, **extra):
        return dict(
            id=gid,
            name=gid,
            intervention_ids=ids,
            amount=ha * area_scale,
            unit="ha",
            region_id=region,
            land_types=land_types,
            **extra,
        )

    goals = [
        goal("C1", ["pasture_forest"], 9_000, "caribe", [3]),
        goal("C2", ["silvopastoral"], 9_000, land_types=[3]),
        goal("C3", ["agroforestry"], 2_000, "sucre_santander_boyaca", [3, 4]),
        goal("C4", ["conserve"], 22_000, land_types=[2]),
        dict(
            id="C5",
            name="C5",
            intervention_ids=["planting"],
            amount=580,
            unit="custom",
            hectares_per_unit=2.0 * area_scale,
            region_id="la_guajira",
        ),
        goal("C6", ["dry_restoration"], 3_200, "la_guajira", [2]),
        goal(
            "C7",
            ["pasture_forest", "planting", "dry_restoration", "restoration"],
            100_000,
        ),
        dict(
            id="C8",
            name="Most SOC under restoration",
            intervention_ids=[
                "pasture_forest",
                "planting",
                "dry_restoration",
                "restoration",
            ],
            direction="maximize",
            unit="value",
            value_layer_id="soc",
        ),
    ]
    goal_regions = [
        {"region_id": "caribe", "target_km2": 90 * area_scale},
        {"region_id": "sucre_santander_boyaca", "target_km2": 20 * area_scale},
        {"region_id": "la_guajira", "target_km2": 11.6 * area_scale},
    ]
    return dict(
        arr=arr,
        land_types=land,
        pixel_areas=pixel_areas,
        value_layers={"soc": soc},
        region_masks=region_masks,
        goal_regions=goal_regions,
        interventions=interventions,
        goals=goals,
        country_km2=float(country.sum()) * PIXEL_KM2,
    )


def run_colombia_diagnostics(
    scale=1.0,
    time_limit=600.0,
    max_candidates=500_000,
    target_cells=500_000,
    backend="scipy",
    modes=("standard",),
    compactness_time_limit=DEFAULT_COMPACTNESS_TIME_LIMIT,
    mip_gap=DEFAULT_COMPACTNESS_MIP_GAP,
):
    """Run every optimizer stage separately and return per-stage diagnostics.

    Deadlines follow ``optimize_allocation``: ``time_limit`` runs from the start of
    planning-unit construction, less the write reserve, and the compactness MILP
    gets at most ``compactness_time_limit`` of it.
    """
    stages = {}

    def stage(name, func):
        started = time.monotonic()
        with _PeakMemory() as memory:
            value = func()
        stages[name] = {
            "seconds": round(time.monotonic() - started, 2),
            "peak_rss_gb": round(memory.peak / 1e9, 2),
            "rss_increase_gb": round((memory.peak - memory.start) / 1e9, 2),
        }
        return value

    run_started = time.monotonic()
    data = stage("scenario", lambda: build_colombia_scenario(scale))
    optimizer_started = time.monotonic()
    solve_deadline = optimizer_started + time_limit - _write_reserve_seconds(time_limit)
    units = stage(
        "planning_units",
        lambda: build_planning_units(
            data["arr"],
            data["pixel_areas"],
            land_types=data["land_types"],
            value_layers=data["value_layers"],
            region_masks=data["region_masks"],
            goal_regions=data["goal_regions"],
            target_cells=target_cells,
            land_type_nodata=-1,
        ),
    )
    region_areas = {"national": data["country_km2"]}
    region_areas.update(
        {k: float(m.sum()) * PIXEL_KM2 for k, m in data["region_masks"].items()}
    )
    model = stage(
        "build_model",
        lambda: build_model(
            units.strata,
            data["interventions"],
            data["goals"],
            region_areas_km2=region_areas,
        ),
    )
    result = stage(
        "lp",
        lambda: solve_model(
            model,
            backend=backend,
            time_limit=max(1.0, solve_deadline - time.monotonic()),
        ),
    )
    adjacency = stage(
        "adjacency",
        lambda: compute_stratum_adjacency(units.stratum_ids, data["pixel_areas"]),
    )
    unit_count = int(units.unit_ids.max()) + 1
    diagnostics = {
        "scale": scale,
        "raster_shape": list(data["arr"].shape),
        "country_km2": round(data["country_km2"]),
        "valid_pixels": int(np.count_nonzero(units.unit_ids >= 0)),
        "eligible_pixels": int(np.count_nonzero(units.eligible_mask)),
        "cell_width_pixels": units.cell_width_pixels,
        "planning_units": unit_count,
        "strata": len(units.strata),
        "groups": len(model.group_records),
        "lp_variables": int(model.matrix.shape[1]),
        "lp_rows": int(model.matrix.shape[0]),
        "lp_nonzeros": int(model.matrix.nnz),
        "lp_status": result.status,
        "lp_cost": result.objective_cost,
        "adjacent_stratum_pairs": int(adjacency.pair_a.size),
        "goals_lp": result.goals,
        "stages": stages,
        "runs": {},
    }
    if result.status != "optimal":
        return diagnostics
    support = np.flatnonzero(
        result.variable_values[: len(model.variable_records)] > 1e-9
    )
    diagnostics["lp_support_variables"] = int(support.size)
    diagnostics["lp_support_strata"] = int(
        sum(
            len(
                model.group_records[model.variable_records[v]["group_index"]][
                    "source_stratum_ids"
                ]
            )
            for v in support
        )
    )

    def write(name, demands, fill):
        return stage(
            name,
            lambda: build_allocation_arrays(
                data["arr"],
                data["land_types"],
                data["pixel_areas"],
                units,
                model,
                result,
                data["interventions"],
                value_layers=data["value_layers"],
                stratum_demands=demands,
                compact_fill=fill,
            )[3],
        )

    def summarise(summary):
        patches = summary["patches"]["all_interventions"]
        return {
            "whole_pixel_feasible": summary["whole_pixel_feasible"],
            "actual_cost": summary["actual_cost"],
            "max_goal_shortfall": max(g["shortfall"] for g in summary["goals"]),
            "objectives": summary["objectives"],
            "treated_km2": summary["allocation_area_km2"],
            "patches": patches,
            "by_intervention": {
                key: {
                    k: row[k]
                    for k in (
                        "area_km2",
                        "n_patches",
                        "largest_patch_km2",
                        "share_in_large_patches",
                        "boundary_km",
                    )
                }
                for key, row in summary["patches"]["by_intervention"].items()
            },
        }

    diagnostics["runs"]["off"] = summarise(write("write_off", None, None))
    for mode in modes:
        remaining = max(
            0.0, min(compactness_time_limit, solve_deadline - time.monotonic())
        )
        compact = stage(
            f"compactness_{mode}",
            lambda mode=mode, remaining=remaining: improve_compactness(
                units,
                data["pixel_areas"],
                model,
                result,
                data["interventions"],
                mode=mode,
                max_candidates=max_candidates,
                backend=backend,
                time_limit=remaining,
                mip_rel_gap=mip_gap,
                adjacency=adjacency,
            ),
        )
        run = summarise(
            write(f"write_{mode}", compact.stratum_demands, "same_intervention")
        )
        run["compactness"] = {
            k: compact.report.get(k)
            for k in (
                "method",
                "reason",
                "candidate_set",
                "candidates",
                "milp_status",
                "milp_gap",
                "mip_rel_gap_target",
                "time_limit_seconds",
                "milp_seconds",
                "milp_columns",
                "milp_rows",
                "model_boundary_km",
                "cost",
                "stage_values",
                "elapsed_seconds",
            )
        }
        diagnostics["runs"][mode] = run
    diagnostics["total_seconds"] = round(time.monotonic() - run_started, 1)
    # Excludes the synthetic inputs and the extra compactness-Off write.
    diagnostics["optimizer_seconds"] = round(
        time.monotonic() - optimizer_started - stages["write_off"]["seconds"], 1
    )
    diagnostics["peak_rss_gb"] = max(s["peak_rss_gb"] for s in stages.values())
    return diagnostics


def _check(diagnostics):
    assert diagnostics["lp_status"] == "optimal"
    off = diagnostics["runs"]["off"]
    for mode, run in diagnostics["runs"].items():
        assert run["whole_pixel_feasible"], mode
        assert run["actual_cost"] <= off["actual_cost"] * (1 + 1e-6) + 1e-6, mode
        if mode == "off":
            continue
        boundary = run["compactness"]["model_boundary_km"]
        assert boundary["selected"] <= boundary["tie_rule"] + 1e-6
        assert run["patches"]["boundary_km"] <= off["patches"]["boundary_km"]
        assert run["patches"]["n_patches"] <= off["patches"]["n_patches"]


def test_colombia_like_scenario_smoke():
    diagnostics = run_colombia_diagnostics(
        scale=0.04, time_limit=15, target_cells=500_000 * 0.04**2
    )
    assert diagnostics["planning_units"] > 500
    _check(diagnostics)


@pytest.mark.skipif(
    not os.environ.get("TE_LDN_SCALE_TEST"),
    reason="Colombia-scale run is opt-in: set TE_LDN_SCALE_TEST=1.",
)
def test_colombia_scale():
    scale = float(os.environ.get("TE_LDN_SCALE", "1.0"))
    diagnostics = run_colombia_diagnostics(
        scale=scale, target_cells=max(1, int(500_000 * scale**2))
    )
    report = os.environ.get("TE_LDN_SCALE_REPORT")
    if report:
        with open(report, "w") as handle:
            json.dump(diagnostics, handle, indent=2, default=str)
    print(json.dumps(diagnostics, indent=2, default=str))
    _check(diagnostics)
    assert diagnostics["optimizer_seconds"] <= 600


if __name__ == "__main__":
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    result = run_colombia_diagnostics(
        scale=scale,
        target_cells=max(1, int(500_000 * scale**2)),
        modes=tuple(os.environ.get("TE_LDN_MODES", "standard").split(",")),
        backend=os.environ.get("TE_LDN_BACKEND", "scipy"),
        max_candidates=int(os.environ.get("TE_LDN_MAX_CANDIDATES", "500000")),
        compactness_time_limit=float(
            os.environ.get("TE_LDN_COMPACTNESS_SECONDS", DEFAULT_COMPACTNESS_TIME_LIMIT)
        ),
        mip_gap=float(os.environ.get("TE_LDN_MIP_GAP", DEFAULT_COMPACTNESS_MIP_GAP)),
    )
    text = json.dumps(result, indent=2, default=str)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as handle:
            handle.write(text)
    print(text)
