"""Planning-unit construction and open-source LDN allocation optimization."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import time
from collections import defaultdict
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

ARR_CLASSES = (1, 2, 3)
ARR_NAMES = {1: "avoid", 2: "reduce", 3: "reverse"}


@dataclasses.dataclass
class PlanningUnits:
    """Raster-derived unit identifiers and their eligible stratum summaries."""

    unit_ids: np.ndarray
    strata: list[dict[str, Any]]
    priority_bands: np.ndarray
    eligible_mask: np.ndarray
    cell_width_pixels: int
    priority_available: bool
    # Pixel-level stratum IDs (-1 outside strata), used for adjacency and placement.
    stratum_ids: Optional[np.ndarray] = None


@dataclasses.dataclass
class OptimizationModel:
    """Sparse LP and mappings needed to expand its solution to planning units."""

    matrix: Any
    rhs: np.ndarray
    bounds: list[Tuple[float, Optional[float]]]
    cost: np.ndarray
    preference: np.ndarray
    variable_records: list[dict[str, Any]]
    group_records: list[dict[str, Any]]
    goal_records: list[dict[str, Any]]
    goal_rows: dict[str, dict[str, Any]]
    shortfall_indices: dict[str, int]
    budget: Optional[float]
    objective: str
    priority_available: bool


@dataclasses.dataclass
class OptimizationResult:
    """Solver output and user-facing optimization diagnostics."""

    status: str
    message: str
    objective_cost: Optional[float]
    weighted_shortfall: Optional[float]
    preference_score: Optional[float]
    variable_values: np.ndarray
    goals: list[dict[str, Any]]
    capacities: list[dict[str, Any]]
    elapsed_seconds: float
    solver: str = "scipy.optimize.linprog(method='highs')"


def _as_mapping(value: Any) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "dump"):
        return value.dump()
    raise TypeError("Interventions and goals must be mappings or schema objects.")


def compile_scope_masks(
    interventions: Sequence[Any],
    goals: Sequence[Any],
    region_masks: Optional[Mapping[str, np.ndarray]] = None,
    land_cover: Optional[np.ndarray] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    """Compile each row's area and land-cover filters into a stable mask.

    Multiple region IDs are unioned, then intersected with selected land-cover
    classes. Rows with the same scope share one mask.
    """
    available_regions = region_masks or {}
    rows = []
    for row in interventions:
        rows.append(("intervention", _as_mapping(row)))
    for row in goals:
        rows.append(("goal", _as_mapping(row)))
    if not available_regions and land_cover is None:
        shape = None
    elif available_regions:
        shape = next(iter(available_regions.values())).shape
    else:
        shape = land_cover.shape
    if shape is not None and land_cover is not None and land_cover.shape != shape:
        raise ValueError("Land-cover scope raster must match the planning grid.")

    masks: dict[str, np.ndarray] = {}
    for _kind, row in rows:
        region_ids = sorted(set(map(str, row.get("region_ids") or ())))
        classes = sorted(set(map(int, row.get("land_cover_classes") or ())))
        if not region_ids and not classes:
            row["_scope_id"] = None
            continue
        if shape is None:
            raise ValueError("Scoped rows require an aligned planning raster.")
        unknown = set(region_ids) - set(available_regions)
        if unknown:
            raise ValueError(
                f"Unknown scope region IDs: {', '.join(sorted(unknown))}."
            )
        key_data = json.dumps(
            {"regions": region_ids, "land_cover_classes": classes},
            separators=(",", ":"),
            sort_keys=True,
        )
        scope_id = "scope-" + hashlib.sha256(key_data.encode("utf-8")).hexdigest()[:16]
        row["_scope_id"] = scope_id
        if scope_id in masks:
            continue
        mask = np.ones(shape, dtype=bool)
        if region_ids:
            area_mask = np.zeros(shape, dtype=bool)
            for region_id in region_ids:
                region_mask = available_regions[region_id]
                if region_mask.shape != shape:
                    raise ValueError(
                        f"Scope region {region_id!r} does not match the planning grid."
                    )
                area_mask |= region_mask
            mask &= area_mask
        if classes:
            if land_cover is None:
                raise ValueError(
                    "Land-cover classes are selected but no land-cover layer is available."
                )
            mask &= np.isin(land_cover, classes)
        masks[scope_id] = mask
    intervention_rows = [row for kind, row in rows if kind == "intervention"]
    goal_rows = [row for kind, row in rows if kind == "goal"]
    return intervention_rows, goal_rows, masks


def _validate_raster_shapes(*arrays: Optional[np.ndarray]) -> Tuple[int, int]:
    shapes = [array.shape for array in arrays if array is not None]
    if not shapes:
        raise ValueError("At least one planning raster is required.")
    if any(len(shape) != 2 for shape in shapes) or len(set(shapes)) != 1:
        raise ValueError(
            "All planning arrays must have the same two-dimensional shape."
        )
    return shapes[0]


def _priority_bands(
    arr: np.ndarray,
    valid: np.ndarray,
    scores: Optional[np.ndarray],
    coverage: Optional[np.ndarray],
    score_nodata: Optional[float],
) -> Tuple[np.ndarray, np.ndarray, bool]:
    bands = np.zeros(arr.shape, dtype=np.uint8)
    eligible = valid.copy()
    if scores is None:
        if coverage is not None:
            raise ValueError("A coverage raster requires priority scores.")
        return bands, eligible, False

    if scores.shape != (3, *arr.shape):
        raise ValueError("Priority scores must have shape (3, rows, columns).")
    if coverage is not None and coverage.shape != scores.shape:
        raise ValueError("Priority coverage must match the three score bands.")

    for arr_class in ARR_CLASSES:
        class_mask = valid & (arr == arr_class)
        class_scores = scores[arr_class - 1]
        class_eligible = class_mask & np.isfinite(class_scores)
        if score_nodata is not None:
            class_eligible &= class_scores != score_nodata
        if coverage is not None:
            class_eligible &= coverage[arr_class - 1] != 2
        eligible[class_mask] = class_eligible[class_mask]
        values = class_scores[class_eligible]
        if values.size == 0:
            continue
        quantiles = np.quantile(values, (1 / 3, 2 / 3))
        bands[class_eligible] = (
            np.searchsorted(quantiles, values, side="left") + 1
        ).astype(np.uint8)
    return bands, eligible, True


def build_planning_units(
    arr: np.ndarray,
    pixel_areas_km2: np.ndarray,
    land_types: Optional[np.ndarray] = None,
    priority_scores: Optional[np.ndarray] = None,
    priority_coverage: Optional[np.ndarray] = None,
    region_masks: Optional[Mapping[str, np.ndarray]] = None,
    goal_regions: Optional[Sequence[Mapping[str, Any]]] = None,
    risk_values: Optional[np.ndarray] = None,
    cost_multipliers: Optional[np.ndarray] = None,
    target_cells: int = 500_000,
    cell_size_km: Optional[float] = None,
    arr_nodata: int = -32768,
    land_type_nodata: Optional[int] = None,
    score_nodata: Optional[float] = None,
) -> PlanningUnits:
    """Derive aligned grid units and class/land-type/priority strata.

    The array API keeps raster I/O and AOI transformation in the calling layer.
    ``region_masks`` maps stable region IDs to ARR-grid boolean masks. A unit is
    split by the complete membership signature, so no unit crosses a goal or
    jurisdiction region boundary. Small goal regions can request finer grid
    cells by supplying ``{"region_id": ..., "target_km2": ...}`` entries.
    """
    shape = _validate_raster_shapes(
        arr,
        pixel_areas_km2,
        land_types,
        risk_values,
        cost_multipliers,
        priority_coverage[0] if priority_coverage is not None else None,
        *(priority_scores if priority_scores is not None else ()),
    )
    if arr.shape != shape or pixel_areas_km2.shape != shape:
        raise ValueError("ARR values and pixel areas must be two-dimensional.")
    if risk_values is not None and np.any(
        np.isfinite(risk_values) & ((risk_values < 0) | (risk_values > 1))
    ):
        raise ValueError("Risk values must be between zero and one.")
    if cost_multipliers is not None and np.any(
        np.isfinite(cost_multipliers) & (cost_multipliers < 0)
    ):
        raise ValueError("Cost raster values must be non-negative.")
    if target_cells < 1:
        raise ValueError("target_cells must be at least one.")
    if np.any(~np.isfinite(pixel_areas_km2)) or np.any(pixel_areas_km2 < 0):
        raise ValueError("Pixel areas must be finite and non-negative.")
    rows, cols = shape
    land = np.ones(shape, dtype=np.int32) if land_types is None else land_types
    valid = (arr != arr_nodata) & np.isin(arr, ARR_CLASSES)
    if land_type_nodata is not None:
        valid &= land != land_type_nodata

    bands, eligible, priority_available = _priority_bands(
        arr,
        valid,
        priority_scores,
        priority_coverage,
        score_nodata,
    )
    if region_masks is None:
        region_masks = {}
    if len(region_masks) > 62:
        raise ValueError(
            "At most 62 distinct row scopes can be represented in a unit signature."
        )
    for region_id, mask in region_masks.items():
        if mask.shape != shape:
            raise ValueError(
                f"Region mask {region_id!r} does not match ARR dimensions."
            )

    valid_area = float(np.sum(pixel_areas_km2[valid]))
    mean_pixel_area = (
        float(np.mean(pixel_areas_km2[valid & (pixel_areas_km2 > 0)]))
        if np.any(valid & (pixel_areas_km2 > 0))
        else 0.0
    )
    if cell_size_km is not None:
        if cell_size_km <= 0 or mean_pixel_area <= 0:
            raise ValueError("cell_size_km and valid pixel area must be positive.")
        cell_width = max(1, int(round(cell_size_km / math.sqrt(mean_pixel_area))))
    else:
        cell_width = max(
            1, int(math.ceil(math.sqrt(np.count_nonzero(valid) / target_cells)))
        )

    widths = np.full(shape, cell_width, dtype=np.int32)
    region_names = list(region_masks)
    for request in goal_regions or ():
        region_id = request.get("region_id")
        target_area = float(request.get("target_km2", 0))
        if region_id not in region_masks or target_area <= 0 or mean_pixel_area <= 0:
            continue
        refined = max(
            1,
            int(math.floor(math.sqrt(target_area / (10.0 * mean_pixel_area)))),
        )
        widths[region_masks[region_id]] = np.minimum(
            widths[region_masks[region_id]], refined
        )

    region_signature = np.zeros(shape, dtype=np.uint64)
    for index, region_id in enumerate(region_names):
        region_signature[region_masks[region_id]] |= np.uint64(1) << np.uint64(index)

    row_index, col_index = np.indices(shape, dtype=np.int64)
    cell_row = row_index // widths
    cell_col = col_index // widths
    # Width/refinement is part of the key, preventing fine cells from colliding
    # with coarse cells that happen to share the same row/column index.
    unique_unit_keys = np.stack(
        (widths[valid], cell_row[valid], cell_col[valid], region_signature[valid]),
        axis=1,
    )
    unit_keys, inverse = np.unique(unique_unit_keys, axis=0, return_inverse=True)
    unit_ids = np.full(shape, -1, dtype=np.int32)
    unit_ids[valid] = inverse.astype(np.int32)

    eligible &= pixel_areas_km2 > 0
    strata_pixels = eligible
    if not np.any(strata_pixels):
        return PlanningUnits(
            unit_ids=unit_ids,
            strata=[],
            priority_bands=bands,
            eligible_mask=eligible,
            cell_width_pixels=cell_width,
            priority_available=priority_available,
            stratum_ids=np.full(shape, -1, dtype=np.int32),
        )

    # Integer region signatures are compact and decoded only for observed
    # strata; region membership itself was rasterized once by the caller.
    if risk_values is None:
        risk_codes = np.zeros(shape, dtype=np.int64)
        unique_risks = np.array([], dtype=np.float64)
    else:
        risk_valid = np.isfinite(risk_values)
        unique_risks, risk_codes = np.unique(
            risk_values[risk_valid], return_inverse=True
        )
        risk_code_raster = np.full(shape, -1, dtype=np.int64)
        risk_code_raster[risk_valid] = risk_codes
        risk_codes = risk_code_raster
    if cost_multipliers is None:
        cost_codes = np.zeros(shape, dtype=np.int64)
        unique_costs = np.array([1.0], dtype=np.float64)
    else:
        cost_valid = np.isfinite(cost_multipliers)
        if np.any(eligible & ~cost_valid):
            eligible &= cost_valid
            strata_pixels = eligible
        unique_costs, cost_codes_flat = np.unique(
            cost_multipliers[cost_valid], return_inverse=True
        )
        cost_code_raster = np.full(shape, -1, dtype=np.int64)
        cost_code_raster[cost_valid] = cost_codes_flat
        cost_codes = cost_code_raster
    group_keys = np.stack(
        (
            unit_ids[strata_pixels],
            arr[strata_pixels].astype(np.int64),
            land[strata_pixels].astype(np.int64),
            bands[strata_pixels].astype(np.int64),
            region_signature[strata_pixels].astype(np.int64),
            risk_codes[strata_pixels],
            cost_codes[strata_pixels],
        ),
        axis=1,
    )
    keys, group_index = np.unique(group_keys, axis=0, return_inverse=True)
    areas = np.bincount(
        group_index, weights=pixel_areas_km2[strata_pixels], minlength=len(keys)
    )
    stratum_ids = np.full(shape, -1, dtype=np.int32)
    stratum_ids[strata_pixels] = np.asarray(group_index).ravel().astype(np.int32)
    signature_to_regions = {
        int(signature): tuple(
            region_id
            for index, region_id in enumerate(region_names)
            if int(signature) & (1 << index)
        )
        for signature in np.unique(keys[:, 4])
    }
    strata = []
    for idx, key in enumerate(keys):
        (
            unit_id,
            arr_class,
            land_type,
            band,
            signature,
            risk_code,
            cost_code,
        ) = map(int, key)
        strata.append(
            {
                "stratum_id": idx,
                "unit_id": unit_id,
                "arr_class": arr_class,
                "land_type": land_type,
                "priority_band": band,
                "area_km2": float(areas[idx]),
                "region_ids": signature_to_regions[signature],
                "risk": (
                    float(unique_risks[risk_code])
                    if risk_values is not None and risk_code >= 0
                    else None
                ),
                "cost_multiplier": (
                    float(unique_costs[cost_code])
                    if cost_multipliers is not None and cost_code >= 0
                    else 1.0
                ),
            }
        )
    if not math.isclose(
        sum(stratum["area_km2"] for stratum in strata),
        float(np.sum(pixel_areas_km2[strata_pixels])),
        rel_tol=1e-10,
        abs_tol=1e-10,
    ):
        raise RuntimeError("Planning-unit strata do not conserve eligible area.")
    logger.info(
        "Built %d grid/signature units and %d strata from %.3f km²",
        len(unit_keys),
        len(strata),
        valid_area,
    )
    return PlanningUnits(
        unit_ids=unit_ids,
        strata=strata,
        priority_bands=bands,
        eligible_mask=eligible,
        cell_width_pixels=cell_width,
        priority_available=priority_available,
        stratum_ids=stratum_ids,
    )


def _eligible_for_goal(group: Mapping[str, Any], goal: Mapping[str, Any]) -> bool:
    scope_id = goal.get("_scope_id")
    if scope_id is not None and scope_id not in group["region_ids"]:
        return False
    land_types = goal.get("land_types")
    return not land_types or int(group["land_type"]) in set(map(int, land_types))


def _eligible_for_intervention_group(
    group: Mapping[str, Any], intervention: Mapping[str, Any]
) -> bool:
    scope_id = intervention.get("_scope_id")
    if scope_id is not None and scope_id not in group["region_ids"]:
        return False
    land_types = intervention.get("land_types")
    return not land_types or int(group["land_type"]) in set(map(int, land_types))


def _goal_coefficient(
    group: Mapping[str, Any],
    intervention: Mapping[str, Any],
    goal: Mapping[str, Any],
) -> float:
    counting = goal.get("counting", "treated_area")
    if counting == "treated_area":
        return 1.0
    effectiveness = float(intervention.get("effectiveness", 1.0))
    if counting == "effective_area":
        return effectiveness
    if counting == "net_bau":
        if int(group["arr_class"]) == 3:
            return effectiveness
        risk = group.get("risk")
        if risk is None:
            raise ValueError(
                f"Net-vs-BAU goal {goal['id']!r} requires bounded risk data."
            )
        if not 0 <= float(risk) <= 1:
            raise ValueError("Loss-risk assumptions must be between zero and one.")
        return effectiveness * float(risk)
    raise ValueError(f"Unsupported goal counting mode: {counting!r}.")


def build_model(
    strata: Sequence[Mapping[str, Any]],
    interventions: Sequence[Any],
    goals: Sequence[Any],
    objective: str = "min_cost",
    budget: Optional[float] = None,
    region_areas_km2: Optional[Mapping[str, float]] = None,
    cost_multipliers: Optional[Mapping[int, float]] = None,
) -> OptimizationModel:
    """Build an exactly aggregated sparse LP from planning-unit strata."""
    from scipy.sparse import coo_matrix

    if objective not in ("min_cost", "best_progress"):
        raise ValueError("objective must be 'min_cost' or 'best_progress'.")
    if objective == "best_progress" and (budget is None or budget < 0):
        raise ValueError("best_progress requires a non-negative budget.")
    intervention_rows = [_as_mapping(row) for row in interventions]
    goal_rows = [_as_mapping(row) for row in goals]
    intervention_by_id = {row["id"]: row for row in intervention_rows}
    if len(intervention_by_id) != len(intervention_rows):
        raise ValueError("Intervention IDs must be unique.")
    goal_ids = [row["id"] for row in goal_rows]
    if len(set(goal_ids)) != len(goal_ids):
        raise ValueError("Goal IDs must be unique.")

    # Merge only strata with identical goal membership, class, land type, priority
    # band, risk, and cost multiplier. This is exact for all constraints below.
    grouped: dict[tuple, dict[str, Any]] = {}
    for source_index, raw in enumerate(strata):
        group = dict(raw)
        if group.get("area_km2", 0) <= 0:
            continue
        key = (
            tuple(group.get("region_ids", ())),
            int(group["arr_class"]),
            int(group["land_type"]),
            int(group.get("priority_band", 0)),
            (None if group.get("risk") is None else float(group["risk"])),
            float(
                (cost_multipliers or {}).get(
                    source_index, group.get("cost_multiplier", 1.0)
                )
            ),
        )
        if key not in grouped:
            grouped[key] = {
                **group,
                "area_km2": 0.0,
                "source_stratum_ids": [],
                "cost_multiplier": key[-1],
            }
        grouped[key]["area_km2"] += float(group["area_km2"])
        grouped[key]["source_stratum_ids"].append(group.get("stratum_id", source_index))
    group_records = list(grouped.values())

    variables: list[dict[str, Any]] = []
    for group_index, group in enumerate(group_records):
        for intervention in intervention_rows:
            eligible_classes = set(map(int, intervention.get("arr_classes", ())))
            if int(group["arr_class"]) not in eligible_classes:
                continue
            if not _eligible_for_intervention_group(group, intervention):
                continue
            variables.append(
                {
                    "group_index": group_index,
                    "intervention_id": intervention["id"],
                    "cost": float(intervention.get("relative_cost_per_km2", 1.0))
                    * group["cost_multiplier"],
                    "preference": float(group.get("priority_band", 0)),
                }
            )
    if not variables:
        raise ValueError("No intervention is eligible for any planning-unit stratum.")
    intervention_by_id = {row["id"]: row for row in intervention_rows}

    capacities = []
    goal_definitions = []
    for goal in goal_rows:
        ids = set(goal.get("intervention_ids", ()))
        unknown = ids - set(intervention_by_id)
        if unknown:
            raise ValueError(
                f"Goal {goal['id']!r} references unknown interventions: {unknown}"
            )
        matched_groups = [
            group
            for group in group_records
            if _eligible_for_goal(group, goal)
            and any(
                intervention_id in ids
                and int(group["arr_class"])
                in set(
                    map(int, intervention_by_id[intervention_id].get("arr_classes", ()))
                )
                and _eligible_for_intervention_group(
                    group, intervention_by_id[intervention_id]
                )
                for intervention_id in ids
            )
        ]
        reference_area = sum(group["area_km2"] for group in matched_groups)
        direction = goal.get("direction", "at_least")
        amount = float(goal.get("amount", 0))
        unit = goal.get("unit", "km2")
        if unit == "ha":
            target = amount / 100.0
        elif unit == "km2":
            target = amount
        elif unit == "percent_eligible":
            target = amount / 100.0 * reference_area
        elif unit == "percent_region":
            scope_id = goal.get("_scope_id")
            region_area = (
                (region_areas_km2 or {}).get(scope_id, reference_area)
                if scope_id is not None
                else reference_area
            )
            target = amount / 100.0 * float(region_area)
        elif unit == "custom":
            ha_per_unit = goal.get("hectares_per_unit")
            if ha_per_unit is None or ha_per_unit < 0:
                raise ValueError(f"Custom goal {goal['id']!r} needs hectares_per_unit.")
            target = amount * float(ha_per_unit) / 100.0
        else:
            raise ValueError(f"Unsupported goal unit: {unit!r}.")
        if direction not in ("at_least", "at_most"):
            raise ValueError(f"Unsupported goal direction: {direction!r}.")
        if goal.get("note_only"):
            continue
        capacity = 0.0
        for group in matched_groups:
            best = 0.0
            for intervention_id in ids:
                intervention = intervention_by_id[intervention_id]
                if int(group["arr_class"]) not in set(
                    map(int, intervention.get("arr_classes", ()))
                ):
                    continue
                if not _eligible_for_intervention_group(group, intervention):
                    continue
                best = max(best, _goal_coefficient(group, intervention, goal))
            capacity += group["area_km2"] * best
        capacities.append(
            {
                "goal_id": goal["id"],
                "target_km2": target,
                "capacity_km2": capacity,
                "gap_km2": max(0.0, target - capacity)
                if direction == "at_least"
                else 0.0,
                "feasible_by_capacity": direction != "at_least"
                or target <= capacity + 1e-9,
            }
        )
        matched_group_ids = {
            idx
            for idx, group in enumerate(group_records)
            if _eligible_for_goal(group, goal)
            and any(
                intervention_id in ids
                and int(group["arr_class"])
                in set(
                    map(
                        int,
                        intervention_by_id[intervention_id].get("arr_classes", ()),
                    )
                )
                and _eligible_for_intervention_group(
                    group, intervention_by_id[intervention_id]
                )
                for intervention_id in ids
            )
        }
        goal_definitions.append(
            {
                **goal,
                "_target_km2": target,
                "_matched_group_indices": matched_group_ids,
            }
        )

    n_x = len(variables)
    shortfall_indices = {}
    if objective == "best_progress":
        for goal in goal_definitions:
            if goal.get("direction", "at_least") == "at_least":
                shortfall_indices[goal["id"]] = n_x
                n_x += 1

    row_indices: list[int] = []
    col_indices: list[int] = []
    values: list[float] = []
    rhs_values: list[float] = []
    row = 0
    variables_by_group: dict[int, list[int]] = defaultdict(list)
    for variable_index, variable in enumerate(variables):
        variables_by_group[variable["group_index"]].append(variable_index)
    for group_index, group in enumerate(group_records):
        for variable_index in variables_by_group[group_index]:
            row_indices.append(row)
            col_indices.append(variable_index)
            values.append(1.0)
        rhs_values.append(float(group["area_km2"]))
        row += 1

    goal_constraint_rows = {}
    for goal in goal_definitions:
        goal_id = goal["id"]
        row_start = row
        ids = set(goal.get("intervention_ids", ()))
        goal_coefficients = {}
        for variable_index, variable in enumerate(variables):
            if variable["intervention_id"] not in ids:
                continue
            group_index = variable["group_index"]
            if group_index not in goal["_matched_group_indices"]:
                continue
            group = group_records[group_index]
            coef = _goal_coefficient(
                group, intervention_by_id[variable["intervention_id"]], goal
            )
            goal_coefficients[variable_index] = coef
            sign = 1.0 if goal.get("direction", "at_least") == "at_most" else -1.0
            if coef:
                row_indices.append(row)
                col_indices.append(variable_index)
                values.append(sign * coef)
        if goal.get("direction", "at_least") == "at_least":
            slack_idx = shortfall_indices.get(goal_id)
            if slack_idx is not None:
                row_indices.append(row)
                col_indices.append(slack_idx)
                values.append(-1.0)
            rhs_values.append(-float(goal["_target_km2"]))
        else:
            rhs_values.append(float(goal["_target_km2"]))
        goal_constraint_rows[goal_id] = {
            "row": row_start,
            "coefficients": goal_coefficients,
            **goal,
        }
        row += 1

    if objective == "best_progress":
        row_indices.extend([row] * n_x)
        col_indices.extend(range(n_x))
        values.extend(
            [float(variable["cost"]) for variable in variables]
            + [0.0] * (n_x - len(variables))
        )
        rhs_values.append(float(budget))
        row += 1

    matrix = coo_matrix(
        (values, (row_indices, col_indices)), shape=(row, n_x), dtype=np.float64
    ).tocsr()
    rhs = np.asarray(rhs_values, dtype=np.float64)
    if matrix.shape[0] != len(rhs):
        raise RuntimeError("LP constraint matrix and right-hand side are inconsistent.")
    costs = np.zeros(n_x, dtype=np.float64)
    preference = np.zeros(n_x, dtype=np.float64)
    for idx, variable in enumerate(variables):
        costs[idx] = variable["cost"]
        preference[idx] = variable["preference"]
    for goal_id, idx in shortfall_indices.items():
        costs[idx] = 0.0
        preference[idx] = 0.0
    bounds = [(0.0, group_records[v["group_index"]]["area_km2"]) for v in variables]
    bounds.extend((0.0, None) for _ in shortfall_indices)
    goal_constraint_rows["_capacities"] = capacities
    return OptimizationModel(
        matrix=matrix,
        rhs=rhs,
        bounds=bounds,
        cost=costs,
        preference=preference,
        variable_records=variables,
        group_records=group_records,
        goal_records=goal_definitions,
        goal_rows=goal_constraint_rows,
        shortfall_indices=shortfall_indices,
        budget=budget,
        objective=objective,
        priority_available=any(
            int(group.get("priority_band", 0)) > 0 for group in group_records
        ),
    )


def _shortfall_weights(model: OptimizationModel) -> np.ndarray:
    """Objective-B stage-1 weights: 1/T_g on each goal's shortfall variable."""
    weights = np.zeros_like(model.cost)
    if model.objective == "best_progress":
        for goal in model.goal_records:
            slack_index = model.shortfall_indices.get(goal["id"])
            if slack_index is not None:
                weights[slack_index] = 1.0 / max(float(goal["_target_km2"]), 1e-12)
    return weights


def solve_model(
    model: OptimizationModel,
    backend: str = "scipy",
    time_limit: Optional[float] = 600,
    threads: int = 0,
    killed_callback=None,
    progress_callback=None,
) -> OptimizationResult:
    """Solve the LP lexicographically: goals/cost first, priority only at equal cost."""
    from scipy.sparse import vstack

    if backend not in ("scipy", "highspy"):
        raise ValueError(f"Unknown optimization backend: {backend!r}.")
    if threads < 0:
        raise ValueError("threads must be zero (automatic) or a positive integer.")
    start = time.monotonic()
    deadline = start + time_limit if time_limit is not None else None
    if not model.priority_available:
        # The final preference stage would be constant without priority data.
        do_priority = False
    else:
        do_priority = True

    slack_objective = _shortfall_weights(model)
    objectives = []
    if model.objective == "best_progress":
        objectives.append(slack_objective)
    objectives.append(model.cost)
    if do_priority:
        objectives.append(-model.preference)

    matrix = model.matrix
    rhs = model.rhs
    solution = None
    status = "optimal"
    message = "Optimal solution found."
    for stage_index, objective in enumerate(objectives):
        if killed_callback and killed_callback():
            return OptimizationResult(
                "cancelled",
                "Optimization cancelled between solver stages.",
                None,
                None,
                None,
                np.zeros_like(model.cost),
                [],
                [],
                time.monotonic() - start,
            )
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            return OptimizationResult(
                "time_limit",
                "The shared optimization deadline expired.",
                None,
                None,
                None,
                np.zeros_like(model.cost),
                [],
                [],
                time.monotonic() - start,
            )
        if backend == "scipy":
            from scipy.optimize import linprog

            result = linprog(
                objective,
                A_ub=matrix,
                b_ub=rhs,
                bounds=model.bounds,
                method="highs",
                options={"time_limit": remaining} if remaining is not None else None,
            )
            stage_success = bool(result.success)
            stage_message = str(result.message)
            stage_status = {
                1: "time_limit",
                2: "infeasible",
                3: "unbounded",
                4: "solver_error",
            }.get(int(result.status), "solver_error")
            stage_solution = (
                np.asarray(result.x, dtype=np.float64) if result.x is not None else None
            )
        else:
            import highspy
            from scipy.sparse import csr_matrix

            highs = highspy.Highs()
            highs.setOptionValue("output_flag", False)
            highs.setOptionValue("parallel", "on")
            highs.setOptionValue("threads", int(threads))
            if remaining is not None:
                highs.setOptionValue("time_limit", float(remaining))
            lp = highspy.HighsLp()
            lp.num_col_ = len(objective)
            lp.num_row_ = matrix.shape[0]
            lp.col_cost_ = np.asarray(objective, dtype=np.float64)
            lp.col_lower_ = np.asarray(
                [bound[0] for bound in model.bounds], dtype=np.float64
            )
            lp.col_upper_ = np.asarray(
                [
                    highspy.kHighsInf if bound[1] is None else bound[1]
                    for bound in model.bounds
                ],
                dtype=np.float64,
            )
            lp.row_lower_ = np.full(matrix.shape[0], -highspy.kHighsInf)
            lp.row_upper_ = np.asarray(rhs, dtype=np.float64)
            row_matrix = csr_matrix(matrix, dtype=np.float64)
            lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
            lp.a_matrix_.start_ = row_matrix.indptr.astype(np.int32)
            lp.a_matrix_.index_ = row_matrix.indices.astype(np.int32)
            lp.a_matrix_.value_ = row_matrix.data.astype(np.float64)
            pass_status = highs.passModel(lp)
            if pass_status != highspy.HighsStatus.kOk:
                raise RuntimeError(f"HiGHS could not load the LP: {pass_status}.")

            def interrupt_on_cancel(
                event, callback_message, output, input_data, user_data
            ):
                if killed_callback and killed_callback():
                    user_data.cancelSolve()

            if killed_callback:
                highs.setCallback(interrupt_on_cancel, highs)
                highs.enableCallbacks()
            highs.run()
            model_status = highs.getModelStatus()
            solution_data = highs.getSolution()
            stage_solution = (
                np.asarray(solution_data.col_value, dtype=np.float64)
                if solution_data.value_valid
                else None
            )
            stage_success = model_status == highspy.HighsModelStatus.kOptimal
            stage_message = highs.modelStatusToString(model_status)
            if model_status == highspy.HighsModelStatus.kInfeasible:
                stage_status = "infeasible"
            elif model_status == highspy.HighsModelStatus.kUnbounded:
                stage_status = "unbounded"
            elif model_status in (
                highspy.HighsModelStatus.kTimeLimit,
                highspy.HighsModelStatus.kIterationLimit,
            ):
                stage_status = (
                    "feasible_limit" if stage_solution is not None else "time_limit"
                )
            elif model_status in (
                highspy.HighsModelStatus.kInterrupt,
                highspy.HighsModelStatus.kHighsInterrupt,
            ):
                stage_status = "cancelled"
            else:
                stage_status = "solver_error"

        if not stage_success:
            status = stage_status
            message = stage_message
            return OptimizationResult(
                status,
                message,
                None,
                None,
                None,
                np.zeros_like(model.cost),
                [],
                [],
                time.monotonic() - start,
                solver=backend,
            )
        if stage_solution is None:
            raise RuntimeError("The solver reported success without a solution.")
        solution = stage_solution
        optimum = float(np.dot(objective, solution))
        if stage_index == 0 and model.objective == "best_progress":
            # Preserve the best aggregate weighted shortfall while optimizing cost.
            row = np.zeros((1, len(model.cost)), dtype=np.float64)
            for idx, coefficient in enumerate(slack_objective):
                row[0, idx] = coefficient
            matrix = vstack((matrix, row), format="csr")
            rhs = np.append(rhs, optimum + 1e-9)
        elif (
            model.objective == "best_progress"
            and stage_index == 1
            or model.objective == "min_cost"
            and stage_index == 0
        ):
            # Fix the least-cost solution before priority is considered.
            row = np.zeros((1, len(model.cost)), dtype=np.float64)
            row[0, : len(model.variable_records)] = model.cost[
                : len(model.variable_records)
            ]
            matrix = vstack((matrix, row), format="csr")
            rhs = np.append(rhs, optimum + max(1e-9, abs(optimum) * 1e-9))
        if progress_callback:
            progress_callback(100.0 * (stage_index + 1) / len(objectives))

    if solution is None:
        raise RuntimeError("The optimizer did not execute a solver stage.")
    x_count = len(model.variable_records)
    cost = float(np.dot(model.cost[:x_count], solution[:x_count]))
    weighted_shortfall = (
        float(np.dot(slack_objective, solution))
        if model.objective == "best_progress"
        else 0.0
    )
    preference = float(np.dot(model.preference[:x_count], solution[:x_count]))
    goal_results = []
    for goal in model.goal_records:
        amount = 0.0
        for idx, variable in enumerate(model.variable_records):
            if (
                variable["intervention_id"] not in set(goal.get("intervention_ids", ()))
                or variable["group_index"] not in goal["_matched_group_indices"]
            ):
                continue
            amount += solution[idx] * model.goal_rows[goal["id"]]["coefficients"].get(
                idx, 0.0
            )
        target = float(goal["_target_km2"])
        slack = (
            float(solution[model.shortfall_indices[goal["id"]]])
            if goal["id"] in model.shortfall_indices
            else 0.0
        )
        achieved = amount
        goal_results.append(
            {
                "id": goal["id"],
                "name": goal.get("name", goal["id"]),
                "target_km2": target,
                "achieved_km2": achieved,
                "shortfall_km2": max(slack, max(0.0, target - achieved))
                if goal.get("direction", "at_least") == "at_least"
                else 0.0,
                "direction": goal.get("direction", "at_least"),
            }
        )
    capacities = model.goal_rows.get("_capacities", [])
    return OptimizationResult(
        status="optimal",
        message="Optimal solution found.",
        objective_cost=cost,
        weighted_shortfall=weighted_shortfall,
        preference_score=preference,
        variable_values=solution,
        goals=goal_results,
        capacities=capacities,
        elapsed_seconds=time.monotonic() - start,
        solver=backend,
    )


COMPACTNESS_MODES = ("off", "standard", "strong")
ADJACENCY_MODES = ("same_intervention", "any_intervention")
# The compactness MILP gains little after a few minutes at national scale (about 0.3%
# boundary from 120 s to 600 s for a Colombia-sized run), so it stops at whichever of
# these comes first.
DEFAULT_COMPACTNESS_TIME_LIMIT = 180
DEFAULT_COMPACTNESS_MIP_GAP = 0.02


def _write_reserve_seconds(time_limit: float) -> float:
    """Part of the run-time limit kept back for writing rasters after solving."""
    return min(60.0, 0.1 * float(time_limit))


_AREA_TOL = 1e-10


@dataclasses.dataclass
class StratumAdjacency:
    """Shared edge lengths between strata and their edges against non-strata."""

    n_strata: int
    pair_a: np.ndarray
    pair_b: np.ndarray
    shared_km: np.ndarray
    outer_km: np.ndarray

    def perimeter(self, outer_edge_factor: float = 1.0) -> np.ndarray:
        """Each stratum's boundary length, with outer edges scaled by the factor."""
        shared = np.bincount(
            self.pair_a, weights=self.shared_km, minlength=self.n_strata
        ) + np.bincount(self.pair_b, weights=self.shared_km, minlength=self.n_strata)
        return shared + float(outer_edge_factor) * self.outer_km


@dataclasses.dataclass
class CompactnessResult:
    """Stratum-level allocation chosen by the compactness stage."""

    stratum_demands: dict[tuple[int, str], float]
    report: dict[str, Any]


def _pixel_sides_km(pixel_areas_km2: np.ndarray) -> np.ndarray:
    safe = np.where(
        np.isfinite(pixel_areas_km2) & (pixel_areas_km2 > 0), pixel_areas_km2, 0.0
    )
    return np.sqrt(safe)


def compute_stratum_adjacency(
    stratum_ids: np.ndarray,
    pixel_areas_km2: np.ndarray,
    block_rows: int = 512,
) -> StratumAdjacency:
    """Accumulate stratum adjacency from 4-neighbour pixel edges, block by block.

    Each pixel is compared with its right and lower neighbours. Edge length is
    approximated as the square root of the pixel area (the mean of both sides for
    edges between strata). Edges against pixels outside any stratum (nodata,
    ineligible land) and against the raster border are reported as ``outer_km``.
    """
    _validate_raster_shapes(stratum_ids, pixel_areas_km2)
    if block_rows < 1:
        raise ValueError("block_rows must be at least one.")
    rows = stratum_ids.shape[0]
    n = int(stratum_ids.max()) + 1 if stratum_ids.size else 0
    empty = np.array([], dtype=np.int64)
    if n <= 0:
        return StratumAdjacency(0, empty, empty, np.array([]), np.array([]))
    outer = np.zeros(n, dtype=np.float64)
    reduced_keys: list[np.ndarray] = []
    reduced_lengths: list[np.ndarray] = []

    def add_edges(a, b, side_a, side_b, keys, lengths):
        different = a != b
        both = different & (a >= 0) & (b >= 0)
        if np.any(both):
            low = np.minimum(a[both], b[both]).astype(np.int64)
            high = np.maximum(a[both], b[both]).astype(np.int64)
            keys.append(low * n + high)
            lengths.append(0.5 * (side_a[both] + side_b[both]))
        for ids, other, side in ((a, b, side_a), (b, a, side_b)):
            only = different & (ids >= 0) & (other < 0)
            if np.any(only):
                np.add(
                    outer,
                    np.bincount(ids[only], weights=side[only], minlength=n),
                    out=outer,
                )

    def add_border(ids, side):
        inside = ids >= 0
        if np.any(inside):
            np.add(
                outer,
                np.bincount(ids[inside], weights=side[inside], minlength=n),
                out=outer,
            )

    for r0 in range(0, rows, block_rows):
        r1 = min(rows, r0 + block_rows)
        ids = stratum_ids[r0:r1]
        side = _pixel_sides_km(pixel_areas_km2[r0:r1])
        keys: list[np.ndarray] = []
        lengths: list[np.ndarray] = []
        add_edges(ids[:, :-1], ids[:, 1:], side[:, :-1], side[:, 1:], keys, lengths)
        # One overlapping row links this block to the next one.
        r_end = min(rows, r1 + 1)
        ext = stratum_ids[r0:r_end]
        ext_side = _pixel_sides_km(pixel_areas_km2[r0:r_end])
        add_edges(ext[:-1], ext[1:], ext_side[:-1], ext_side[1:], keys, lengths)
        add_border(ids[:, 0], side[:, 0])
        add_border(ids[:, -1], side[:, -1])
        if r0 == 0:
            add_border(ids[0], side[0])
        if r1 == rows:
            add_border(ids[-1], side[-1])
        if keys:
            block_keys, inverse = np.unique(np.concatenate(keys), return_inverse=True)
            reduced_keys.append(block_keys)
            reduced_lengths.append(
                np.bincount(inverse.ravel(), weights=np.concatenate(lengths))
            )
    if not reduced_keys:
        return StratumAdjacency(n, empty, empty, np.array([]), outer)
    all_keys, inverse = np.unique(np.concatenate(reduced_keys), return_inverse=True)
    shared = np.bincount(inverse.ravel(), weights=np.concatenate(reduced_lengths))
    return StratumAdjacency(n, all_keys // n, all_keys % n, shared, outer)


def _stratum_pixel_index(
    stratum_ids: np.ndarray, pixel_areas_km2: np.ndarray, n_strata: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pixel positions grouped by stratum, with each stratum's min/max pixel area."""
    flat = stratum_ids.ravel()
    positions = np.flatnonzero(flat >= 0)
    order = positions[np.argsort(flat[positions], kind="stable")]
    counts = np.bincount(flat[positions], minlength=n_strata)[:n_strata]
    starts = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    areas = pixel_areas_km2.ravel()[order]
    a_min = np.zeros(n_strata, dtype=np.float64)
    a_max = np.zeros(n_strata, dtype=np.float64)
    nonempty = counts > 0
    if np.any(nonempty):
        a_min[nonempty] = np.minimum.reduceat(areas, starts[:-1][nonempty])
        a_max[nonempty] = np.maximum.reduceat(areas, starts[:-1][nonempty])
    return order, starts, a_min, a_max


def _neighbour_lists(adjacency: StratumAdjacency):
    a = np.concatenate((adjacency.pair_a, adjacency.pair_b))
    b = np.concatenate((adjacency.pair_b, adjacency.pair_a))
    w = np.concatenate((adjacency.shared_km, adjacency.shared_km))
    order = np.argsort(a, kind="stable")
    indptr = np.concatenate(
        ([0], np.cumsum(np.bincount(a, minlength=adjacency.n_strata)))
    ).astype(np.int64)
    return indptr, b[order], w[order]


def _model_boundary(
    allocation: Mapping[tuple[int, int], float],
    variable_records: Sequence[Mapping[str, Any]],
    adjacency: StratumAdjacency,
    perimeter: np.ndarray,
    adjacency_mode: str,
) -> float:
    """Boundary length implied by a stratum allocation, as the MILP measures it."""
    selected: dict[str, set[int]] = defaultdict(set)
    for (stratum_id, variable_index), area in allocation.items():
        if area > _AREA_TOL:
            key = (
                variable_records[variable_index]["intervention_id"]
                if adjacency_mode == "same_intervention"
                else ""
            )
            selected[key].add(int(stratum_id))
    total = 0.0
    for strata in selected.values():
        mask = np.zeros(adjacency.n_strata, dtype=bool)
        mask[list(strata)] = True
        total += float(np.sum(perimeter[mask]))
        if adjacency.pair_a.size:
            both = mask[adjacency.pair_a] & mask[adjacency.pair_b]
            total -= 2.0 * float(np.sum(adjacency.shared_km[both]))
    return total


def _disaggregate_by_tie_rule(
    model: OptimizationModel,
    variable_values: np.ndarray,
    strata: Sequence[Mapping[str, Any]],
) -> dict[tuple[int, str], float]:
    """Split group totals to strata by priority band, then unit ID (no compactness)."""
    stratum_by_id = {int(row["stratum_id"]): row for row in strata}
    used: dict[int, float] = defaultdict(float)
    demands: dict[tuple[int, str], float] = defaultdict(float)
    for variable_index, variable in enumerate(model.variable_records):
        area = max(0.0, float(variable_values[variable_index]))
        if area <= 0:
            continue
        group = model.group_records[variable["group_index"]]
        source_strata = sorted(
            (
                stratum_by_id[int(stratum_id)]
                for stratum_id in group["source_stratum_ids"]
                if int(stratum_id) in stratum_by_id
            ),
            key=lambda row: (
                -int(row.get("priority_band", 0)),
                int(row.get("unit_id", 0)),
                int(row["stratum_id"]),
            ),
        )
        remaining = area
        for stratum in source_strata:
            stratum_id = int(stratum["stratum_id"])
            assigned = min(
                max(float(stratum["area_km2"]) - used[stratum_id], 0.0), remaining
            )
            if assigned:
                demands[(stratum_id, variable["intervention_id"])] += assigned
                used[stratum_id] += assigned
                remaining -= assigned
            if remaining <= _AREA_TOL:
                break
        if remaining > 1e-8:
            raise RuntimeError("Could not disaggregate an aggregated LP variable.")
    return dict(demands)


def _greedy_compact_allocation(
    support: Sequence[int],
    variable_values: np.ndarray,
    variable_records: Sequence[Mapping[str, Any]],
    group_strata: Mapping[int, Sequence[int]],
    stratum_areas: np.ndarray,
    adjacency: StratumAdjacency,
    intervention_order: Sequence[str],
) -> dict[tuple[int, int], float]:
    """Deterministic region growing that fills whole strata next to existing patches.

    Group totals from the LP are kept exactly. Each intervention first finishes any
    partly filled stratum left in its groups, so every group ends with at most one
    partly filled stratum. Ties fall back to the stratum ID (grid row-major order).
    """
    import heapq

    indptr, neighbours, weights = _neighbour_lists(adjacency)
    group_of: dict[int, int] = {}
    for group_index, strata_ids in group_strata.items():
        for stratum_id in strata_ids:
            group_of[int(stratum_id)] = int(group_index)
    capacity = stratum_areas.astype(np.float64).copy()
    partial_of_group: dict[int, int] = {}
    allocation: dict[tuple[int, int], float] = defaultdict(float)
    order = {iid: rank for rank, iid in enumerate(intervention_order)}
    by_intervention: dict[str, list[int]] = defaultdict(list)
    for variable_index in support:
        by_intervention[variable_records[variable_index]["intervention_id"]].append(
            variable_index
        )

    def grow(intervention_id: str) -> None:
        variable_of_group = {
            int(variable_records[v]["group_index"]): v
            for v in by_intervention[intervention_id]
        }
        demand = {
            group: float(variable_values[v]) for group, v in variable_of_group.items()
        }
        selected: set[int] = set()
        score: dict[int, float] = defaultdict(float)
        heap: list[tuple[float, int]] = []

        def is_candidate(stratum_id: int) -> bool:
            group = group_of.get(stratum_id)
            return (
                group in demand
                and demand[group] > _AREA_TOL
                and capacity[stratum_id] > _AREA_TOL
                and stratum_id not in selected
            )

        def take(stratum_id: int, amount: float) -> None:
            group = group_of[stratum_id]
            allocation[(stratum_id, variable_of_group[group])] += amount
            capacity[stratum_id] -= amount
            demand[group] -= amount
            if capacity[stratum_id] > _AREA_TOL:
                partial_of_group[group] = stratum_id
            elif partial_of_group.get(group) == stratum_id:
                del partial_of_group[group]
            selected.add(stratum_id)
            for k in range(indptr[stratum_id], indptr[stratum_id + 1]):
                neighbour = int(neighbours[k])
                if is_candidate(neighbour):
                    score[neighbour] += float(weights[k])
                    heapq.heappush(heap, (-score[neighbour], neighbour))

        for group in sorted(demand):
            leftover = partial_of_group.get(group)
            if leftover is not None and demand[group] > _AREA_TOL:
                take(leftover, min(capacity[leftover], demand[group]))

        candidates = [
            int(s)
            for group in sorted(demand)
            for s in group_strata.get(group, ())
            if is_candidate(int(s))
        ]
        candidate_set = set(candidates)
        interior = {
            s: sum(
                float(weights[k])
                for k in range(indptr[s], indptr[s + 1])
                if int(neighbours[k]) in candidate_set
            )
            for s in candidates
        }
        seeds = sorted(candidates, key=lambda s: (-interior[s], s))
        seed_pointer = 0
        while sum(max(value, 0.0) for value in demand.values()) > _AREA_TOL:
            chosen = None
            while heap:
                negative_score, stratum_id = heapq.heappop(heap)
                if is_candidate(stratum_id) and -negative_score == score[stratum_id]:
                    chosen = stratum_id
                    break
            while chosen is None and seed_pointer < len(seeds):
                if is_candidate(seeds[seed_pointer]):
                    chosen = seeds[seed_pointer]
                seed_pointer += 1
            if chosen is None:
                break
            take(chosen, min(capacity[chosen], demand[group_of[chosen]]))

    for intervention_id in sorted(
        by_intervention, key=lambda iid: (order.get(iid, len(order)), iid)
    ):
        grow(intervention_id)
    return {key: value for key, value in allocation.items() if value > _AREA_TOL}


def _solve_milp(
    c: np.ndarray,
    integrality: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    matrix: Any,
    row_lower: np.ndarray,
    row_upper: np.ndarray,
    backend: str,
    time_limit: Optional[float],
    threads: int,
    warm_start: Optional[np.ndarray],
    killed_callback=None,
    mip_rel_gap: Optional[float] = None,
) -> Tuple[str, Optional[np.ndarray], Optional[float]]:
    """Solve a MILP with HiGHS; returns (status, solution, relative gap).

    HiGHS reports "optimal" once the relative gap is within ``mip_rel_gap``.
    """
    if backend == "scipy":
        from scipy.optimize import Bounds, LinearConstraint, milp

        options: dict[str, Any] = {"disp": False}
        if time_limit is not None:
            options["time_limit"] = float(time_limit)
        if mip_rel_gap is not None:
            options["mip_rel_gap"] = float(mip_rel_gap)
        result = milp(
            c,
            integrality=integrality,
            bounds=Bounds(lower, upper),
            constraints=LinearConstraint(matrix, row_lower, row_upper),
            options=options,
        )
        solution = None if result.x is None else np.asarray(result.x, dtype=float)
        status = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded"}.get(
            int(result.status), "solver_error"
        )
        if status == "time_limit" and solution is not None:
            status = "feasible_limit"
        return status, solution, getattr(result, "mip_gap", None)

    import highspy
    from scipy.sparse import csr_matrix

    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("threads", int(threads))
    if time_limit is not None:
        highs.setOptionValue("time_limit", float(time_limit))
    if mip_rel_gap is not None:
        highs.setOptionValue("mip_rel_gap", float(mip_rel_gap))
    lp = highspy.HighsLp()
    lp.num_col_ = len(c)
    lp.num_row_ = matrix.shape[0]
    lp.col_cost_ = np.asarray(c, dtype=np.float64)
    lp.col_lower_ = np.asarray(lower, dtype=np.float64)
    lp.col_upper_ = np.where(np.isinf(upper), highspy.kHighsInf, upper)
    lp.row_lower_ = np.where(np.isinf(row_lower), -highspy.kHighsInf, row_lower)
    lp.row_upper_ = np.where(np.isinf(row_upper), highspy.kHighsInf, row_upper)
    lp.integrality_ = [
        highspy.HighsVarType.kInteger if flag else highspy.HighsVarType.kContinuous
        for flag in integrality
    ]
    rows = csr_matrix(matrix, dtype=np.float64)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = rows.indptr.astype(np.int32)
    lp.a_matrix_.index_ = rows.indices.astype(np.int32)
    lp.a_matrix_.value_ = rows.data.astype(np.float64)
    if highs.passModel(lp) != highspy.HighsStatus.kOk:
        raise RuntimeError("HiGHS could not load the compactness model.")
    if warm_start is not None:
        start = highspy.HighsSolution()
        start.col_value = list(map(float, warm_start))
        start.value_valid = True
        highs.setSolution(start)
    if killed_callback:

        def interrupt_on_cancel(event, callback_message, output, input_data, user):
            if killed_callback():
                user.cancelSolve()

        highs.setCallback(interrupt_on_cancel, highs)
        highs.enableCallbacks()
    highs.run()
    model_status = highs.getModelStatus()
    solution_data = highs.getSolution()
    solution = (
        np.asarray(solution_data.col_value, dtype=float)
        if solution_data.value_valid
        else None
    )
    gap = float(highs.getInfo().mip_gap) if solution is not None else None
    if model_status == highspy.HighsModelStatus.kOptimal:
        return "optimal", solution, gap
    if model_status == highspy.HighsModelStatus.kInfeasible:
        return "infeasible", None, None
    if model_status in (
        highspy.HighsModelStatus.kInterrupt,
        highspy.HighsModelStatus.kHighsInterrupt,
    ):
        return "cancelled", solution, gap
    if solution is not None:
        return "feasible_limit", solution, gap
    return "time_limit", None, None


def improve_compactness(
    planning_units: PlanningUnits,
    pixel_areas_km2: np.ndarray,
    model: OptimizationModel,
    result: OptimizationResult,
    interventions: Sequence[Any],
    mode: str = "standard",
    weight: float = 1.0,
    adjacency_mode: str = "same_intervention",
    outer_edge_factor: float = 1.0,
    max_candidates: int = 500_000,
    backend: str = "scipy",
    time_limit: Optional[float] = None,
    threads: int = 0,
    killed_callback=None,
    adjacency: Optional[StratumAdjacency] = None,
    mip_rel_gap: float = DEFAULT_COMPACTNESS_MIP_GAP,
) -> CompactnessResult:
    """Choose which strata receive the LP's treated area so patches are compact.

    ``standard`` holds weighted shortfall and cost at their optimum, keeps the
    priority score, and minimizes boundary length. ``strong`` holds shortfall and
    cost, and minimizes ``weight * B/B_ref - P/P_ref`` (boundary B, priority P,
    references from the greedy allocation and the LP). Candidates are the LP's
    variables in use plus any variable no dearer per km² than the dearest one in
    use, or only those in use when that exceeds ``max_candidates``. A greedy
    region-growing allocation is always computed; it
    warm-starts highspy and is returned when the MILP is skipped, fails, or is not
    better. The MILP stops at ``time_limit`` or once its relative gap is within
    ``mip_rel_gap``.
    """
    from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

    if mode not in ("standard", "strong"):
        raise ValueError(f"Unsupported compactness mode: {mode!r}.")
    if adjacency_mode not in ADJACENCY_MODES:
        raise ValueError(f"Unsupported compactness adjacency: {adjacency_mode!r}.")
    if not 0 <= outer_edge_factor <= 1:
        raise ValueError("outer_edge_factor must be between zero and one.")
    if weight <= 0:
        raise ValueError("compactness weight must be positive.")
    if not 0 <= mip_rel_gap < 1:
        raise ValueError("mip_rel_gap must be at least zero and below one.")
    if result.status != "optimal":
        raise ValueError("Compactness requires an optimal LP solution.")
    if planning_units.stratum_ids is None:
        raise ValueError("Planning units do not include a stratum-ID raster.")
    started = time.monotonic()
    n_strata = len(planning_units.strata)
    stratum_areas = np.zeros(n_strata, dtype=np.float64)
    for row in planning_units.strata:
        stratum_areas[int(row["stratum_id"])] = float(row["area_km2"])
    if adjacency is None:
        adjacency = compute_stratum_adjacency(
            planning_units.stratum_ids, pixel_areas_km2
        )
    if adjacency.n_strata < n_strata:
        adjacency = dataclasses.replace(
            adjacency,
            n_strata=n_strata,
            outer_km=np.pad(adjacency.outer_km, (0, n_strata - adjacency.n_strata)),
        )
    perimeter = adjacency.perimeter(outer_edge_factor)
    _, _, a_min, a_max = _stratum_pixel_index(
        planning_units.stratum_ids, pixel_areas_km2, n_strata
    )

    records = model.variable_records
    x_count = len(records)
    values = np.asarray(result.variable_values, dtype=np.float64)
    support = [v for v in range(x_count) if values[v] > _AREA_TOL]
    group_strata = {
        int(records[v]["group_index"]): sorted(
            int(s)
            for s in model.group_records[records[v]["group_index"]][
                "source_stratum_ids"
            ]
            if 0 <= int(s) < n_strata
        )
        for v in support
    }
    intervention_order = [_as_mapping(row)["id"] for row in interventions]
    report: dict[str, Any] = {
        "mode": mode,
        "adjacency": adjacency_mode,
        "outer_edge_factor": float(outer_edge_factor),
        "weight": float(weight) if mode == "strong" else None,
        "time_limit_seconds": time_limit,
        "mip_rel_gap_target": float(mip_rel_gap),
    }

    tie_rule = _disaggregate_by_tie_rule(model, values, planning_units.strata)
    variable_of = {
        (int(records[v]["group_index"]), records[v]["intervention_id"]): v
        for v in range(x_count)
    }
    group_of_stratum = {
        int(s): g for g, strata_ids in group_strata.items() for s in strata_ids
    }
    tie_allocation = {
        (s, variable_of[(group_of_stratum[s], iid)]): area
        for (s, iid), area in tie_rule.items()
        if s in group_of_stratum
    }
    greedy = _greedy_compact_allocation(
        support,
        values,
        records,
        group_strata,
        stratum_areas,
        adjacency,
        intervention_order,
    )
    greedy_boundary = _model_boundary(
        greedy, records, adjacency, perimeter, adjacency_mode
    )
    report["model_boundary_km"] = {
        "tie_rule": _model_boundary(
            tie_allocation, records, adjacency, perimeter, adjacency_mode
        ),
        "greedy": greedy_boundary,
    }
    chosen = greedy
    report["method"] = "greedy"

    def candidate_pairs(variables):
        return [
            (int(s), v)
            for v in variables
            for s in model.group_records[records[v]["group_index"]][
                "source_stratum_ids"
            ]
            if 0 <= int(s) < n_strata
        ]

    # Variables no dearer per km² than the dearest one in use can substitute at no
    # extra cost (the cost lock is enforced). Fall back to the LP support if too big.
    max_support_cost = max((float(model.cost[v]) for v in support), default=0.0)
    extended = [
        v
        for v in range(x_count)
        if v in set(support) or float(model.cost[v]) <= max_support_cost + 1e-12
    ]
    pairs = candidate_pairs(extended)
    report["candidate_set"] = "equal_or_lower_cost"
    if len(pairs) > max_candidates:
        pairs = candidate_pairs(support)
        report["candidate_set"] = "lp_support"
    candidate_variables = sorted({v for _, v in pairs})
    for v in candidate_variables:
        group_strata.setdefault(
            int(records[v]["group_index"]),
            sorted(
                int(s)
                for s in model.group_records[records[v]["group_index"]][
                    "source_stratum_ids"
                ]
                if 0 <= int(s) < n_strata
            ),
        )
    report["candidates"] = len(pairs)
    remaining = (
        None if time_limit is None else time_limit - (time.monotonic() - started)
    )
    if not pairs:
        report["reason"] = "No treated area to place."
    elif len(pairs) > max_candidates:
        report["reason"] = (
            f"{len(pairs)} candidate stratum-intervention pairs exceed the limit of "
            f"{max_candidates}; the greedy allocation is used."
        )
    elif remaining is not None and remaining <= 0:
        report["reason"] = "The shared deadline expired before the compactness MILP."
    elif killed_callback and killed_callback():
        report["reason"] = "Cancelled before the compactness MILP."
    else:
        n_lp = model.matrix.shape[1]
        n_pairs = len(pairs)
        candidate_strata = sorted({s for s, _ in pairs})
        strata_column = {s: j for j, s in enumerate(candidate_strata)}
        n_s = len(candidate_strata)
        x_base, y_base = n_lp, n_lp + n_pairs
        big_y_base = y_base + n_pairs
        f_base = big_y_base + n_s
        edge_rows: list[tuple[int, int, float]] = []
        if adjacency.pair_a.size:
            if adjacency_mode == "same_intervention":
                pair_index: dict[str, np.ndarray] = {}
                for k, (s, v) in enumerate(pairs):
                    iid = records[v]["intervention_id"]
                    if iid not in pair_index:
                        pair_index[iid] = np.full(adjacency.n_strata, -1, np.int64)
                    pair_index[iid][s] = y_base + k
                lookups = list(pair_index.values())
            else:
                lookup = np.full(adjacency.n_strata, -1, np.int64)
                for s, j in strata_column.items():
                    lookup[s] = big_y_base + j
                lookups = [lookup]
            for lookup in lookups:
                ya = lookup[adjacency.pair_a]
                yb = lookup[adjacency.pair_b]
                for e in np.flatnonzero((ya >= 0) & (yb >= 0)):
                    edge_rows.append(
                        (int(ya[e]), int(yb[e]), float(adjacency.shared_km[e]))
                    )
        z_base = f_base + n_s
        u_base = z_base + len(edge_rows)
        n_total = u_base + n_pairs

        rows: list[int] = []
        cols: list[int] = []
        coefs: list[float] = []
        row_lower: list[float] = []
        row_upper: list[float] = []

        def add_row(entries, lower, upper):
            index = len(row_lower)
            for col, coef in entries:
                rows.append(index)
                cols.append(col)
                coefs.append(coef)
            row_lower.append(lower)
            row_upper.append(upper)

        pairs_of_variable: dict[int, list[int]] = defaultdict(list)
        pairs_of_stratum: dict[int, list[int]] = defaultdict(list)
        for k, (s, v) in enumerate(pairs):
            pairs_of_variable[v].append(k)
            pairs_of_stratum[s].append(k)
        for v, ks in pairs_of_variable.items():
            add_row([(x_base + k, 1.0) for k in ks] + [(v, -1.0)], 0.0, 0.0)
            add_row(
                [(u_base + k, 1.0) for k in ks],
                -np.inf,
                max(float(a_min[pairs[k][0]]) for k in ks),
            )
        for k, (s, _) in enumerate(pairs):
            # A used unit takes at least one pixel. A sub-pixel remainder u (at most
            # one pixel per variable) may sit in an unused unit, so fractional LP
            # totals stay feasible without earning shared-edge credit.
            add_row(
                [
                    (x_base + k, 1.0),
                    (y_base + k, -stratum_areas[s]),
                    (u_base + k, -1.0),
                ],
                -np.inf,
                0.0,
            )
            add_row([(x_base + k, -1.0), (y_base + k, a_min[s])], -np.inf, 0.0)
            add_row(
                [(y_base + k, 1.0), (big_y_base + strata_column[s], -1.0)], -np.inf, 0.0
            )
        for s, j in strata_column.items():
            ks = pairs_of_stratum[s]
            add_row([(x_base + k, 1.0) for k in ks], -np.inf, stratum_areas[s])
            # "Full" means within one pixel of the stratum area, matching whole pixels.
            full_area = max(stratum_areas[s] - a_max[s], 0.0)
            add_row(
                [(f_base + j, full_area)] + [(x_base + k, -1.0) for k in ks],
                -np.inf,
                0.0,
            )
            add_row([(f_base + j, 1.0), (big_y_base + j, -1.0)], -np.inf, 0.0)
            add_row(
                [(big_y_base + j, 1.0)] + [(y_base + k, -1.0) for k in ks], -np.inf, 0.0
            )
        for strata_ids in group_strata.values():
            entries = []
            for s in strata_ids:
                if s in strata_column:
                    entries += [
                        (big_y_base + strata_column[s], 1.0),
                        (f_base + strata_column[s], -1.0),
                    ]
            if entries:
                add_row(entries, -np.inf, 1.0)
        for e, (col_a, col_b, _) in enumerate(edge_rows):
            add_row([(z_base + e, 1.0), (col_a, -1.0)], -np.inf, 0.0)
            add_row([(z_base + e, 1.0), (col_b, -1.0)], -np.inf, 0.0)

        def tolerance(value):
            return max(1e-7, 1e-6 * abs(value))

        lock_rows = [
            (
                model.cost,
                -np.inf,
                result.objective_cost + tolerance(result.objective_cost),
            )
        ]
        if model.objective == "best_progress":
            shortfall = float(result.weighted_shortfall or 0.0)
            lock_rows.append(
                (_shortfall_weights(model), -np.inf, shortfall + tolerance(shortfall))
            )
        preference_ref = float(result.preference_score or 0.0)
        if mode == "standard" and model.priority_available:
            lock_rows.append(
                (model.preference, preference_ref - tolerance(preference_ref), np.inf)
            )
        for vector, lower, upper in lock_rows:
            add_row(
                [(col, float(vector[col])) for col in np.flatnonzero(vector)],
                lower,
                upper,
            )

        extra = coo_matrix(
            (coefs, (rows, cols)), shape=(len(row_lower), n_total)
        ).tocsr()
        lp_block = hstack(
            (model.matrix, csr_matrix((model.matrix.shape[0], n_total - n_lp)))
        ).tocsr()
        matrix = vstack((lp_block, extra), format="csr")
        lower_rows = np.concatenate(
            (np.full(model.matrix.shape[0], -np.inf), np.asarray(row_lower))
        )
        upper_rows = np.concatenate((model.rhs, np.asarray(row_upper)))

        lower = np.zeros(n_total)
        upper = np.ones(n_total)
        for v, (low, high) in enumerate(model.bounds):
            lower[v] = low
            upper[v] = np.inf if high is None else high
        candidate_set = set(candidate_variables)
        for v in range(x_count):
            if v not in candidate_set:
                upper[v] = 0.0
        for k, (s, _) in enumerate(pairs):
            upper[x_base + k] = stratum_areas[s]
            upper[u_base + k] = a_min[s]
        integrality = np.zeros(n_total, dtype=np.uint8)
        integrality[y_base:z_base] = 1

        objective = np.zeros(n_total)
        if adjacency_mode == "same_intervention":
            for k, (s, _) in enumerate(pairs):
                objective[y_base + k] = perimeter[s]
        else:
            for s, j in strata_column.items():
                objective[big_y_base + j] = perimeter[s]
        for e, (_, _, length) in enumerate(edge_rows):
            objective[z_base + e] = -2.0 * length
        # A remainder is charged as an isolated pixel's perimeter, as written.
        for k, (s, _) in enumerate(pairs):
            if a_min[s] > 0:
                objective[u_base + k] = 4.0 / np.sqrt(a_min[s])
        if mode == "strong":
            boundary_ref = max(greedy_boundary, 1e-12)
            objective *= weight / boundary_ref
            if model.priority_available and preference_ref > 0:
                objective[:n_lp] -= model.preference / preference_ref

        # The greedy allocation mapped onto MILP columns: a feasible warm start in
        # normal cases and the benchmark the MILP must beat.
        warm = np.zeros(n_total)
        warm[:n_lp] = values[:n_lp]
        stratum_total: dict[int, float] = defaultdict(float)
        for k, (s, v) in enumerate(pairs):
            area = greedy.get((s, v), 0.0)
            warm[x_base + k] = area
            warm[y_base + k] = 1.0 if area > _AREA_TOL else 0.0
            stratum_total[s] += area
        for s, j in strata_column.items():
            used = any(warm[y_base + k] for k in pairs_of_stratum[s])
            warm[big_y_base + j] = 1.0 if used else 0.0
            full_area = max(stratum_areas[s] - a_max[s], 0.0)
            warm[f_base + j] = (
                1.0 if used and stratum_total[s] >= full_area - 1e-9 else 0.0
            )
        for e, (col_a, col_b, _) in enumerate(edge_rows):
            warm[z_base + e] = min(warm[col_a], warm[col_b])

        milp_started = time.monotonic()
        status, solution, gap = _solve_milp(
            objective,
            integrality,
            lower,
            upper,
            matrix,
            lower_rows,
            upper_rows,
            backend,
            remaining,
            threads,
            warm,
            killed_callback,
            mip_rel_gap,
        )
        report.update(
            {
                "milp_status": status,
                "milp_gap": gap,
                "milp_seconds": time.monotonic() - milp_started,
                "milp_columns": n_total,
                "milp_rows": matrix.shape[0],
            }
        )
        if solution is not None:
            milp_value = float(objective @ solution)
            greedy_value = float(objective @ warm)
            if milp_value < greedy_value - max(1e-9, 1e-9 * abs(greedy_value)):
                chosen = {
                    (s, v): float(solution[x_base + k])
                    for k, (s, v) in enumerate(pairs)
                    if solution[x_base + k] > _AREA_TOL
                }
                report["method"] = "milp"
                report["reason"] = (
                    "Compactness MILP solved within the gap tolerance."
                    if status == "optimal"
                    else "Best compactness MILP solution within the time limit."
                )
            else:
                report["reason"] = "The MILP did not improve on the greedy allocation."
        else:
            report["reason"] = f"Compactness MILP ended with status {status!r}."

    report["model_boundary_km"]["selected"] = _model_boundary(
        chosen, records, adjacency, perimeter, adjacency_mode
    )
    group_totals = np.zeros(x_count)
    for (_, v), area in chosen.items():
        group_totals[v] += area
    report["cost"] = float(model.cost[:x_count] @ group_totals)
    report["preference_score"] = float(model.preference[:x_count] @ group_totals)
    report["elapsed_seconds"] = time.monotonic() - started
    demands: dict[tuple[int, str], float] = defaultdict(float)
    for (s, v), area in chosen.items():
        demands[(int(s), records[v]["intervention_id"])] += area
    return CompactnessResult(dict(demands), report)


def _compact_order(
    positions: np.ndarray,
    shape: Tuple[int, int],
    treated: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    """Order pixels by distance to treated pixels (or a seed), then score."""
    from scipy.ndimage import distance_transform_edt

    rows_idx, cols_idx = np.divmod(positions, shape[1])
    r0 = max(int(rows_idx.min()) - 1, 0)
    r1 = min(int(rows_idx.max()) + 2, shape[0])
    c0 = max(int(cols_idx.min()) - 1, 0)
    c1 = min(int(cols_idx.max()) + 2, shape[1])
    window = treated[r0:r1, c0:c1]
    if np.any(window):
        distance = distance_transform_edt(~window)[rows_idx - r0, cols_idx - c0]
    else:
        seed = int(np.lexsort((positions, -scores))[0])
        distance = np.hypot(rows_idx - rows_idx[seed], cols_idx - cols_idx[seed])
    return positions[np.lexsort((positions, -scores, distance))]


def allocation_patch_metrics(
    intervention_raster: np.ndarray,
    pixel_areas_km2: np.ndarray,
    intervention_codes: Mapping[str, int],
    min_patch_km2: float = 1.0,
) -> dict[str, Any]:
    """Patch statistics measured on the written allocation (8-connected patches)."""
    from scipy import ndimage

    areas = np.where(
        np.isfinite(pixel_areas_km2) & (pixel_areas_km2 > 0), pixel_areas_km2, 0.0
    )
    sides = np.sqrt(areas)
    structure = np.ones((3, 3), dtype=bool)

    def metrics(mask: np.ndarray) -> dict[str, Any]:
        area = float(np.sum(areas[mask]))
        if not np.any(mask):
            return {
                "area_km2": 0.0,
                "n_patches": 0,
                "median_patch_km2": 0.0,
                "largest_patch_km2": 0.0,
                "share_in_large_patches": None,
                "boundary_km": 0.0,
                "edge_density_km_per_km2": None,
            }
        labels, n_patches = ndimage.label(mask, structure=structure)
        patch_areas = np.bincount(labels.ravel(), weights=areas.ravel())[1:]
        padded = np.pad(mask, 1)
        inside_neighbours = (
            padded[:-2, 1:-1].astype(np.int8)
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
        )
        boundary = float(np.sum(((4 - inside_neighbours) * sides)[mask]))
        return {
            "area_km2": area,
            "n_patches": int(n_patches),
            "median_patch_km2": float(np.median(patch_areas)),
            "largest_patch_km2": float(np.max(patch_areas)),
            "share_in_large_patches": float(
                np.sum(patch_areas[patch_areas >= min_patch_km2]) / area
            )
            if area > 0
            else None,
            "boundary_km": boundary,
            "edge_density_km_per_km2": boundary / area if area > 0 else None,
        }

    by_intervention = {
        intervention_id: metrics(intervention_raster == code)
        for intervention_id, code in intervention_codes.items()
    }
    codes = list(intervention_codes.values())
    return {
        "min_patch_km2": float(min_patch_km2),
        "by_intervention": by_intervention,
        "all_interventions": metrics(np.isin(intervention_raster, codes)),
    }


def build_allocation_arrays(
    arr: np.ndarray,
    land_types: np.ndarray,
    pixel_areas_km2: np.ndarray,
    planning_units: PlanningUnits,
    model: OptimizationModel,
    result: OptimizationResult,
    interventions: Sequence[Any],
    priority_scores: Optional[np.ndarray] = None,
    arr_nodata: int = -32768,
    stratum_demands: Optional[Mapping[tuple[int, str], float]] = None,
    compact_fill: Optional[str] = None,
    patch_min_area_km2: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Disaggregate an LP solution to whole pixels without exceeding LP quotas.

    ``stratum_demands`` (from :func:`improve_compactness`) fixes the km² per
    (stratum, intervention); otherwise group totals are split by priority band and
    unit ID. With ``compact_fill`` ("same_intervention" or "any_intervention"),
    whole strata are written first and partly filled strata grow outward from
    already treated pixels instead of following score and row-major order.
    """
    _validate_raster_shapes(arr, land_types, pixel_areas_km2)
    if result.status != "optimal":
        raise ValueError("Only an optimal LP solution can be disaggregated.")
    if any(array.shape != arr.shape for array in (planning_units.unit_ids,)):
        raise ValueError("Planning-unit IDs do not match the ARR raster.")
    if compact_fill not in (None, *ADJACENCY_MODES):
        raise ValueError(f"Unsupported compact fill mode: {compact_fill!r}.")
    intervention_rows = [_as_mapping(row) for row in interventions]
    intervention_by_id = {row["id"]: row for row in intervention_rows}
    intervention_codes = {
        row["id"]: code for code, row in enumerate(intervention_rows, start=1)
    }
    if len(intervention_codes) > np.iinfo(np.int32).max:
        raise ValueError("Too many interventions for the allocation raster.")

    stratum_by_id = {int(row["stratum_id"]): row for row in planning_units.strata}
    if stratum_demands is None:
        demands = _disaggregate_by_tie_rule(
            model, result.variable_values, planning_units.strata
        )
    else:
        demands = {
            (int(stratum_id), intervention_id): float(area)
            for (stratum_id, intervention_id), area in stratum_demands.items()
            if area > 0
        }

    class_raster = np.zeros(arr.shape, dtype=np.int32)
    intervention_raster = np.zeros(arr.shape, dtype=np.int32)
    share_raster = np.zeros(arr.shape, dtype=np.int32)
    outside = ~np.isin(arr, ARR_CLASSES)
    class_raster[outside] = arr_nodata
    intervention_raster[outside] = arr_nodata
    share_raster[outside] = arr_nodata
    actual_by_variable: dict[tuple[int, str], float] = defaultdict(float)
    used = np.zeros(arr.shape, dtype=bool)
    pixel_index = None
    if planning_units.stratum_ids is not None:
        pixel_index = _stratum_pixel_index(
            planning_units.stratum_ids, pixel_areas_km2, len(planning_units.strata)
        )

    def is_partial(item) -> bool:
        (stratum_id, _), target_area = item
        return target_area < float(stratum_by_id[stratum_id]["area_km2"]) * (1 - 1e-9)

    group_of_stratum = {
        int(stratum_id): idx
        for idx, group in enumerate(model.group_records)
        for stratum_id in group["source_stratum_ids"]
    }
    ordered = sorted(demands.items())
    if compact_fill:
        ordered.sort(key=is_partial)
    # Sub-pixel remainders that one stratum cannot take are carried to the next
    # stratum of the same group and intervention, then topped up at the end, so
    # whole-pixel rounding loses at most one pixel per group and intervention.
    carry: dict[tuple[int, str], float] = defaultdict(float)
    actual_by_pair: dict[tuple[int, str], float] = defaultdict(float)
    running_cost = [0.0]

    def unit_cost(stratum_id: int, intervention_id: str) -> float:
        return float(
            intervention_by_id[intervention_id].get("relative_cost_per_km2", 1)
        ) * float(stratum_by_id[stratum_id].get("cost_multiplier", 1.0))

    def unused_positions(stratum_id: int) -> np.ndarray:
        stratum = stratum_by_id[stratum_id]
        if pixel_index is not None:
            order, starts, _, _ = pixel_index
            positions = order[starts[stratum_id] : starts[stratum_id + 1]]
            return positions[~used.ravel()[positions]]
        candidates = (
            (planning_units.unit_ids == int(stratum["unit_id"]))
            & (arr == int(stratum["arr_class"]))
            & (land_types == int(stratum["land_type"]))
            & (planning_units.priority_bands == int(stratum["priority_band"]))
            & planning_units.eligible_mask
            & ~used
        )
        return np.flatnonzero(candidates)

    def fill(stratum_id: int, intervention_id: str, target_area: float, compact):
        stratum = stratum_by_id[stratum_id]
        positions = unused_positions(stratum_id)
        if positions.size == 0:
            return target_area
        if priority_scores is not None and int(stratum["priority_band"]) > 0:
            scores = priority_scores[int(stratum["arr_class"]) - 1].ravel()[positions]
        else:
            scores = np.zeros(positions.size)
        if compact:
            treated = (
                intervention_raster == intervention_codes[intervention_id]
                if compact_fill == "same_intervention"
                else used
            )
            positions = _compact_order(positions, arr.shape, treated, scores)
        else:
            positions = positions[np.lexsort((positions, -scores))]
        remaining = target_area
        tolerance = 1e-9 * max(1.0, target_area)
        for position in positions:
            area = float(pixel_areas_km2.ravel()[position])
            if area <= remaining + tolerance:
                used.ravel()[position] = True
                class_raster.ravel()[position] = int(stratum["arr_class"])
                intervention_raster.ravel()[position] = intervention_codes[
                    intervention_id
                ]
                actual_by_variable[(stratum_id, intervention_id)] += area
                actual_by_pair[
                    (group_of_stratum.get(stratum_id, -1), intervention_id)
                ] += area
                running_cost[0] += area * unit_cost(stratum_id, intervention_id)
                remaining -= area
            if remaining <= tolerance:
                break
        return max(0.0, remaining)

    for (stratum_id, intervention_id), target_area in ordered:
        key = (group_of_stratum.get(stratum_id, -1), intervention_id)
        compact = bool(compact_fill) and is_partial(
            ((stratum_id, intervention_id), target_area)
        )
        carry[key] = fill(
            stratum_id, intervention_id, target_area + carry[key], compact
        )

    def fill_group(group_index: int, intervention_id: str, remaining: float) -> float:
        group_strata = [
            int(s) for s in model.group_records[group_index]["source_stratum_ids"]
        ]
        # Prefer strata already treated by this intervention, then the rest.
        group_strata.sort(
            key=lambda s: ((s, intervention_id) not in actual_by_variable, s)
        )
        for stratum_id in group_strata:
            remaining = fill(stratum_id, intervention_id, remaining, bool(compact_fill))
            if remaining <= 1e-10:
                break
        return remaining

    for (group_index, intervention_id), remaining in sorted(carry.items()):
        if group_index < 0 or remaining <= 1e-10:
            continue
        carry[(group_index, intervention_id)] = fill_group(
            group_index, intervention_id, remaining
        )

    # Goal coefficients per (group, intervention), for whole-pixel goal checks.
    goal_pairs: dict[str, dict[tuple[int, str], float]] = {}
    for goal in model.goal_records:
        ids = set(goal.get("intervention_ids", ()))
        pairs: dict[tuple[int, str], float] = {}
        for variable_index, coefficient in model.goal_rows[goal["id"]][
            "coefficients"
        ].items():
            if coefficient <= 0:
                continue
            variable = model.variable_records[variable_index]
            if variable["intervention_id"] in ids:
                pairs[(variable["group_index"], variable["intervention_id"])] = float(
                    coefficient
                )
        goal_pairs[goal["id"]] = pairs

    def goal_achieved(goal_id: str) -> float:
        return sum(
            coefficient * actual_by_pair.get(pair, 0.0)
            for pair, coefficient in goal_pairs[goal_id].items()
        )

    # Whole-pixel rounding can leave an at-least goal short by a fraction of a
    # pixel per contributing group. Round up by whole pixels where that keeps
    # at-most goals and any budget satisfied; the extra cost is reported.
    lp_shortfall = {row["id"]: row["shortfall_km2"] for row in result.goals}
    pixel_step = float(np.max(pixel_areas_km2[~outside])) if (~outside).any() else 0.0
    at_most_goals = [
        goal for goal in model.goal_records if goal.get("direction") == "at_most"
    ]
    for goal in model.goal_records:
        if goal.get("direction", "at_least") != "at_least" or pixel_step <= 0:
            continue
        if lp_shortfall.get(goal["id"], 0.0) > 1e-8:
            continue
        target = float(goal["_target_km2"])
        tried: set[tuple[int, str]] = set()
        while goal_achieved(goal["id"]) + 1e-8 < target:
            candidates = sorted(
                (
                    pair
                    for pair in goal_pairs[goal["id"]]
                    if pair not in tried and pair[0] >= 0
                ),
                key=lambda pair: (-carry.get(pair, 0.0), pair),
            )
            if not candidates:
                break
            pair = candidates[0]
            tried.add(pair)
            group_index, intervention_id = pair
            if any(
                goal_achieved(other["id"])
                + goal_pairs[other["id"]].get(pair, 0.0) * pixel_step
                > float(other["_target_km2"]) + 1e-8
                for other in at_most_goals
                if pair in goal_pairs[other["id"]]
            ):
                continue
            if model.budget is not None and model.objective == "best_progress":
                worst = max(
                    unit_cost(int(s), intervention_id)
                    for s in model.group_records[group_index]["source_stratum_ids"]
                )
                if running_cost[0] + worst * pixel_step > float(model.budget) + 1e-8:
                    continue
            before = actual_by_pair.get(pair, 0.0)
            fill_group(group_index, intervention_id, pixel_step)
            if actual_by_pair.get(pair, 0.0) > before:
                carry[pair] = 0.0
                tried.discard(pair)

    unit_ids = planning_units.unit_ids.ravel()
    in_unit = unit_ids >= 0
    if in_unit.any():
        n_units = int(unit_ids[in_unit].max()) + 1
        areas = pixel_areas_km2.ravel().astype(np.float64)
        unit_areas = np.bincount(unit_ids[in_unit], areas[in_unit], minlength=n_units)
        treated = in_unit & used.ravel()
        treated_areas = np.bincount(
            unit_ids[treated], areas[treated], minlength=n_units
        )
        used_positions = np.flatnonzero(used.ravel() & in_unit)
        used_units = unit_ids[used_positions]
        denominators = unit_areas[used_units]
        shares = np.zeros(used_positions.size, dtype=np.float64)
        nonzero = denominators > 0
        shares[nonzero] = (
            100.0 * treated_areas[used_units[nonzero]] / denominators[nonzero]
        )
        share_raster.ravel()[used_positions] = np.round(shares).astype(np.int32)

    actual_cost = 0.0
    actual_by_group_intervention: dict[tuple[int, str], float] = defaultdict(float)
    for (stratum_id, intervention_id), actual_area in actual_by_variable.items():
        stratum = stratum_by_id[stratum_id]
        multiplier = float(stratum.get("cost_multiplier", 1.0))
        actual_cost += (
            actual_area
            * float(intervention_by_id[intervention_id].get("relative_cost_per_km2", 1))
            * multiplier
        )
        actual_by_group_intervention[
            (group_of_stratum[stratum_id], intervention_id)
        ] += actual_area

    goal_results = []
    for goal in model.goal_records:
        achieved = 0.0
        coefficients = model.goal_rows[goal["id"]]["coefficients"]
        for variable_index, variable in enumerate(model.variable_records):
            if variable["intervention_id"] not in set(goal.get("intervention_ids", ())):
                continue
            group_index = variable["group_index"]
            coefficient = coefficients.get(variable_index, 0.0)
            if coefficient <= 0:
                continue
            group = model.group_records[group_index]
            allocated = actual_by_group_intervention.get(
                (group_index, variable["intervention_id"]), 0.0
            )
            achieved += allocated * coefficient
        target = float(goal["_target_km2"])
        direction = goal.get("direction", "at_least")
        satisfied = (
            achieved + 1e-8 >= target
            if direction == "at_least"
            else achieved <= target + 1e-8
        )
        goal_results.append(
            {
                "id": goal["id"],
                "name": goal.get("name", goal["id"]),
                "target_km2": target,
                "achieved_km2": achieved,
                "shortfall_km2": max(0.0, target - achieved)
                if direction == "at_least"
                else 0.0,
                "satisfied": satisfied,
            }
        )
    summary = {
        "status": "optimal"
        if all(row["satisfied"] for row in goal_results)
        else "whole_pixel_gap",
        "lp_cost": result.objective_cost,
        "actual_cost": actual_cost,
        "lp_preference_score": result.preference_score,
        "lp_goals": result.goals,
        "goals": goal_results,
        "whole_pixel_feasible": all(row["satisfied"] for row in goal_results),
        "intervention_codes": intervention_codes,
        "allocation_area_km2": float(np.sum(pixel_areas_km2[used])),
        "patches": allocation_patch_metrics(
            intervention_raster, pixel_areas_km2, intervention_codes, patch_min_area_km2
        ),
    }
    return class_raster, intervention_raster, share_raster, summary


def write_allocation(
    output_path: str,
    arr: np.ndarray,
    land_types: np.ndarray,
    pixel_areas_km2: np.ndarray,
    planning_units: PlanningUnits,
    model: OptimizationModel,
    result: OptimizationResult,
    interventions: Sequence[Any],
    geotransform: tuple,
    projection: str,
    priority_scores: Optional[np.ndarray] = None,
    arr_nodata: int = -32768,
    stratum_demands: Optional[Mapping[tuple[int, str], float]] = None,
    compact_fill: Optional[str] = None,
    patch_min_area_km2: float = 1.0,
) -> dict[str, Any]:
    """Write the three-band integer allocation GeoTIFF and return its audit."""
    from osgeo import gdal

    classes, intervention_ids, treated_share, summary = build_allocation_arrays(
        arr,
        land_types,
        pixel_areas_km2,
        planning_units,
        model,
        result,
        interventions,
        priority_scores=priority_scores,
        arr_nodata=arr_nodata,
        stratum_demands=stratum_demands,
        compact_fill=compact_fill,
        patch_min_area_km2=patch_min_area_km2,
    )
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        output_path,
        arr.shape[1],
        arr.shape[0],
        3,
        gdal.GDT_Int32,
        options=["COMPRESS=LZW", "TILED=YES", "BIGTIFF=IF_SAFER"],
    )
    if dataset is None:
        raise RuntimeError(f"Could not create allocation raster: {output_path}")
    dataset.SetGeoTransform(geotransform)
    dataset.SetProjection(projection)
    for index, (array, name) in enumerate(
        (
            (classes, "Allocated ARR class (0 = untreated)"),
            (intervention_ids, "Intervention ID (0 = untreated)"),
            (treated_share, "Share of planning unit treated (percent)"),
        ),
        start=1,
    ):
        band = dataset.GetRasterBand(index)
        band.SetNoDataValue(arr_nodata)
        band.SetDescription(name)
        band.WriteArray(array)
    dataset.FlushCache()
    dataset = None
    return summary


def optimize_allocation(
    arr: np.ndarray,
    pixel_areas_km2: np.ndarray,
    interventions: Sequence[Any],
    goals: Sequence[Any],
    geotransform: tuple,
    projection: str,
    output_path: str,
    land_types: Optional[np.ndarray] = None,
    priority_scores: Optional[np.ndarray] = None,
    priority_coverage: Optional[np.ndarray] = None,
    region_masks: Optional[Mapping[str, np.ndarray]] = None,
    goal_regions: Optional[Sequence[Mapping[str, Any]]] = None,
    risk_values: Optional[np.ndarray] = None,
    cost_multipliers: Optional[np.ndarray] = None,
    settings: Optional[Any] = None,
    arr_nodata: int = -32768,
    land_type_nodata: Optional[int] = None,
    score_nodata: Optional[float] = None,
    killed_callback=None,
    progress_callback=None,
    land_cover_scope: Optional[np.ndarray] = None,
) -> Tuple[dict[str, Any], Optional[str]]:
    """Build units, solve, and write an allocation for aligned raster arrays."""
    run_started = time.monotonic()
    setting_values = _as_mapping(settings) if settings is not None else {}
    compactness = setting_values.get("compactness", "standard")
    if compactness not in COMPACTNESS_MODES:
        raise ValueError(f"Unsupported compactness mode: {compactness!r}.")
    adjacency_mode = setting_values.get("compactness_adjacency", "same_intervention")
    time_limit = setting_values.get("max_run_seconds", 600)
    compactness_max_candidates = int(
        setting_values.get("compactness_max_candidates", 500_000)
    )
    compactness_time_limit = setting_values.get(
        "compactness_time_limit_seconds", DEFAULT_COMPACTNESS_TIME_LIMIT
    )
    compactness_mip_gap = float(
        setting_values.get("compactness_mip_gap", DEFAULT_COMPACTNESS_MIP_GAP)
    )
    # Solver stages stop early enough to leave time for writing the rasters, so
    # the whole run ends within max_run_seconds.
    solve_deadline = (
        None
        if time_limit is None
        else run_started + time_limit - _write_reserve_seconds(time_limit)
    )

    def solve_seconds_left() -> Optional[float]:
        if solve_deadline is None:
            return None
        return max(0.0, solve_deadline - time.monotonic())

    if land_types is None:
        land_types = np.ones(arr.shape, dtype=np.int32)
    if land_types.shape != arr.shape:
        raise ValueError("Land-type values must match the ARR raster.")
    if land_cover_scope is not None and land_cover_scope.shape != arr.shape:
        raise ValueError("Land-cover scope values must match the ARR raster.")
    scoped_interventions, scoped_goals, compiled_scope_masks = compile_scope_masks(
        interventions,
        goals,
        region_masks=region_masks,
        land_cover=land_cover_scope,
    )
    planning_region_masks = dict(compiled_scope_masks)
    scope_goal_regions = []
    for goal in scoped_goals:
        scope_id = goal.get("_scope_id")
        if scope_id is None:
            continue
        amount = float(goal.get("amount", 0))
        unit = goal.get("unit", "km2")
        if unit == "ha":
            target_km2 = amount / 100.0
        elif unit == "km2":
            target_km2 = amount
        elif unit == "custom":
            target_km2 = amount * float(goal.get("hectares_per_unit") or 0) / 100.0
        elif unit == "percent_region":
            target_km2 = amount / 100.0 * float(
                np.sum(
                    pixel_areas_km2[compiled_scope_masks[scope_id]]
                )
            )
        else:
            target_km2 = 0.0
        if target_km2 > 0:
            scope_goal_regions.append(
                {"region_id": scope_id, "target_km2": target_km2}
            )
    for request in goal_regions or ():
        region_id = request.get("region_id")
        if region_id in (region_masks or {}):
            planning_region_masks.setdefault(region_id, region_masks[region_id])
            scope_goal_regions.append(dict(request))
    if killed_callback and killed_callback():
        raise RuntimeError("Optimization cancelled before planning-unit construction.")
    planning_units = build_planning_units(
        arr=arr,
        pixel_areas_km2=pixel_areas_km2,
        land_types=land_types,
        priority_scores=priority_scores,
        priority_coverage=priority_coverage,
        region_masks=planning_region_masks,
        goal_regions=scope_goal_regions,
        risk_values=risk_values,
        cost_multipliers=cost_multipliers,
        target_cells=int(setting_values.get("planning_unit_target_cells", 500_000)),
        cell_size_km=setting_values.get("planning_unit_size_km"),
        arr_nodata=arr_nodata,
        land_type_nodata=land_type_nodata,
        score_nodata=score_nodata,
    )
    if progress_callback:
        progress_callback(20.0)
    region_areas = {
        "national": float(np.sum(pixel_areas_km2[planning_units.unit_ids >= 0]))
    }
    for scope_id, mask in planning_region_masks.items():
        region_areas[scope_id] = float(
            np.sum(pixel_areas_km2[(planning_units.unit_ids >= 0) & mask])
        )
    model = build_model(
        planning_units.strata,
        scoped_interventions,
        scoped_goals,
        objective=setting_values.get("objective", "min_cost"),
        budget=setting_values.get("budget"),
        region_areas_km2=region_areas,
    )
    if progress_callback:
        progress_callback(30.0)
    result = solve_model(
        model,
        backend=setting_values.get("solver_backend", "scipy"),
        time_limit=None if time_limit is None else max(1.0, solve_seconds_left()),
        threads=setting_values.get("threads", 0),
        killed_callback=killed_callback,
        progress_callback=lambda pct: (
            progress_callback(30.0 + pct * 0.4) if progress_callback else None
        ),
    )
    report = {
        "status": result.status,
        "message": result.message,
        "objective": model.objective,
        "solver": result.solver,
        "elapsed_seconds": result.elapsed_seconds,
        "cost_lp": result.objective_cost,
        "weighted_shortfall_lp": result.weighted_shortfall,
        "priority_preference_lp": result.preference_score,
        "goals_lp": result.goals,
        "capacity_checks": model.goal_rows.get("_capacities", []),
        "settings": {
            "planning_unit_target_cells": int(
                setting_values.get("planning_unit_target_cells", 500_000)
            ),
            "planning_unit_size_km": setting_values.get("planning_unit_size_km"),
            "compactness_max_candidates": compactness_max_candidates,
            "compactness_time_limit_seconds": compactness_time_limit,
            "compactness_mip_gap": compactness_mip_gap,
            "write_reserve_seconds": None
            if time_limit is None
            else _write_reserve_seconds(time_limit),
            "solver_backend": setting_values.get("solver_backend", "scipy"),
            "threads": setting_values.get("threads", 0),
            "compactness": compactness,
            "compactness_adjacency": adjacency_mode,
        },
        "planning_units": {
            "n_units": int(np.max(planning_units.unit_ids) + 1)
            if np.any(planning_units.unit_ids >= 0)
            else 0,
            "n_strata": len(planning_units.strata),
            "cell_width_pixels": planning_units.cell_width_pixels,
            "eligible_area_km2": float(
                np.sum(pixel_areas_km2[planning_units.eligible_mask])
            ),
            "priority_available": planning_units.priority_available,
        },
    }
    if result.status != "optimal":
        if progress_callback:
            progress_callback(100.0)
        return report, None
    stratum_demands = None
    if compactness == "off":
        report["compactness"] = {"mode": "off"}
    else:
        if progress_callback:
            progress_callback(70.0)
        remaining = solve_seconds_left()
        if compactness_time_limit is not None:
            remaining = (
                float(compactness_time_limit)
                if remaining is None
                else min(remaining, float(compactness_time_limit))
            )
        compact = improve_compactness(
            planning_units,
            pixel_areas_km2,
            model,
            result,
            scoped_interventions,
            mode=compactness,
            weight=float(setting_values.get("compactness_weight", 1.0)),
            adjacency_mode=adjacency_mode,
            outer_edge_factor=float(
                setting_values.get("compactness_outer_edge_factor", 1.0)
            ),
            max_candidates=compactness_max_candidates,
            backend=setting_values.get("solver_backend", "scipy"),
            time_limit=remaining,
            threads=setting_values.get("threads", 0),
            killed_callback=killed_callback,
            mip_rel_gap=compactness_mip_gap,
        )
        stratum_demands = compact.stratum_demands
        report["compactness"] = compact.report
    if killed_callback and killed_callback():
        raise RuntimeError("Optimization cancelled before allocation writing.")
    allocation_report = write_allocation(
        output_path=output_path,
        arr=arr,
        land_types=land_types,
        pixel_areas_km2=pixel_areas_km2,
        planning_units=planning_units,
        model=model,
        result=result,
        interventions=interventions,
        geotransform=geotransform,
        projection=projection,
        priority_scores=priority_scores,
        arr_nodata=arr_nodata,
        stratum_demands=stratum_demands,
        compact_fill=None if compactness == "off" else adjacency_mode,
        patch_min_area_km2=float(setting_values.get("patch_min_area_km2", 1.0)),
    )
    report["allocation"] = allocation_report
    report["status"] = allocation_report["status"]
    if progress_callback:
        progress_callback(100.0)
    return report, output_path
