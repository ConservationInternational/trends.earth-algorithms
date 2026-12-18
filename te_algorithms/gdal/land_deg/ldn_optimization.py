"""Planning-unit construction and open-source LDN allocation optimization."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

ARR_CLASSES = (1, 2, 3)
ARR_NAMES = {1: "avoid", 2: "reduce", 3: "reverse"}


OBJECTIVES = ("min_cost", "max_benefit", "best_progress")
OBJECTIVE_DIRECTIONS = ("maximize", "minimize")
COMBINATIONS = ("weighted", "ordered")
DEFAULT_VALUE_BINS = 32
DEFAULT_MAX_STRATA = 2_000_000
DEFAULT_OBJECTIVE_TOLERANCE = 0.001


@dataclasses.dataclass
class PlanningUnits:
    """Raster-derived unit identifiers and their eligible stratum summaries."""

    unit_ids: np.ndarray
    strata: list[dict[str, Any]]
    eligible_mask: np.ndarray
    cell_width_pixels: int
    # Pixel-level stratum IDs (-1 outside strata), used for adjacency and placement.
    stratum_ids: Optional[np.ndarray] = None
    excluded_area_km2: float = 0.0
    value_nodata_area_km2: float = 0.0
    value_bins: dict[str, int] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class OptimizationModel:
    """Sparse LP and mappings needed to expand its solution to planning units.

    Goal rows and objective goals store, per LP variable, the coefficient used by
    the LP and its ``multiplier`` (the counting factor: 1, effectiveness, or
    effectiveness x risk). For value goals the coefficient is the multiplier times
    the group's mean value density, so written pixels can be scored with their own
    values as multiplier x pixel value.
    """

    matrix: Any
    rhs: np.ndarray
    bounds: list[Tuple[float, Optional[float]]]
    cost: np.ndarray
    variable_records: list[dict[str, Any]]
    group_records: list[dict[str, Any]]
    goal_records: list[dict[str, Any]]
    goal_rows: dict[str, dict[str, Any]]
    shortfall_indices: dict[str, int]
    budget: Optional[float]
    objective: str
    objective_goals: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    combination: str = "weighted"
    tolerance: float = DEFAULT_OBJECTIVE_TOLERANCE
    warnings: list[str] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class OptimizationResult:
    """Solver output and user-facing optimization diagnostics.

    ``stages`` lists every lexicographic stage in solve order with its minimized
    vector; compactness keeps them within tolerance of their solved values.
    ``objectives`` reports each maximize/minimize goal with its LP value, the
    best value achievable given earlier stages, and its normalizing scale.
    """

    status: str
    message: str
    objective_cost: Optional[float]
    weighted_shortfall: Optional[float]
    benefit: Optional[float]
    variable_values: np.ndarray
    goals: list[dict[str, Any]]
    capacities: list[dict[str, Any]]
    elapsed_seconds: float
    solver: str = "scipy.optimize.linprog(method='highs')"
    objectives: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    stages: list[dict[str, Any]] = dataclasses.field(default_factory=list)


def _as_mapping(value: Any) -> dict:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "dump"):
        return value.dump()
    raise TypeError(
        "Interventions, targets and objectives must be mappings or schema objects."
    )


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
            raise ValueError(f"Unknown scope region IDs: {', '.join(sorted(unknown))}.")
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


def compile_exclusion_mask(
    exclusions: Optional[Mapping[str, Any]],
    shape: Tuple[int, int],
    region_masks: Optional[Mapping[str, np.ndarray]] = None,
    land_cover: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Union of the plan-level excluded regions and land-cover classes.

    Returns None when nothing is excluded. Unlike row scopes, which keep pixels
    inside both the regions and the classes, exclusions remove pixels inside
    either.
    """
    exclusions = _as_mapping(exclusions) if exclusions else {}
    region_ids = sorted(set(map(str, exclusions.get("region_ids") or ())))
    classes = sorted(set(map(int, exclusions.get("land_cover_classes") or ())))
    if not region_ids and not classes:
        return None
    mask = np.zeros(shape, dtype=bool)
    for region_id in region_ids:
        region_mask = (region_masks or {}).get(region_id)
        if region_mask is None:
            raise ValueError(f"Excluded region {region_id!r} is unavailable.")
        if region_mask.shape != shape:
            raise ValueError(
                f"Excluded region {region_id!r} does not match the planning grid."
            )
        mask |= region_mask.astype(bool)
    if classes:
        if land_cover is None:
            raise ValueError(
                "Land-cover classes are excluded but no land-cover layer is available."
            )
        if land_cover.shape != shape:
            raise ValueError("The land-cover layer does not match the planning grid.")
        mask |= np.isin(land_cover, classes)
    return mask


def _validate_raster_shapes(*arrays: Optional[np.ndarray]) -> Tuple[int, int]:
    shapes = [array.shape for array in arrays if array is not None]
    if not shapes:
        raise ValueError("At least one planning raster is required.")
    if any(len(shape) != 2 for shape in shapes) or len(set(shapes)) != 1:
        raise ValueError(
            "All planning arrays must have the same two-dimensional shape."
        )
    return shapes[0]


def quantize(
    values: np.ndarray, mask: np.ndarray, bins: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Bin ``values`` inside ``mask`` into at most ``bins`` area-free quantile bins.

    Returns integer codes (-1 outside the mask or for non-finite values) and the
    representative value of each code. With no more distinct values than bins
    every distinct value keeps its own code, so categorical and coarse inputs
    stay exact.
    """
    if bins < 1:
        raise ValueError("bins must be at least one.")
    codes = np.full(values.shape, -1, dtype=np.int64)
    inside = mask & np.isfinite(values)
    selected = values[inside]
    if selected.size == 0:
        return codes, np.array([], dtype=np.float64)
    distinct = np.unique(selected)
    if distinct.size <= bins:
        codes[inside] = np.searchsorted(distinct, selected)
        return codes, distinct.astype(np.float64)
    edges = np.unique(np.quantile(selected, np.linspace(0, 1, bins + 1)[1:-1]))
    bin_codes = np.searchsorted(edges, selected, side="right")
    codes[inside] = bin_codes
    sums = np.bincount(bin_codes, weights=selected, minlength=edges.size + 1)
    counts = np.bincount(bin_codes, minlength=edges.size + 1)
    representatives = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    return codes, representatives


def build_planning_units(
    arr: np.ndarray,
    pixel_areas_km2: np.ndarray,
    land_types: Optional[np.ndarray] = None,
    value_layers: Optional[Mapping[str, np.ndarray]] = None,
    region_masks: Optional[Mapping[str, np.ndarray]] = None,
    goal_regions: Optional[Sequence[Mapping[str, Any]]] = None,
    risk_values: Optional[np.ndarray] = None,
    intervention_costs: Optional[Mapping[str, np.ndarray]] = None,
    intervention_effectiveness: Optional[Mapping[str, np.ndarray]] = None,
    target_cells: int = 500_000,
    cell_size_km: Optional[float] = None,
    arr_nodata: int = -32768,
    land_type_nodata: Optional[int] = None,
    exclusion_mask: Optional[np.ndarray] = None,
    value_layer_bins: Optional[Mapping[str, int]] = None,
    risk_bins: int = DEFAULT_VALUE_BINS,
    max_strata: int = DEFAULT_MAX_STRATA,
    intervention_cost_bins: Optional[Mapping[str, int]] = None,
    intervention_effectiveness_bins: Optional[Mapping[str, int]] = None,
    worker_threads: int = 1,
) -> PlanningUnits:
    """Derive aligned grid units and class/land-type/value strata.

    The array API keeps raster I/O and AOI transformation in the calling layer.
    ``region_masks`` maps stable region IDs to ARR-grid boolean masks. A unit is
    split by the complete membership signature, so no unit crosses a goal or
    jurisdiction region boundary. Small goal regions can request finer grid
    cells by supplying ``{"region_id": ..., "target_km2": ...}`` entries.

    ``value_layers`` maps layer IDs to per-hectare densities (NaN for nodata).
    Pixels lacking any layer's value, or inside ``exclusion_mask``, are not
    eligible for any intervention. Each layer is split into quantile bins whose
    codes are part of the stratum key; strata keep the exact value total
    (density x hectares) of their pixels. ``value_layer_bins`` sets each layer's
    bin count independently (default 32); adding layers never reduces it.
    ``risk_bins`` controls risk raster binning.

    ``intervention_costs`` maps intervention IDs to per-pixel cost multipliers
    (NaN for nodata). They do not split strata by value: each stratum keeps the
    area-weighted mean multiplier per intervention, and that mean is binned
    into ``intervention_cost_bins`` quantile classes (default 32) that the
    optimizer uses to group strata. Strata are split only by whether each
    intervention has a cost; an intervention cannot treat pixels without one.
    ``intervention_effectiveness`` maps intervention IDs to per-pixel
    effectiveness multipliers in [0, 1] (NaN for nodata). Each stratum keeps
    the area-weighted mean and is split by effectiveness quantile.
    If the actual number of strata exceeds ``max_strata``, construction stops
    before summaries and model construction, without coarsening any layer.
    """
    value_layers = dict(value_layers or {})
    value_layer_bins = dict(value_layer_bins or {})
    intervention_costs = dict(intervention_costs or {})
    intervention_effectiveness = dict(intervention_effectiveness or {})
    intervention_cost_bins = dict(intervention_cost_bins or {})
    intervention_effectiveness_bins = dict(intervention_effectiveness_bins or {})
    unknown_layers = set(value_layer_bins) - set(value_layers)
    if unknown_layers:
        raise ValueError(
            f"Class counts reference unknown value layers: {sorted(unknown_layers)}"
        )
    unknown_costs = set(intervention_cost_bins) - set(intervention_costs)
    if unknown_costs:
        raise ValueError(
            "Cost class counts reference interventions without a cost raster: "
            f"{sorted(unknown_costs)}"
        )
    unknown_effectiveness = set(intervention_effectiveness_bins) - set(
        intervention_effectiveness
    )
    if unknown_effectiveness:
        raise ValueError(
            "Effectiveness class counts reference interventions without an "
            f"effectiveness raster: {sorted(unknown_effectiveness)}"
        )
    if len(intervention_costs) > 62 or len(intervention_effectiveness) > 62:
        raise ValueError(
            "At most 62 interventions can have a cost raster and 62 can have "
            "an effectiveness raster."
        )
    layer_bins = {
        layer_id: value_layer_bins.get(layer_id, DEFAULT_VALUE_BINS)
        for layer_id in value_layers
    }
    cost_bins = {
        intervention_id: intervention_cost_bins.get(intervention_id, DEFAULT_VALUE_BINS)
        for intervention_id in intervention_costs
    }
    effectiveness_bins = {
        intervention_id: intervention_effectiveness_bins.get(
            intervention_id, DEFAULT_VALUE_BINS
        )
        for intervention_id in intervention_effectiveness
    }
    for name, count in [
        *layer_bins.items(),
        *cost_bins.items(),
        *effectiveness_bins.items(),
        ("Risk", risk_bins),
    ]:
        if (
            isinstance(count, bool)
            or not isinstance(count, (int, np.integer))
            or not 2 <= count <= 1024
        ):
            raise ValueError(
                f"Class count for {name!r} must be an integer between 2 and 1024."
            )
    if (
        isinstance(max_strata, bool)
        or not isinstance(max_strata, (int, np.integer))
        or max_strata < 1
    ):
        raise ValueError("max_strata must be a positive integer.")
    shape = _validate_raster_shapes(
        arr,
        pixel_areas_km2,
        land_types,
        risk_values,
        exclusion_mask,
        *value_layers.values(),
        *intervention_costs.values(),
        *intervention_effectiveness.values(),
    )
    if arr.shape != shape or pixel_areas_km2.shape != shape:
        raise ValueError("ARR values and pixel areas must be two-dimensional.")
    if risk_values is not None and np.any(
        np.isfinite(risk_values) & ((risk_values < 0) | (risk_values > 1))
    ):
        raise ValueError("Risk values must be between zero and one.")
    for intervention_id, costs in intervention_costs.items():
        if np.any(np.isfinite(costs) & (costs < 0)):
            raise ValueError(
                f"Cost raster values for intervention {intervention_id!r} must be "
                "non-negative."
            )
    for intervention_id, effectiveness in intervention_effectiveness.items():
        if np.any(
            np.isfinite(effectiveness) & ((effectiveness < 0) | (effectiveness > 1))
        ):
            raise ValueError(
                f"Effectiveness raster values for intervention {intervention_id!r} "
                "must be between zero and one."
            )
    if target_cells < 1:
        raise ValueError("target_cells must be at least one.")
    if (
        isinstance(worker_threads, bool)
        or not isinstance(worker_threads, (int, np.integer))
        or not 1 <= worker_threads <= 16
    ):
        raise ValueError("worker_threads must be between 1 and 16.")
    if np.any(~np.isfinite(pixel_areas_km2)) or np.any(pixel_areas_km2 < 0):
        raise ValueError("Pixel areas must be finite and non-negative.")
    land = np.ones(shape, dtype=np.int32) if land_types is None else land_types
    valid = (arr != arr_nodata) & np.isin(arr, ARR_CLASSES)
    if land_type_nodata is not None:
        valid &= land != land_type_nodata

    eligible = valid & (pixel_areas_km2 > 0)
    excluded_area = 0.0
    if exclusion_mask is not None:
        excluded = eligible & exclusion_mask.astype(bool)
        excluded_area = float(np.sum(pixel_areas_km2[excluded]))
        eligible &= ~excluded
    value_nodata = np.zeros(shape, dtype=bool)
    for layer in value_layers.values():
        value_nodata |= eligible & ~np.isfinite(layer)
    value_nodata_area = float(np.sum(pixel_areas_km2[value_nodata]))
    eligible &= ~value_nodata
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

    empty = PlanningUnits(
        unit_ids=unit_ids,
        strata=[],
        eligible_mask=eligible,
        cell_width_pixels=cell_width,
        stratum_ids=np.full(shape, -1, dtype=np.int32),
        excluded_area_km2=excluded_area,
        value_nodata_area_km2=value_nodata_area,
        value_bins=layer_bins,
    )
    if not np.any(eligible):
        return empty

    # Integer region signatures are compact and decoded only for observed
    # strata; region membership itself was rasterized once by the caller.
    cost_ids = list(intervention_costs)
    # Bit i is set where intervention cost_ids[i] has no cost.
    cost_missing = np.zeros(shape, dtype=np.int64)
    for index, intervention_id in enumerate(cost_ids):
        cost_missing[~np.isfinite(intervention_costs[intervention_id])] |= np.int64(
            1 << index
        )
    effectiveness_ids = list(intervention_effectiveness)
    effectiveness_missing = np.zeros(shape, dtype=np.int64)
    for index, intervention_id in enumerate(effectiveness_ids):
        effectiveness_missing[
            ~np.isfinite(intervention_effectiveness[intervention_id])
        ] |= np.int64(1 << index)
    quantization_jobs = []
    if risk_values is not None:
        quantization_jobs.append(("risk", risk_values, eligible, risk_bins))
    quantization_jobs.extend(
        (("value", layer_id), layer, eligible, layer_bins[layer_id])
        for layer_id, layer in value_layers.items()
    )
    quantization_jobs.extend(
        (
            ("effectiveness", intervention_id),
            intervention_effectiveness[intervention_id],
            eligible & np.isfinite(intervention_effectiveness[intervention_id]),
            effectiveness_bins[intervention_id],
        )
        for intervention_id in effectiveness_ids
    )

    def run_quantization(job):
        key, values, mask, bins = job
        return key, quantize(values, mask, bins)[0]

    if worker_threads > 1 and len(quantization_jobs) > 1:
        with ThreadPoolExecutor(
            max_workers=min(worker_threads, len(quantization_jobs))
        ) as executor:
            quantized = dict(executor.map(run_quantization, quantization_jobs))
    else:
        quantized = dict(map(run_quantization, quantization_jobs))
    risk_codes = quantized.get("risk", np.zeros(shape, dtype=np.int64))
    value_codes = [quantized[("value", layer_id)] for layer_id in value_layers]
    effectiveness_codes = [
        quantized[("effectiveness", intervention_id)]
        for intervention_id in effectiveness_ids
    ]
    group_keys = np.stack(
        (
            unit_ids[eligible],
            arr[eligible].astype(np.int64),
            land[eligible].astype(np.int64),
            region_signature[eligible].astype(np.int64),
            risk_codes[eligible],
            cost_missing[eligible],
            effectiveness_missing[eligible],
            *(codes[eligible] for codes in effectiveness_codes),
            *(codes[eligible] for codes in value_codes),
        ),
        axis=1,
    )
    keys, group_index = np.unique(group_keys, axis=0, return_inverse=True)
    if len(keys) > max_strata:
        raise ValueError(
            f"The plan contains {len(keys):,} planning strata, exceeding the "
            f"maximum of {max_strata:,}. Reduce value-layer class counts, "
            "reduce risk classes, use a coarser planning grid, or explicitly "
            "raise Maximum planning strata if sufficient memory is available. "
            "No class counts were reduced automatically."
        )
    group_index = np.asarray(group_index).ravel()
    pixel_area = pixel_areas_km2[eligible]
    areas = np.bincount(group_index, weights=pixel_area, minlength=len(keys))

    def area_mean(raster: np.ndarray) -> np.ndarray:
        finite = np.nan_to_num(raster[eligible], nan=0.0, posinf=0.0, neginf=0.0)
        totals = np.bincount(
            group_index, weights=finite * pixel_area, minlength=len(keys)
        )
        return np.divide(totals, areas, out=np.zeros_like(totals), where=areas > 0)

    risk_means = area_mean(risk_values) if risk_values is not None else None
    cost_means = {
        intervention_id: area_mean(costs)
        for intervention_id, costs in intervention_costs.items()
    }
    effectiveness_means = {
        intervention_id: area_mean(values)
        for intervention_id, values in intervention_effectiveness.items()
    }
    effectiveness_risk_means = {
        intervention_id: area_mean(values * risk_values)
        for intervention_id, values in intervention_effectiveness.items()
        if risk_values is not None
    }
    # Stratum-level cost classes group strata for the optimizer without
    # splitting them; strata lacking an intervention's cost get code -1.
    cost_class_codes = {}
    for index, intervention_id in enumerate(cost_ids):
        available = (keys[:, 5] & (1 << index)) == 0
        cost_class_codes[intervention_id] = quantize(
            cost_means[intervention_id], available, cost_bins[intervention_id]
        )[0]
    effectiveness_class_codes = {}
    for index, intervention_id in enumerate(effectiveness_ids):
        available = (keys[:, 6] & (1 << index)) == 0
        effectiveness_class_codes[intervention_id] = quantize(
            effectiveness_means[intervention_id],
            available,
            effectiveness_bins[intervention_id],
        )[0]
    # Value totals: density per ha x 100 ha per km2 x km2.
    value_totals = {
        layer_id: np.bincount(
            group_index,
            weights=layer[eligible] * 100.0 * pixel_area,
            minlength=len(keys),
        )
        for layer_id, layer in value_layers.items()
    }
    stratum_ids = np.full(shape, -1, dtype=np.int32)
    stratum_ids[eligible] = group_index.astype(np.int32)
    signature_to_regions = {
        int(signature): tuple(
            region_id
            for index, region_id in enumerate(region_names)
            if int(signature) & (1 << index)
        )
        for signature in np.unique(keys[:, 3])
    }
    strata = []
    for idx, key in enumerate(keys):
        (
            unit_id,
            arr_class,
            land_type,
            signature,
            risk_code,
            missing,
            missing_effectiveness,
        ) = map(int, key[:7])
        has_cost = [
            intervention_id
            for index, intervention_id in enumerate(cost_ids)
            if not missing & (1 << index)
        ]
        has_effectiveness = [
            intervention_id
            for index, intervention_id in enumerate(effectiveness_ids)
            if not missing_effectiveness & (1 << index)
        ]
        strata.append(
            {
                "stratum_id": idx,
                "unit_id": unit_id,
                "arr_class": arr_class,
                "land_type": land_type,
                "area_km2": float(areas[idx]),
                "region_ids": signature_to_regions[signature],
                "risk": (
                    float(risk_means[idx])
                    if risk_means is not None and risk_code >= 0
                    else None
                ),
                "risk_code": risk_code,
                "intervention_costs": {
                    intervention_id: float(cost_means[intervention_id][idx])
                    for intervention_id in has_cost
                },
                "cost_codes": {
                    intervention_id: int(cost_class_codes[intervention_id][idx])
                    for intervention_id in has_cost
                },
                "cost_unavailable": tuple(
                    intervention_id
                    for intervention_id in cost_ids
                    if intervention_id not in has_cost
                ),
                "intervention_effectiveness": {
                    intervention_id: float(effectiveness_means[intervention_id][idx])
                    for intervention_id in has_effectiveness
                },
                "effectiveness_codes": {
                    intervention_id: int(
                        effectiveness_class_codes[intervention_id][idx]
                    )
                    for intervention_id in has_effectiveness
                },
                "effectiveness_unavailable": tuple(
                    intervention_id
                    for intervention_id in effectiveness_ids
                    if intervention_id not in has_effectiveness
                ),
                "intervention_effectiveness_risk": {
                    intervention_id: float(
                        effectiveness_risk_means[intervention_id][idx]
                    )
                    for intervention_id in has_effectiveness
                    if intervention_id in effectiveness_risk_means
                },
                "value_codes": tuple(
                    int(code) for code in key[7 + len(effectiveness_ids) :]
                ),
                "values": {
                    layer_id: float(totals[idx])
                    for layer_id, totals in value_totals.items()
                },
            }
        )
    if not math.isclose(
        sum(stratum["area_km2"] for stratum in strata),
        float(np.sum(pixel_area)),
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
    return dataclasses.replace(empty, strata=strata, stratum_ids=stratum_ids)


def _goal_label(goal: Mapping[str, Any]) -> str:
    """User-facing name of a goal row, e.g. "Target 'Forest cover'"."""
    kind = "Objective" if goal.get("direction") in OBJECTIVE_DIRECTIONS else "Target"
    return f"{kind} {goal.get('name') or goal['id']!r}"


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
    if intervention["id"] in group.get("cost_unavailable", ()):
        return False
    if intervention["id"] in group.get("effectiveness_unavailable", ()):
        return False
    land_types = intervention.get("land_types")
    return not land_types or int(group["land_type"]) in set(map(int, land_types))


def _goal_multiplier(
    group: Mapping[str, Any],
    intervention: Mapping[str, Any],
    goal: Mapping[str, Any],
) -> float:
    """Counting factor per treated km² (or per unit of value) for a goal."""
    counting = goal.get("counting", "treated_area")
    if counting == "treated_area":
        return 1.0
    intervention_id = intervention["id"]
    raster_effectiveness = float(
        (group.get("intervention_effectiveness") or {}).get(intervention_id, 1.0)
    )
    effectiveness = float(intervention.get("effectiveness", 1.0)) * raster_effectiveness
    if counting == "effective_area":
        return effectiveness
    if counting in ("net_bau", "net_improvement_vs_bau"):
        if int(group["arr_class"]) == 3:
            return effectiveness
        risk = group.get("risk")
        if risk is None:
            raise ValueError(
                f"{_goal_label(goal)} uses net-vs-BAU accounting, which requires bounded "
                "risk data."
            )
        if not 0 <= float(risk) <= 1:
            raise ValueError("Loss-risk assumptions must be between zero and one.")
        raster_effectiveness_risk = (
            group.get("intervention_effectiveness_risk") or {}
        ).get(intervention_id)
        if raster_effectiveness_risk is not None:
            return float(intervention.get("effectiveness", 1.0)) * float(
                raster_effectiveness_risk
            )
        return effectiveness * float(risk)
    raise ValueError(f"Unsupported accounting method: {counting!r}.")


def _outcome_response(
    intervention: Mapping[str, Any], outcome_id: str
) -> tuple[float, str]:
    response = (intervention.get("outcome_responses") or {}).get(outcome_id)
    if not isinstance(response, Mapping):
        return 0.0, ""
    try:
        value_per_ha = float(response["value_per_ha"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Outcome response {outcome_id!r} on intervention "
            f"{intervention.get('id')!r} needs a numeric value_per_ha."
        ) from exc
    if not math.isfinite(value_per_ha):
        raise ValueError(
            f"Outcome response {outcome_id!r} on intervention "
            f"{intervention.get('id')!r} must be finite."
        )
    if value_per_ha < 0:
        raise ValueError(
            f"Outcome response {outcome_id!r} on intervention "
            f"{intervention.get('id')!r} cannot be negative."
        )
    unit = str(response.get("unit") or "").strip()
    if not unit:
        raise ValueError(
            f"Outcome response {outcome_id!r} on intervention "
            f"{intervention.get('id')!r} needs a unit."
        )
    period = str(response.get("period") or "").strip()
    if not period:
        raise ValueError(
            f"Outcome response {outcome_id!r} on intervention "
            f"{intervention.get('id')!r} needs a reporting period."
        )
    return value_per_ha, unit


def _value_density(group: Mapping[str, Any], layer_id: Optional[str]) -> float:
    """Value per km² of a group (1 for area goals)."""
    if layer_id is None:
        return 1.0
    values = group.get("values") or {}
    if layer_id not in values:
        raise ValueError(f"Value layer {layer_id!r} is not available in the strata.")
    area = float(group["area_km2"])
    return float(values[layer_id]) / area if area > 0 else 0.0


def _group_key(group: Mapping[str, Any]) -> tuple:
    risk = group.get("risk")
    return (
        tuple(group.get("region_ids", ())),
        int(group["arr_class"]),
        int(group["land_type"]),
        group.get("risk_code", None if risk is None else float(risk)),
        tuple(sorted((group.get("cost_codes") or {}).items())),
        tuple(sorted(group.get("cost_unavailable", ()))),
        tuple(sorted((group.get("effectiveness_codes") or {}).items())),
        tuple(sorted(group.get("effectiveness_unavailable", ()))),
        tuple(group.get("value_codes", ())),
    )


def build_model(
    strata: Sequence[Mapping[str, Any]],
    interventions: Sequence[Any],
    goals: Sequence[Any],
    objective: str = "min_cost",
    budget: Optional[float] = None,
    region_areas_km2: Optional[Mapping[str, float]] = None,
    combination: str = "weighted",
    tolerance: float = DEFAULT_OBJECTIVE_TOLERANCE,
) -> OptimizationModel:
    """Build an aggregated sparse LP from planning-unit strata.

    Strata with the same scope membership, class, land type, risk bin,
    per-intervention cost classes and value bins are merged; risk, cost and
    value densities become area-weighted means, so totals over whole groups
    are exact. A variable's cost per km² is the intervention's relative cost
    times the group's mean cost multiplier for that intervention (1 without a
    cost raster). ``at_least``/``at_most`` goals become constraint rows;
    ``maximize``/``minimize`` goals become objective vectors used by
    :func:`solve_model`.
    """
    from scipy.sparse import coo_matrix

    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {', '.join(OBJECTIVES)}.")
    if combination not in COMBINATIONS:
        raise ValueError(f"combination must be one of {', '.join(COMBINATIONS)}.")
    if not 0 <= tolerance < 1:
        raise ValueError("The objective tolerance must be in [0, 1).")
    if objective == "best_progress" and (budget is None or budget < 0):
        raise ValueError("best_progress requires a non-negative budget.")
    if budget is not None and budget < 0:
        raise ValueError("The budget must be non-negative.")
    intervention_rows = [_as_mapping(row) for row in interventions]
    goal_rows = [_as_mapping(row) for row in goals]
    intervention_by_id = {row["id"]: row for row in intervention_rows}
    if len(intervention_by_id) != len(intervention_rows):
        raise ValueError("Intervention IDs must be unique.")
    goal_ids = [row["id"] for row in goal_rows]
    if len(set(goal_ids)) != len(goal_ids):
        raise ValueError("Target and objective IDs must be unique.")

    grouped: dict[tuple, dict[str, Any]] = {}
    for source_index, raw in enumerate(strata):
        group = dict(raw)
        area = float(group.get("area_km2", 0))
        if area <= 0:
            continue
        key = _group_key(group)
        if key not in grouped:
            grouped[key] = {
                **group,
                "area_km2": 0.0,
                "source_stratum_ids": [],
                "_risk_area": 0.0,
                "_cost_area": defaultdict(float),
                "_effectiveness_area": defaultdict(float),
                "_effectiveness_risk_area": defaultdict(float),
                "values": {},
            }
        record = grouped[key]
        record["area_km2"] += area
        record["source_stratum_ids"].append(group.get("stratum_id", source_index))
        if group.get("risk") is not None:
            record["_risk_area"] += float(group["risk"]) * area
        for intervention_id, cost in (group.get("intervention_costs") or {}).items():
            record["_cost_area"][intervention_id] += float(cost) * area
        for intervention_id, effectiveness in (
            group.get("intervention_effectiveness") or {}
        ).items():
            record["_effectiveness_area"][intervention_id] += (
                float(effectiveness) * area
            )
        for intervention_id, effectiveness_risk in (
            group.get("intervention_effectiveness_risk") or {}
        ).items():
            record["_effectiveness_risk_area"][intervention_id] += (
                float(effectiveness_risk) * area
            )
        for layer_id, total in (group.get("values") or {}).items():
            record["values"][layer_id] = record["values"].get(layer_id, 0.0) + float(
                total
            )
    group_records = list(grouped.values())
    for record in group_records:
        area = record["area_km2"]
        if record.get("risk") is not None:
            record["risk"] = record.pop("_risk_area") / area
        else:
            record.pop("_risk_area")
        record["intervention_costs"] = {
            intervention_id: total / area
            for intervention_id, total in record.pop("_cost_area").items()
        }
        record["intervention_effectiveness"] = {
            intervention_id: total / area
            for intervention_id, total in record.pop("_effectiveness_area").items()
        }
        record["intervention_effectiveness_risk"] = {
            intervention_id: total / area
            for intervention_id, total in record.pop("_effectiveness_risk_area").items()
        }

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
                    * float(group["intervention_costs"].get(intervention["id"], 1.0)),
                }
            )
    if not variables:
        raise ValueError("No intervention is eligible for any planning-unit stratum.")

    def can_treat(group: Mapping[str, Any], intervention_id: str) -> bool:
        intervention = intervention_by_id[intervention_id]
        return int(group["arr_class"]) in set(
            map(int, intervention.get("arr_classes", ()))
        ) and _eligible_for_intervention_group(group, intervention)

    capacities = []
    goal_definitions = []
    objective_goals = []
    for goal in goal_rows:
        if goal.get("note_only"):
            continue
        ids = set(goal.get("intervention_ids", ()))
        unknown = ids - set(intervention_by_id)
        if unknown:
            raise ValueError(
                f"{_goal_label(goal)} references unknown interventions: {unknown}"
            )
        direction = goal.get("direction", "at_least")
        if direction not in ("at_least", "at_most", *OBJECTIVE_DIRECTIONS):
            raise ValueError(f"Unsupported direction: {direction!r}.")
        layer_id = goal.get("value_layer_id") or None
        outcome_id = goal.get("outcome_id") or None
        if layer_id and outcome_id:
            raise ValueError(
                f"{_goal_label(goal)} cannot use both a value layer and an outcome."
            )
        unit = goal.get("unit", "km2")
        if outcome_id is not None:
            if unit not in ("outcome", "percent_outcome"):
                raise ValueError(f"{_goal_label(goal)} needs an outcome unit.")
            missing_responses = [
                intervention_id
                for intervention_id in ids
                if outcome_id
                not in (
                    intervention_by_id[intervention_id].get("outcome_responses") or {}
                )
            ]
            if missing_responses:
                raise ValueError(
                    f"{_goal_label(goal)} has no {outcome_id!r} response for "
                    f"interventions: {sorted(missing_responses)}."
                )
            response_units = {
                _outcome_response(intervention_by_id[intervention_id], outcome_id)[1]
                for intervention_id in ids
            }
            response_periods = {
                str(
                    (
                        intervention_by_id[intervention_id].get("outcome_responses")
                        or {}
                    )[outcome_id].get("period")
                )
                for intervention_id in ids
            }
            if not response_units:
                raise ValueError(
                    f"{_goal_label(goal)} has no intervention response for "
                    f"{outcome_id!r}."
                )
            if len(response_units) != 1 or len(response_periods) != 1:
                raise ValueError(
                    f"{_goal_label(goal)} combines outcome responses with "
                    "different units or reporting periods."
                )
            if goal.get("counting", "treated_area") != "treated_area":
                raise ValueError(
                    "Outcome responses are specified per treated hectare and "
                    "require the treated-area accounting method."
                )
            outcome_unit = next(iter(response_units))
            outcome_period = next(iter(response_periods))
        else:
            outcome_unit = None
            outcome_period = None
        if layer_id is not None and unit not in ("value", "percent_value"):
            unit = "value"
        if (
            layer_id is None
            and outcome_id is None
            and unit
            in (
                "value",
                "percent_value",
            )
        ):
            raise ValueError(f"{_goal_label(goal)} needs a value layer for {unit!r}.")
        matched_group_ids = {
            idx
            for idx, group in enumerate(group_records)
            if _eligible_for_goal(group, goal)
            and any(can_treat(group, intervention_id) for intervention_id in ids)
        }
        if not matched_group_ids and (
            layer_id is not None
            or outcome_id is not None
            or direction in OBJECTIVE_DIRECTIONS
        ):
            raise ValueError(
                f"{_goal_label(goal)} has no eligible area left "
                "after exclusions and value-layer nodata."
            )
        coefficients: dict[int, float] = {}
        multipliers: dict[int, float] = {}
        for variable_index, variable in enumerate(variables):
            if variable["intervention_id"] not in ids:
                continue
            group_index = variable["group_index"]
            if group_index not in matched_group_ids:
                continue
            group = group_records[group_index]
            multiplier = _goal_multiplier(
                group, intervention_by_id[variable["intervention_id"]], goal
            )
            multipliers[variable_index] = multiplier
            if outcome_id is not None:
                response_per_ha, _response_unit = _outcome_response(
                    intervention_by_id[variable["intervention_id"]], outcome_id
                )
                density = response_per_ha * 100.0
            else:
                density = _value_density(group, layer_id)
            coefficients[variable_index] = multiplier * density
        measure = {
            "_value_layer_id": layer_id,
            "_outcome_id": outcome_id,
            "_outcome_unit": outcome_unit,
            "_outcome_period": outcome_period,
            "_matched_group_indices": matched_group_ids,
            "_coefficients": coefficients,
            "_multipliers": multipliers,
        }
        if direction in OBJECTIVE_DIRECTIONS:
            sign = 1.0 if direction == "maximize" else -1.0
            benefit = np.zeros(len(variables), dtype=np.float64)
            for variable_index, coefficient in coefficients.items():
                benefit[variable_index] = sign * coefficient
            objective_goals.append(
                {
                    **goal,
                    **measure,
                    "_sign": sign,
                    "_weight": float(goal.get("weight", 1.0) or 1.0),
                    "_benefit": benefit,
                }
            )
            continue

        reference_area = sum(
            group_records[idx]["area_km2"] for idx in matched_group_ids
        )
        denominator_area = None
        denominator_value = None
        if goal.get("amount") is None:
            raise ValueError(f"{_goal_label(goal)} needs an amount.")
        amount = float(goal["amount"])
        if unit == "ha":
            target = amount / 100.0
        elif unit == "km2":
            target = amount
        elif unit == "percent_eligible":
            denominator_area = reference_area
            target = amount / 100.0 * reference_area
        elif unit == "percent_region":
            scope_id = goal.get("_scope_id")
            region_areas = region_areas_km2 or {}
            denominator_area = float(
                region_areas.get("national", reference_area)
                if scope_id is None
                else region_areas.get(scope_id, reference_area)
            )
            target = amount / 100.0 * denominator_area
        elif unit == "outcome":
            target = amount
        elif unit == "percent_outcome":
            outcome_capacity = 0.0
            for idx in matched_group_ids:
                group = group_records[idx]
                best = 0.0
                for intervention_id in ids:
                    if not can_treat(group, intervention_id):
                        continue
                    response_per_ha, _response_unit = _outcome_response(
                        intervention_by_id[intervention_id], outcome_id
                    )
                    candidate = (
                        _goal_multiplier(
                            group, intervention_by_id[intervention_id], goal
                        )
                        * response_per_ha
                        * 100.0
                    )
                    best = max(best, candidate)
                outcome_capacity += group["area_km2"] * best
            denominator_value = outcome_capacity
            if outcome_capacity <= 0:
                raise ValueError(
                    f"{_goal_label(goal)} has no positive response "
                    "capacity for its selected interventions."
                )
            target = amount / 100.0 * outcome_capacity
        elif unit == "custom":
            ha_per_unit = goal.get("hectares_per_unit")
            if ha_per_unit is None or ha_per_unit < 0:
                raise ValueError(f"{_goal_label(goal)} needs hectares_per_unit.")
            target = amount * float(ha_per_unit) / 100.0
        elif unit == "value":
            target = amount
        elif unit == "percent_value":
            denominator_value = sum(
                float(group_records[idx]["values"].get(layer_id, 0.0))
                for idx in matched_group_ids
            )
            target = amount / 100.0 * denominator_value
        else:
            raise ValueError(f"Unsupported unit: {unit!r}.")
        capacity = 0.0
        for idx in matched_group_ids:
            group = group_records[idx]
            best = 0.0
            for intervention_id in ids:
                if can_treat(group, intervention_id):
                    if outcome_id is not None:
                        response_per_ha, _response_unit = _outcome_response(
                            intervention_by_id[intervention_id], outcome_id
                        )
                        density = response_per_ha * 100.0
                    else:
                        density = _value_density(group, layer_id)
                    best = max(
                        best,
                        _goal_multiplier(
                            group, intervention_by_id[intervention_id], goal
                        )
                        * density,
                    )
            capacity += group["area_km2"] * best
        capacities.append(
            {
                "goal_id": goal["id"],
                "measure": (
                    "outcome"
                    if outcome_id is not None
                    else "area"
                    if layer_id is None
                    else "value"
                ),
                "value_layer_id": layer_id,
                "outcome_id": outcome_id,
                "unit": outcome_unit,
                "period": outcome_period,
                "denominator_area_km2": denominator_area,
                "denominator_value": denominator_value,
                "target": target,
                "capacity": capacity,
                "gap": max(0.0, target - capacity) if direction == "at_least" else 0.0,
                "feasible_by_capacity": direction != "at_least"
                or target <= capacity + 1e-9,
            }
        )
        goal_definitions.append(
            {
                **goal,
                **measure,
                "_target": target,
                "_denominator_area_km2": denominator_area,
                "_denominator_value": denominator_value,
            }
        )

    if objective == "max_benefit" and not objective_goals:
        raise ValueError(
            "Most benefit needs at least one objective that maximizes or minimizes."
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
        at_least = goal.get("direction", "at_least") == "at_least"
        sign = -1.0 if at_least else 1.0
        for variable_index, coefficient in goal["_coefficients"].items():
            if coefficient:
                row_indices.append(row)
                col_indices.append(variable_index)
                values.append(sign * coefficient)
        if at_least:
            slack_idx = shortfall_indices.get(goal_id)
            if slack_idx is not None:
                row_indices.append(row)
                col_indices.append(slack_idx)
                values.append(-1.0)
            rhs_values.append(-float(goal["_target"]))
        else:
            rhs_values.append(float(goal["_target"]))
        goal_constraint_rows[goal_id] = {
            "row": row,
            "coefficients": goal["_coefficients"],
            **goal,
        }
        row += 1

    warnings = []
    if budget is not None and objective in ("best_progress", "max_benefit"):
        row_indices.extend([row] * len(variables))
        col_indices.extend(range(len(variables)))
        values.extend(float(variable["cost"]) for variable in variables)
        rhs_values.append(float(budget))
        row += 1
    if objective == "max_benefit" and budget is None:
        capped = any(
            goal.get("direction") == "at_most" and goal["_value_layer_id"] is None
            for goal in goal_definitions
        )
        if not capped:
            warnings.append(
                "Maximize benefit has no budget and no at-most area target, so "
                "every location that adds benefit is treated."
            )

    matrix = coo_matrix(
        (values, (row_indices, col_indices)), shape=(row, n_x), dtype=np.float64
    ).tocsr()
    rhs = np.asarray(rhs_values, dtype=np.float64)
    if matrix.shape[0] != len(rhs):
        raise RuntimeError("LP constraint matrix and right-hand side are inconsistent.")
    costs = np.zeros(n_x, dtype=np.float64)
    for idx, variable in enumerate(variables):
        costs[idx] = variable["cost"]
    for goal in objective_goals:
        goal["_benefit"] = np.concatenate(
            (goal["_benefit"], np.zeros(n_x - len(variables)))
        )
    bounds = [(0.0, group_records[v["group_index"]]["area_km2"]) for v in variables]
    bounds.extend((0.0, None) for _ in shortfall_indices)
    goal_constraint_rows["_capacities"] = capacities
    return OptimizationModel(
        matrix=matrix,
        rhs=rhs,
        bounds=bounds,
        cost=costs,
        variable_records=variables,
        group_records=group_records,
        goal_records=goal_definitions,
        goal_rows=goal_constraint_rows,
        shortfall_indices=shortfall_indices,
        budget=budget,
        objective=objective,
        objective_goals=objective_goals,
        combination=combination,
        tolerance=float(tolerance),
        warnings=warnings,
    )


def _shortfall_weights(model: OptimizationModel) -> np.ndarray:
    """Best-progress stage-1 weights: 1/T_g on each goal's shortfall variable."""
    weights = np.zeros_like(model.cost)
    if model.objective == "best_progress":
        for goal in model.goal_records:
            slack_index = model.shortfall_indices.get(goal["id"])
            if slack_index is not None:
                weights[slack_index] = 1.0 / max(float(goal["_target"]), 1e-12)
    return weights


def _solve_lp(
    objective: np.ndarray,
    matrix: Any,
    rhs: np.ndarray,
    bounds: Sequence[Tuple[float, Optional[float]]],
    backend: str,
    time_limit: Optional[float],
    threads: int,
    killed_callback=None,
) -> Tuple[str, str, Optional[np.ndarray]]:
    """Minimize ``objective`` subject to ``matrix @ x <= rhs``; (status, message, x)."""
    if backend == "scipy":
        from scipy.optimize import linprog

        result = linprog(
            objective,
            A_ub=matrix,
            b_ub=rhs,
            bounds=bounds,
            method="highs",
            options={"time_limit": time_limit} if time_limit is not None else None,
        )
        if result.success:
            return "optimal", str(result.message), np.asarray(result.x, dtype=float)
        status = {
            1: "time_limit",
            2: "infeasible",
            3: "unbounded",
            4: "solver_error",
        }.get(int(result.status), "solver_error")
        return status, str(result.message), None

    import highspy
    from scipy.sparse import csr_matrix

    started = time.monotonic()
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    for option, value in (("parallel", "on"), ("threads", int(threads))):
        if highs.setOptionValue(option, value) != highspy.HighsStatus.kOk:
            raise RuntimeError(f"HiGHS rejected the {option} setting.")
    lp = highspy.HighsLp()
    lp.num_col_ = len(objective)
    lp.num_row_ = matrix.shape[0]
    lp.col_cost_ = np.asarray(objective, dtype=np.float64)
    lp.col_lower_ = np.asarray([bound[0] for bound in bounds], dtype=np.float64)
    lp.col_upper_ = np.asarray(
        [highspy.kHighsInf if bound[1] is None else bound[1] for bound in bounds],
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

    def interrupt_on_cancel(event, callback_message, output, input_data, user_data):
        if killed_callback and killed_callback():
            user_data.cancelSolve()

    if killed_callback:
        highs.setCallback(interrupt_on_cancel, highs)
        highs.enableCallbacks()
    if time_limit is not None:
        remaining = max(0.0, float(time_limit) - (time.monotonic() - started))
        if remaining <= 0:
            return "time_limit", "The LP model setup exceeded its time budget.", None
        if highs.setOptionValue("time_limit", remaining) != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS rejected the LP time limit.")
    highs.run()
    model_status = highs.getModelStatus()
    solution_data = highs.getSolution()
    message = highs.modelStatusToString(model_status)
    if model_status == highspy.HighsModelStatus.kOptimal:
        if not solution_data.value_valid:
            raise RuntimeError("The solver reported success without a solution.")
        return "optimal", message, np.asarray(solution_data.col_value, dtype=float)
    if model_status == highspy.HighsModelStatus.kInfeasible:
        return "infeasible", message, None
    if model_status == highspy.HighsModelStatus.kUnbounded:
        return "unbounded", message, None
    if model_status in (
        highspy.HighsModelStatus.kTimeLimit,
        highspy.HighsModelStatus.kIterationLimit,
    ):
        return (
            "feasible_limit" if solution_data.value_valid else "time_limit",
            message,
            None,
        )
    if model_status in (
        highspy.HighsModelStatus.kInterrupt,
        highspy.HighsModelStatus.kHighsInterrupt,
    ):
        return "cancelled", message, None
    return "solver_error", message, None


STAGE_ORDER = {
    "min_cost": ("cost", "benefit"),
    "max_benefit": ("benefit", "cost"),
    "best_progress": ("shortfall", "benefit", "cost"),
}


def _potential(model: OptimizationModel, vector: np.ndarray) -> float:
    """Largest absolute value a vector could reach if every variable were full."""
    upper = np.asarray(
        [0.0 if bound[1] is None else bound[1] for bound in model.bounds]
    )
    return float(np.sum(np.abs(vector) * upper))


def solve_model(
    model: OptimizationModel,
    backend: str = "scipy",
    time_limit: Optional[float] = 600,
    threads: int = 0,
    killed_callback=None,
    progress_callback=None,
) -> OptimizationResult:
    """Solve the LP lexicographically, holding each stage near its optimum.

    Stage order depends on the plan objective: ``min_cost`` minimizes cost and
    then maximizes benefit; ``max_benefit`` maximizes benefit and then minimizes
    cost; ``best_progress`` minimizes the weighted target shortfall within the
    budget, then maximizes benefit, then minimizes cost. Benefit comes from
    maximize/minimize goals. With ``weighted`` combination it is the sum of each
    goal's weight times its value divided by its best achievable value (solved
    separately on the same constraints); with ``ordered`` combination each goal
    is its own stage in goal order. Each stage is held to within 1e-9 (relative)
    of its optimum, except that earlier goals of an ordered plan may slip by the
    model tolerance so that later goals can improve.
    """
    from scipy.sparse import csr_matrix, vstack

    if backend not in ("scipy", "highspy"):
        raise ValueError(f"Unknown optimization backend: {backend!r}.")
    if threads < 0:
        raise ValueError("threads must be zero (automatic) or a positive integer.")
    start = time.monotonic()
    deadline = start + time_limit if time_limit is not None else None
    x_count = len(model.variable_records)
    objective_goals = model.objective_goals
    kinds = [
        kind
        for kind in STAGE_ORDER[model.objective]
        if kind != "benefit" or objective_goals
    ]
    weighted = model.combination == "weighted"
    benefit_solves = (
        (len(objective_goals) + (1 if len(objective_goals) > 1 else 0))
        if weighted
        else len(objective_goals)
    )
    total_solves = len(kinds) - ("benefit" in kinds) + benefit_solves
    solves_done = [0]
    matrix = model.matrix
    rhs = model.rhs
    solution: Optional[np.ndarray] = None
    stages: list[dict[str, Any]] = []
    info = [
        {
            "id": goal["id"],
            "name": goal.get("name", goal["id"]),
            "direction": goal.get("direction"),
            "value_layer_id": goal["_value_layer_id"],
            "outcome_id": goal.get("_outcome_id"),
            "unit": goal.get("_outcome_unit"),
            "period": goal.get("_outcome_period"),
            "weight": goal["_weight"],
            "best": None,
            "scale": None,
        }
        for goal in objective_goals
    ]

    def failure(status: str, message: str) -> OptimizationResult:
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

    def run(vector: np.ndarray) -> Tuple[str, str, Optional[np.ndarray]]:
        if killed_callback and killed_callback():
            return "cancelled", "Optimization cancelled between solver stages.", None
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            return "time_limit", "The shared optimization deadline expired.", None
        outcome = _solve_lp(
            vector,
            matrix,
            rhs,
            model.bounds,
            backend,
            remaining,
            threads,
            killed_callback,
        )
        solves_done[0] += 1
        if progress_callback:
            progress_callback(100.0 * solves_done[0] / max(total_solves, 1))
        return outcome

    def lock(vector: np.ndarray, optimum: float, relative: float) -> None:
        nonlocal matrix, rhs
        matrix = vstack((matrix, csr_matrix(vector.reshape(1, -1))), format="csr")
        rhs = np.append(rhs, optimum + max(1e-9, abs(optimum) * relative))

    for kind in kinds:
        if kind in ("shortfall", "cost"):
            vector = _shortfall_weights(model) if kind == "shortfall" else model.cost
            status, message, stage_solution = run(vector)
            if stage_solution is None:
                return failure(status, message)
            solution = stage_solution
            optimum = float(vector @ solution)
            lock(vector, optimum, 1e-9)
            stages.append({"kind": kind, "name": kind, "vector": vector})
            continue
        if not weighted:
            for index, goal in enumerate(objective_goals):
                vector = -goal["_benefit"]
                status, message, stage_solution = run(vector)
                if stage_solution is None:
                    return failure(status, message)
                solution = stage_solution
                optimum = float(vector @ solution)
                info[index]["best"] = -optimum
                info[index]["scale"] = (
                    abs(optimum) or _potential(model, goal["_benefit"]) or 1.0
                )
                # Only earlier goals may slip, so that later goals can improve.
                last = index == len(objective_goals) - 1
                lock(vector, optimum, 1e-9 if last else model.tolerance)
                stages.append(
                    {
                        "kind": "benefit",
                        "name": goal["id"],
                        "vector": vector,
                        "tradeable": index == len(objective_goals) - 1,
                    }
                )
            continue
        # Each goal's best value on the same constraints normalizes its weight.
        # A single goal needs no separate solve: its stage optimum is its best.
        if len(objective_goals) > 1:
            for index, goal in enumerate(objective_goals):
                status, message, stage_solution = run(-goal["_benefit"])
                if stage_solution is None:
                    return failure(status, message)
                info[index]["best"] = float(goal["_benefit"] @ stage_solution)
        combined = np.zeros_like(model.cost)
        for index, goal in enumerate(objective_goals):
            best = info[index]["best"]
            scale = abs(best) if best is not None and abs(best) > 1e-12 else 0.0
            scale = scale or _potential(model, goal["_benefit"]) or 1.0
            info[index]["scale"] = scale
            combined += goal["_weight"] / scale * goal["_benefit"]
        vector = -combined
        status, message, stage_solution = run(vector)
        if stage_solution is None:
            return failure(status, message)
        solution = stage_solution
        optimum = float(vector @ solution)
        if len(objective_goals) == 1:
            goal = objective_goals[0]
            info[0]["best"] = float(goal["_benefit"] @ solution)
            scale = abs(info[0]["best"]) or _potential(model, goal["_benefit"]) or 1.0
            # Rescale the single objective so the benefit reads as a share of best.
            vector = vector * info[0]["scale"] / scale
            optimum = optimum * info[0]["scale"] / scale
            info[0]["scale"] = scale
        lock(vector, optimum, 1e-9)
        stages.append(
            {"kind": "benefit", "name": "weighted", "vector": vector, "tradeable": True}
        )

    if solution is None:
        raise RuntimeError("The optimizer did not execute a solver stage.")
    for stage in stages:
        stage["value"] = float(stage["vector"] @ solution)
    cost = float(np.dot(model.cost[:x_count], solution[:x_count]))
    weighted_shortfall = (
        float(np.dot(_shortfall_weights(model), solution))
        if model.objective == "best_progress"
        else 0.0
    )
    objectives = []
    benefit = 0.0 if objective_goals and weighted else None
    for index, goal in enumerate(objective_goals):
        signed = float(goal["_benefit"] @ solution)
        best = info[index]["best"]
        if benefit is not None:
            benefit += goal["_weight"] * signed / info[index]["scale"]
        objectives.append(
            {
                **info[index],
                "value": goal["_sign"] * signed,
                "best": None if best is None else goal["_sign"] * best,
                "share_of_best": (signed / best)
                if best and abs(best) > 1e-12
                else None,
            }
        )
    goal_results = []
    for goal in model.goal_records:
        achieved = sum(
            solution[idx] * coefficient
            for idx, coefficient in goal["_coefficients"].items()
        )
        target = float(goal["_target"])
        slack = (
            float(solution[model.shortfall_indices[goal["id"]]])
            if goal["id"] in model.shortfall_indices
            else 0.0
        )
        goal_results.append(
            {
                "id": goal["id"],
                "name": goal.get("name", goal["id"]),
                "measure": (
                    "outcome"
                    if goal.get("_outcome_id")
                    else "area"
                    if goal["_value_layer_id"] is None
                    else "value"
                ),
                "value_layer_id": goal["_value_layer_id"],
                "outcome_id": goal.get("_outcome_id"),
                "unit": goal.get("_outcome_unit"),
                "period": goal.get("_outcome_period"),
                "denominator_area_km2": goal.get("_denominator_area_km2"),
                "denominator_value": goal.get("_denominator_value"),
                "counting": goal.get("counting", "treated_area"),
                "target": target,
                "achieved": float(achieved),
                "shortfall": max(slack, max(0.0, target - achieved))
                if goal.get("direction", "at_least") == "at_least"
                else 0.0,
                "direction": goal.get("direction", "at_least"),
            }
        )
    return OptimizationResult(
        status="optimal",
        message="Optimal solution found.",
        objective_cost=cost,
        weighted_shortfall=weighted_shortfall,
        benefit=benefit,
        variable_values=solution,
        goals=goal_results,
        capacities=model.goal_rows.get("_capacities", []),
        elapsed_seconds=time.monotonic() - start,
        solver=backend,
        objectives=objectives,
        stages=stages,
    )


ADJACENCY_MODES = ("same_intervention", "any_intervention")
# The compactness MILP gains little after a few minutes at national scale (about 0.3%
# boundary from 120 s to 600 s for a Colombia-sized run), so it stops at whichever of
# these comes first.
DEFAULT_COMPACTNESS_TIME_LIMIT = 180
DEFAULT_COMPACTNESS_MIP_GAP = 0.02
DEFAULT_COMPACTNESS_STRENGTH = 1.0
# HiGHS presolve can exceed the solver time limit on large models. Each
# candidate adds several columns and constraints before adjacency is counted.
DEFAULT_COMPACTNESS_MAX_CANDIDATES = 100_000


def compactness_skipped_warning(compactness_report: Mapping[str, Any]) -> str:
    """Plain-language warning shown when the exact compactness solve is not used."""
    reason = str(compactness_report.get("reason") or "").strip()
    return " ".join(
        part
        for part in (
            "Exact compactness solve skipped.",
            reason,
            (
                "Intervention areas were grouped with a faster approximate method "
                "instead, so they may be more scattered than an exact solve would "
                "produce. Hard constraints remain in force; any target shortfall "
                "is reported."
            ),
        )
        if part
    )


def _write_reserve_seconds(time_limit: float) -> float:
    """Part of the run-time limit kept back for writing rasters after solving."""
    return min(60.0, 0.1 * float(time_limit))


def _adaptive_spatial_candidate_pairs(
    greedy: Mapping[tuple[int, int], float],
    variable_records: Sequence[Mapping[str, Any]],
    group_records: Sequence[Mapping[str, Any]],
    adjacency: "StratumAdjacency",
    n_strata: int,
    max_candidates: int,
    radius: int,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Build a bounded candidate set around the incumbent's spatial footprint."""
    if radius not in (1, 2):
        raise ValueError("Adaptive compactness radius must be one or two.")
    pairs = set(greedy)
    if len(pairs) > max_candidates:
        return [], {
            "candidate_scope": "incumbent_exceeds_limit",
            "candidate_radius": 0,
            "incumbent_candidates": len(pairs),
            "candidate_limit": max_candidates,
        }

    stratum_group = np.full(n_strata, -1, dtype=np.int32)
    for group_index, group in enumerate(group_records):
        stratum_ids = np.asarray(group["source_stratum_ids"], dtype=np.int32)
        stratum_group[stratum_ids] = group_index
    variables_by_group: dict[int, list[int]] = defaultdict(list)
    for variable_index, variable in enumerate(variable_records):
        variables_by_group[int(variable["group_index"])].append(variable_index)

    visited = np.zeros(n_strata, dtype=bool)
    frontier = np.zeros(n_strata, dtype=bool)
    seed_strata = np.fromiter(
        {int(stratum_id) for stratum_id, _ in pairs},
        dtype=np.int32,
    )
    visited[seed_strata] = True
    frontier[seed_strata] = True
    expanded_rings = 0
    candidate_limit_reached = False

    for _ in range(radius):
        touches_a = frontier[adjacency.pair_a]
        touches_b = frontier[adjacency.pair_b]
        neighbors_a = touches_b & ~visited[adjacency.pair_a]
        neighbors_b = touches_a & ~visited[adjacency.pair_b]
        neighbor_ids = np.concatenate(
            (adjacency.pair_a[neighbors_a], adjacency.pair_b[neighbors_b])
        )
        neighbor_weights = np.concatenate(
            (adjacency.shared_km[neighbors_a], adjacency.shared_km[neighbors_b])
        )
        if not neighbor_ids.size:
            break
        edge_score = np.bincount(
            neighbor_ids, weights=neighbor_weights, minlength=n_strata
        )
        next_ids = np.flatnonzero((edge_score > 0) & ~visited)
        visited[next_ids] = True
        frontier[:] = False
        frontier[next_ids] = True
        expanded_rings += 1

        # Prefer cells with more shared boundary to the previous ring. This
        # spreads the bounded search over the active spatial frontier rather
        # than favoring low-index raster cells.
        ordered_ids = next_ids[np.lexsort((next_ids, -edge_score[next_ids]))]
        for stratum_id in ordered_ids:
            group_index = int(stratum_group[stratum_id])
            candidate_variables = variables_by_group.get(group_index, ())
            if len(pairs) + len(candidate_variables) > max_candidates:
                candidate_limit_reached = True
                continue
            pairs.update(
                (stratum_id, variable_index) for variable_index in candidate_variables
            )
        if len(pairs) >= max_candidates:
            candidate_limit_reached = True
            break

    return sorted(pairs), {
        "candidate_scope": "incumbent_neighborhood",
        "candidate_radius": expanded_rings,
        "incumbent_candidates": len(greedy),
        "candidate_limit": max_candidates,
        "candidate_limit_reached": candidate_limit_reached,
    }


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
    pixel_index: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None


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
    action_pair_weights: Optional[Mapping[str, Mapping[str, float]]] = None,
) -> float:
    """Boundary length implied by a stratum allocation, as the MILP measures it."""
    selected: dict[str, set[int]] = defaultdict(set)
    for (stratum_id, variable_index), area in allocation.items():
        if area > _AREA_TOL:
            key = variable_records[variable_index]["intervention_id"]
            selected[key].add(int(stratum_id))
    total = 0.0
    if action_pair_weights is not None:
        masks = {}
        for action_id, strata in selected.items():
            mask = np.zeros(adjacency.n_strata, dtype=bool)
            mask[list(strata)] = True
            masks[action_id] = mask
            total += float(np.sum(perimeter[mask]))
        for action_a, mask_a in masks.items():
            for action_b, mask_b in masks.items():
                weight = float(action_pair_weights[action_a][action_b])
                if weight == 0:
                    continue
                both = mask_a[adjacency.pair_a] & mask_b[adjacency.pair_b]
                total -= 2.0 * weight * float(np.sum(adjacency.shared_km[both]))
        return total

    if adjacency_mode == "any_intervention":
        selected = {"": set().union(*selected.values())} if selected else {}
    for strata in selected.values():
        mask = np.zeros(adjacency.n_strata, dtype=bool)
        mask[list(strata)] = True
        total += float(np.sum(perimeter[mask]))
        if adjacency.pair_a.size:
            both = mask[adjacency.pair_a] & mask[adjacency.pair_b]
            total -= 2.0 * float(np.sum(adjacency.shared_km[both]))
    return total


def _normalize_action_pair_weights(
    weights: Optional[Mapping[str, Mapping[str, Any]]],
    intervention_ids: Sequence[str],
) -> Optional[dict[str, dict[str, float]]]:
    if weights is None:
        return None
    if not isinstance(weights, Mapping) or any(
        not isinstance(row, Mapping) for row in weights.values()
    ):
        raise ValueError("Action-pair weights must be a mapping of mappings.")
    known_ids = set(intervention_ids)
    if set(weights) - known_ids:
        raise ValueError("Action-pair weights contain an unknown intervention ID.")
    normalized: dict[str, dict[str, float]] = {}
    for action_a in intervention_ids:
        row = weights.get(action_a, {})
        if set(row) - known_ids:
            raise ValueError("Action-pair weights contain an unknown intervention ID.")
        normalized[action_a] = {}
        for action_b in intervention_ids:
            value = row.get(action_b, 1.0 if action_a == action_b else 0.0)
            if isinstance(value, bool):
                raise ValueError("Action-pair weights must be numeric.")
            try:
                weight = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError("Action-pair weights must be numeric.") from exc
            if not math.isfinite(weight) or not -1.0 <= weight <= 1.0:
                raise ValueError("Action-pair weights must be between -1 and 1.")
            normalized[action_a][action_b] = weight
    for action_a in intervention_ids:
        for action_b in intervention_ids:
            if not math.isclose(
                normalized[action_a][action_b],
                normalized[action_b][action_a],
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("Action-pair weights must be symmetric.")
    return normalized


RankingKey = list[
    Tuple[Optional[str], float, dict[tuple[int, str], float], Optional[str]]
]


def _ranking_keys(
    model: OptimizationModel, result: Optional[OptimizationResult]
) -> list[RankingKey]:
    """Keys that rank strata and pixels by benefit, most important first.

    Each key is a list of ``(value_layer_id, factor, multiplier by (group,
    intervention), counting mode)`` terms; a location's key value is the sum over terms of
    factor x multiplier x value density (1 for area goals). Effective-area and
    net-BAU constraints provide secondary keys for pixel-level tie-breaking.
    """
    ranking = []
    scales = {
        row["id"]: float(row.get("scale") or 1.0)
        for row in (result.objectives if result is not None else [])
    }
    for goal in model.objective_goals:
        by_pair = {
            (
                int(model.variable_records[v]["group_index"]),
                model.variable_records[v]["intervention_id"],
            ): float(multiplier)
            for v, multiplier in goal["_multipliers"].items()
        }
        if model.combination == "weighted":
            factor = goal["_sign"] * goal["_weight"] / scales.get(goal["id"], 1.0)
        else:
            factor = goal["_sign"]
        ranking.append(
            [(goal["_value_layer_id"], factor, by_pair, goal.get("counting"))]
        )
    if model.combination == "weighted":
        ranking = [[term for terms in ranking for term in terms]] if ranking else []
    for goal in model.goal_records:
        if goal.get("counting") not in (
            "effective_area",
            "net_bau",
            "net_improvement_vs_bau",
        ):
            continue
        by_pair = {
            (
                int(model.variable_records[v]["group_index"]),
                model.variable_records[v]["intervention_id"],
            ): float(multiplier)
            for v, multiplier in goal["_multipliers"].items()
        }
        ranking.append([(goal["_value_layer_id"], 1.0, by_pair, goal.get("counting"))])
    return ranking


def _stratum_rank(
    ranking: Sequence[RankingKey],
    stratum: Mapping[str, Any],
    pair: tuple[int, str],
) -> tuple[float, ...]:
    area = float(stratum["area_km2"])
    keys = []
    for key in ranking:
        total = 0.0
        for layer_id, factor, by_pair, _counting in key:
            multiplier = by_pair.get(pair)
            if not multiplier:
                continue
            density = (
                1.0
                if layer_id is None
                else float((stratum.get("values") or {}).get(layer_id, 0.0)) / area
                if area > 0
                else 0.0
            )
            total += factor * multiplier * density
        keys.append(total)
    return tuple(keys)


def _disaggregate_by_tie_rule(
    model: OptimizationModel,
    variable_values: np.ndarray,
    strata: Sequence[Mapping[str, Any]],
    ranking: Optional[Sequence[RankingKey]] = None,
) -> dict[tuple[int, str], float]:
    """Split group totals to strata by benefit density, then unit ID."""
    stratum_by_id = {int(row["stratum_id"]): row for row in strata}
    used: dict[int, float] = defaultdict(float)
    demands: dict[tuple[int, str], float] = defaultdict(float)
    ranking = list(ranking or ())
    for variable_index, variable in enumerate(model.variable_records):
        area = max(0.0, float(variable_values[variable_index]))
        if area <= 0:
            continue
        group = model.group_records[variable["group_index"]]
        pair = (int(variable["group_index"]), variable["intervention_id"])
        source_strata = sorted(
            (
                stratum_by_id[int(stratum_id)]
                for stratum_id in group["source_stratum_ids"]
                if int(stratum_id) in stratum_by_id
            ),
            key=lambda row: (
                *(-value for value in _stratum_rank(ranking, row, pair)),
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
    timings: Optional[dict[str, float]] = None,
) -> Tuple[str, Optional[np.ndarray], Optional[float]]:
    """Solve a MILP with HiGHS; returns (status, solution, relative gap).

    HiGHS reports "optimal" once the relative gap is within ``mip_rel_gap``.
    """
    started = time.monotonic()
    diagnostics = timings if timings is not None else {}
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
        diagnostics["solver_seconds"] = time.monotonic() - started
        solution = None if result.x is None else np.asarray(result.x, dtype=float)
        status = {0: "optimal", 1: "time_limit", 2: "infeasible", 3: "unbounded"}.get(
            int(result.status), "solver_error"
        )
        if status == "time_limit" and solution is not None:
            status = "feasible_limit"
        return status, solution, getattr(result, "mip_gap", None)

    import highspy
    from scipy.sparse import csr_matrix

    setup_started = time.monotonic()
    highs = highspy.Highs()
    highs.setOptionValue("output_flag", False)
    highs.setOptionValue("parallel", "on")
    highs.setOptionValue("threads", int(threads))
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
        warm_start_started = time.monotonic()
        start = highspy.HighsSolution()
        start.col_value = list(map(float, warm_start))
        start.value_valid = True
        highs.setSolution(start)
        diagnostics["warm_start_seconds"] = time.monotonic() - warm_start_started
    if killed_callback:

        def interrupt_on_cancel(event, callback_message, output, input_data, user):
            if killed_callback():
                user.cancelSolve()

        highs.setCallback(interrupt_on_cancel, highs)
        highs.enableCallbacks()
    diagnostics["model_setup_seconds"] = (
        time.monotonic() - setup_started - diagnostics.get("warm_start_seconds", 0.0)
    )
    run_started = time.monotonic()
    if time_limit is not None:
        remaining = max(0.0, float(time_limit) - (run_started - started))
        if remaining <= 0:
            diagnostics["solver_seconds"] = 0.0
            diagnostics["total_seconds"] = time.monotonic() - started
            return "time_limit", None, None
        if highs.setOptionValue("time_limit", remaining) != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS rejected the compactness time limit.")
    highs.run()
    diagnostics["solver_seconds"] = time.monotonic() - run_started
    model_status = highs.getModelStatus()
    extraction_started = time.monotonic()
    solution_data = highs.getSolution()
    solution = (
        np.asarray(solution_data.col_value, dtype=float)
        if solution_data.value_valid
        else None
    )
    gap = float(highs.getInfo().mip_gap) if solution is not None else None
    diagnostics["solution_extraction_seconds"] = time.monotonic() - extraction_started
    diagnostics["total_seconds"] = time.monotonic() - started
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
    balance: str = "auto",
    max_loss_percent: float = 10.0,
    strength: Optional[float] = None,
    adjacency_mode: str = "same_intervention",
    outer_edge_factor: float = 1.0,
    max_candidates: int = DEFAULT_COMPACTNESS_MAX_CANDIDATES,
    backend: str = "scipy",
    time_limit: Optional[float] = None,
    threads: int = 0,
    killed_callback=None,
    adjacency: Optional[StratumAdjacency] = None,
    mode: str = "balanced",
    action_pair_weights: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> CompactnessResult:
    """Choose which strata receive the LP's treated area so patches are compact.

    Target shortfall and hard constraints stay fixed. A normalized loss on the
    primary objective is traded against boundary length, with a maximum-loss cap.
    A greedy region-growing allocation and the tie-rule allocation provide a
    fallback and warm start. The MILP stops at ``time_limit`` or its fixed gap.
    The report uses ``None`` for unavailable or non-finite relative gaps.
    """
    from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

    if balance not in ("auto", "efficient", "compact"):
        raise ValueError(f"Unsupported compactness balance: {balance!r}.")
    if mode not in ("fast", "balanced", "thorough", "full"):
        raise ValueError(f"Unsupported compactness mode: {mode!r}.")
    if adjacency_mode not in ADJACENCY_MODES:
        raise ValueError(f"Unsupported compactness adjacency: {adjacency_mode!r}.")
    if not 0 <= outer_edge_factor <= 1:
        raise ValueError("outer_edge_factor must be between zero and one.")
    if not 0 <= max_loss_percent <= 50:
        raise ValueError(
            "compactness maximum loss must be between zero and 50 percent."
        )
    if strength is not None and (not math.isfinite(strength) or strength < 0):
        raise ValueError("compactness strength must be non-negative.")
    if not math.isfinite(max_loss_percent):
        raise ValueError("compactness maximum loss must be finite.")
    if result.status != "optimal":
        raise ValueError("Compactness requires an optimal LP solution.")
    if planning_units.stratum_ids is None:
        raise ValueError("Planning units do not include a stratum-ID raster.")
    started = time.monotonic()
    timing_seconds: dict[str, float] = {}
    n_strata = len(planning_units.strata)
    stratum_areas = np.zeros(n_strata, dtype=np.float64)
    for row in planning_units.strata:
        stratum_areas[int(row["stratum_id"])] = float(row["area_km2"])
    adjacency_started = time.monotonic()
    if adjacency is None:
        adjacency = compute_stratum_adjacency(
            planning_units.stratum_ids, pixel_areas_km2
        )
    timing_seconds["adjacency"] = time.monotonic() - adjacency_started
    if adjacency.n_strata < n_strata:
        adjacency = dataclasses.replace(
            adjacency,
            n_strata=n_strata,
            outer_km=np.pad(adjacency.outer_km, (0, n_strata - adjacency.n_strata)),
        )
    perimeter = adjacency.perimeter(outer_edge_factor)
    pixel_index = _stratum_pixel_index(
        planning_units.stratum_ids, pixel_areas_km2, n_strata
    )
    _, _, a_min, _ = pixel_index

    records = model.variable_records
    x_count = len(records)
    values = np.asarray(result.variable_values, dtype=np.float64)
    selected_lp_values = values.copy()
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
    normalized_action_pair_weights = _normalize_action_pair_weights(
        action_pair_weights, intervention_order
    )
    if normalized_action_pair_weights is not None:
        report_adjacency = "action_pair_weights"
    else:
        report_adjacency = adjacency_mode
    report: dict[str, Any] = {
        "mode": mode,
        "strategy": mode,
        "balance": balance,
        "adjacency": report_adjacency,
        "action_pair_weights": normalized_action_pair_weights,
        "outer_edge_factor": float(outer_edge_factor),
        "maximum_loss_percent": float(max_loss_percent),
        "time_limit_seconds": time_limit,
        "mip_rel_gap_target": float(DEFAULT_COMPACTNESS_MIP_GAP),
        "exact_solve_skipped": False,
    }

    fallback_started = time.monotonic()
    tie_rule = _disaggregate_by_tie_rule(
        model, values, planning_units.strata, _ranking_keys(model, result)
    )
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
        greedy,
        records,
        adjacency,
        perimeter,
        adjacency_mode,
        normalized_action_pair_weights,
    )
    tie_boundary = _model_boundary(
        tie_allocation,
        records,
        adjacency,
        perimeter,
        adjacency_mode,
        normalized_action_pair_weights,
    )
    report["model_boundary_km"] = {
        "tie_rule": tie_boundary,
        "greedy": greedy_boundary,
    }
    report["method"] = "greedy"
    # Both placements meet every stage lock; the fallback is the more compact one.
    if tie_boundary <= greedy_boundary:
        greedy, greedy_boundary = tie_allocation, tie_boundary
        report["method"] = "tie_rule"
    chosen = greedy
    timing_seconds["fallback"] = time.monotonic() - fallback_started

    def candidate_pairs(variables):
        return [
            (int(s), v)
            for v in variables
            for s in model.group_records[records[v]["group_index"]][
                "source_stratum_ids"
            ]
            if 0 <= int(s) < n_strata
        ]

    candidate_started = time.monotonic()

    def candidate_count(variables):
        return sum(
            sum(
                0 <= int(stratum_id) < n_strata
                for stratum_id in model.group_records[
                    records[variable_index]["group_index"]
                ]["source_stratum_ids"]
            )
            for variable_index in variables
        )

    all_candidate_count = candidate_count(range(x_count))
    support_candidate_count = candidate_count(support)
    report["estimated_all_candidates"] = all_candidate_count
    report["estimated_support_candidates"] = support_candidate_count
    selected_pairs = []
    candidate_set = "all_variables"
    candidate_details: dict[str, Any] = {}
    if mode == "fast":
        candidate_set = "greedy_only"
        selected_candidate_count = 0
    elif all_candidate_count <= max_candidates:
        selected_pairs = candidate_pairs(range(x_count))
        selected_candidate_count = len(selected_pairs)
    elif mode == "full":
        candidate_set = "all_candidates_over_limit"
        selected_candidate_count = all_candidate_count
    else:
        radius = 1 if mode == "balanced" else 2
        selected_pairs, candidate_details = _adaptive_spatial_candidate_pairs(
            greedy,
            records,
            model.group_records,
            adjacency,
            n_strata,
            max_candidates,
            radius,
        )
        candidate_set = candidate_details["candidate_scope"]
        selected_candidate_count = len(selected_pairs)
    report["candidate_set"] = candidate_set
    report["all_eligible_candidates"] = all_candidate_count
    report["candidate_scope"] = candidate_details.get("candidate_scope", candidate_set)
    report["candidate_radius"] = candidate_details.get("candidate_radius", 0)
    report["candidate_limit_reached"] = candidate_details.get(
        "candidate_limit_reached", False
    )
    report["incumbent_candidates"] = candidate_details.get(
        "incumbent_candidates", len(greedy)
    )
    report["candidates"] = selected_candidate_count
    report["optimality_gap_scope"] = {
        "all_variables": "all_eligible_pairs",
        "incumbent_neighborhood": "incumbent_neighborhood",
    }.get(candidate_set, "not_applicable")
    report["candidate_domain_optimality_certified"] = False
    timing_seconds["candidate_estimation"] = time.monotonic() - candidate_started
    remaining = (
        None if time_limit is None else time_limit - (time.monotonic() - started)
    )
    if mode == "fast":
        report["exact_solve_skipped"] = True
        report["reason"] = "Fast mode selected the greedy or tie-rule allocation."
    elif candidate_set == "incumbent_exceeds_limit":
        report["exact_solve_skipped"] = True
        report["reason"] = (
            "The feasible incumbent alone exceeds the compactness candidate "
            f"limit ({candidate_details['incumbent_candidates']:,} > "
            f"{max_candidates:,})."
        )
    elif mode == "full" and all_candidate_count > max_candidates:
        report["exact_solve_skipped"] = True
        report["reason"] = (
            "Full mode requested all eligible pairs, but the estimated model "
            f"has {all_candidate_count:,} candidates; the safety limit is "
            f"{max_candidates:,}. Choose Balanced or Thorough to search a "
            "spatial neighborhood around the feasible incumbent."
        )
    elif not selected_candidate_count:
        pairs = []
        report["reason"] = "No treated area to place."
    elif remaining is not None and remaining <= 0:
        report["exact_solve_skipped"] = True
        report["reason"] = (
            "The time limit was reached before the exact compactness solve started."
        )
    elif killed_callback and killed_callback():
        report["reason"] = "Cancelled before the compactness MILP."
    else:
        milp_build_started = time.monotonic()
        pairs = selected_pairs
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
        n_lp = model.matrix.shape[1]
        n_pairs = len(pairs)
        candidate_strata = sorted({s for s, _ in pairs})
        strata_column = {s: j for j, s in enumerate(candidate_strata)}
        n_s = len(candidate_strata)
        candidate_strata_mask = np.zeros(n_strata, dtype=bool)
        candidate_strata_mask[candidate_strata] = True
        candidate_edge_mask = (
            candidate_strata_mask[adjacency.pair_a]
            & (candidate_strata_mask[adjacency.pair_b])
        )
        candidate_edge_count = int(np.count_nonzero(candidate_edge_mask))
        if normalized_action_pair_weights is not None:
            candidate_edge_count *= sum(
                weight != 0
                for row in normalized_action_pair_weights.values()
                for weight in row.values()
            )
        elif adjacency_mode == "same_intervention":
            candidate_edge_count *= len(intervention_order)
        estimated_columns = n_lp + 3 * n_pairs + 2 * n_s + candidate_edge_count
        estimated_rows = (
            model.matrix.shape[0]
            + 2 * len(candidate_variables)
            + 3 * n_pairs
            + 4 * n_s
            + len(candidate_variables)
            + 3 * candidate_edge_count
            + 2
        )
        estimated_nonzeros = (
            model.matrix.nnz
            + 14 * n_pairs
            + len(candidate_variables)
            + 6 * n_s
            + 7 * candidate_edge_count
            + 2 * n_lp
        )
        report["estimated_milp"] = {
            "columns_upper_bound": int(estimated_columns),
            "rows_upper_bound": int(estimated_rows),
            "nonzeros_upper_bound": int(estimated_nonzeros),
            "estimated_python_construction_bytes": int(
                estimated_nonzeros * 128 + estimated_columns * 32 + estimated_rows * 24
            ),
        }
        x_base, y_base = n_lp, n_lp + n_pairs
        big_y_base = y_base + n_pairs
        f_base = big_y_base + n_s
        edge_rows: list[tuple[int, int, float, float]] = []
        if adjacency.pair_a.size:
            if normalized_action_pair_weights is not None or (
                adjacency_mode == "same_intervention"
            ):
                pair_index: dict[str, np.ndarray] = {}
                for k, (s, v) in enumerate(pairs):
                    iid = records[v]["intervention_id"]
                    if iid not in pair_index:
                        pair_index[iid] = np.full(adjacency.n_strata, -1, np.int64)
                    pair_index[iid][s] = y_base + k
                weighted_lookups = []
                if normalized_action_pair_weights is not None:
                    for action_a, lookup_a in pair_index.items():
                        for action_b, lookup_b in pair_index.items():
                            weight = normalized_action_pair_weights[action_a][action_b]
                            if weight:
                                weighted_lookups.append((lookup_a, lookup_b, weight))
                else:
                    weighted_lookups = [
                        (lookup, lookup, 1.0) for lookup in pair_index.values()
                    ]
            else:
                lookup = np.full(adjacency.n_strata, -1, np.int64)
                for s, j in strata_column.items():
                    lookup[s] = big_y_base + j
                weighted_lookups = [(lookup, lookup, 1.0)]
            for lookup_a, lookup_b, weight in weighted_lookups:
                ya = lookup_a[adjacency.pair_a]
                yb = lookup_b[adjacency.pair_b]
                for e in np.flatnonzero((ya >= 0) & (yb >= 0)):
                    edge_rows.append(
                        (
                            int(ya[e]),
                            int(yb[e]),
                            float(adjacency.shared_km[e]),
                            float(weight),
                        )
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
            # At most one selected stratum per group may remain partially treated.
            full_area = stratum_areas[s]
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
        for e, (col_a, col_b, _, _) in enumerate(edge_rows):
            add_row([(z_base + e, 1.0), (col_a, -1.0)], -np.inf, 0.0)
            add_row([(z_base + e, 1.0), (col_b, -1.0)], -np.inf, 0.0)
            add_row(
                [(z_base + e, 1.0), (col_a, -1.0), (col_b, -1.0)],
                -1.0,
                np.inf,
            )

        def tolerance(value):
            return max(1e-9, 1e-9 * abs(value))

        benefit_stage = next(
            (stage for stage in result.stages if stage["kind"] == "benefit"), None
        )
        primary_is_cost = model.objective == "min_cost" or benefit_stage is None
        primary_stage = (
            next((stage for stage in result.stages if stage["kind"] == "cost"), None)
            if primary_is_cost
            else benefit_stage
        )
        if primary_is_cost:
            primary = np.asarray(model.cost, dtype=np.float64)
        else:
            if primary_stage is None:
                raise RuntimeError(
                    "The maximized compactness objective has no LP stage."
                )
            primary = -np.asarray(primary_stage["vector"], dtype=np.float64)
        primary_value = float(primary[:n_lp] @ values[:n_lp])
        primary_scale = max(abs(primary_value), 1e-12)
        primary_sign = 1.0 if primary_is_cost else -1.0
        loss_cap = float(max_loss_percent) / 100.0
        primary_lower = (
            -np.inf if primary_is_cost else primary_value - loss_cap * primary_scale
        )
        primary_upper = (
            primary_value + loss_cap * primary_scale if primary_is_cost else np.inf
        )
        add_row(
            [(col, float(primary[col])) for col in np.flatnonzero(primary)],
            primary_lower,
            primary_upper,
        )
        if model.objective == "best_progress":
            shortfall_stage = next(
                (stage for stage in result.stages if stage["kind"] == "shortfall"),
                None,
            )
            if shortfall_stage is not None:
                shortfall_value = float(shortfall_stage["value"])
                add_row(
                    [
                        (col, float(shortfall_stage["vector"][col]))
                        for col in np.flatnonzero(shortfall_stage["vector"])
                    ],
                    -np.inf,
                    shortfall_value + tolerance(shortfall_value),
                )
        report["primary_objective"] = "cost" if primary_is_cost else "benefit"
        report["primary_optimum"] = primary_value
        report["primary_loss_cap"] = loss_cap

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
        candidate_variable_set = set(candidate_variables)
        for v in range(x_count):
            if v not in candidate_variable_set:
                upper[v] = 0.0
        for k, (s, _) in enumerate(pairs):
            upper[x_base + k] = stratum_areas[s]
            upper[u_base + k] = a_min[s]
        integrality = np.zeros(n_total, dtype=np.uint8)
        integrality[y_base:z_base] = 1

        boundary_objective = np.zeros(n_total)
        if normalized_action_pair_weights is not None or (
            adjacency_mode == "same_intervention"
        ):
            for k, (s, _) in enumerate(pairs):
                boundary_objective[y_base + k] = perimeter[s]
        else:
            for s, j in strata_column.items():
                boundary_objective[big_y_base + j] = perimeter[s]
        for e, (_, _, length, weight) in enumerate(edge_rows):
            boundary_objective[z_base + e] = -2.0 * length * weight
        # A remainder is charged as an isolated pixel's perimeter, as written.
        for k, (s, _) in enumerate(pairs):
            if a_min[s] > 0:
                boundary_objective[u_base + k] = 4.0 / np.sqrt(a_min[s])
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
            full_area = stratum_areas[s]
            warm[f_base + j] = (
                1.0 if used and stratum_total[s] >= full_area - 1e-9 else 0.0
            )
        for e, (col_a, col_b, _, _) in enumerate(edge_rows):
            warm[z_base + e] = min(warm[col_a], warm[col_b])

        primary_row = np.zeros(n_total)
        primary_row[:n_lp] = primary

        def with_row(base_matrix, base_lower, base_upper, vector, low, high):
            row = csr_matrix(vector.reshape(1, -1))
            return (
                vstack((base_matrix, row), format="csr"),
                np.append(base_lower, low),
                np.append(base_upper, high),
            )

        # Anchor A is the most compact solution at the original optimum.
        anchor_a_matrix, anchor_a_lower, anchor_a_upper = with_row(
            matrix,
            lower_rows,
            upper_rows,
            primary_row,
            primary_value - tolerance(primary_value),
            primary_value + tolerance(primary_value),
        )
        boundary_zero = max(
            min(tie_boundary, greedy_boundary),
            1e-12,
        )
        selection_objective = boundary_objective.copy()
        selection_objective[f_base:z_base] += 1e-7 * boundary_zero
        solve_records: dict[str, dict[str, Any]] = {}
        candidate_solutions: dict[str, np.ndarray] = {}
        timing_seconds["milp_model_build"] = time.monotonic() - milp_build_started

        def solve_anchor(
            name, objective_vector, solve_matrix, solve_lower, solve_upper, start
        ):
            elapsed = time.monotonic() - started
            budget_left = None if time_limit is None else max(0.0, time_limit - elapsed)
            planned_solves_left = max(1, 3 - len(solve_records))
            allocation = (
                None if budget_left is None else budget_left / planned_solves_left
            )
            milp_started = time.monotonic()
            stage_timings: dict[str, float] = {}
            if killed_callback and killed_callback():
                status, solution, gap = "cancelled", None, None
            elif allocation is not None and allocation <= 0:
                status, solution, gap = "time_limit", None, None
            else:
                logger.info(
                    "Compactness solve %s: %s using %s candidates "
                    "(%s rows, %.0f s solver limit)",
                    name,
                    report["candidate_set"],
                    f"{len(pairs):,}",
                    f"{solve_matrix.shape[0]:,}",
                    allocation if allocation is not None else math.inf,
                )
                status, solution, gap = _solve_milp(
                    objective_vector,
                    integrality,
                    lower,
                    upper,
                    solve_matrix,
                    solve_lower,
                    solve_upper,
                    backend,
                    allocation,
                    threads,
                    start,
                    killed_callback,
                    DEFAULT_COMPACTNESS_MIP_GAP,
                    stage_timings,
                )
                stage_timings["total_seconds"] = time.monotonic() - milp_started
            solve_records[name] = {
                "status": status,
                "gap": gap if gap is not None and math.isfinite(gap) else None,
                "seconds": time.monotonic() - milp_started,
                **stage_timings,
            }
            if solution is not None:
                candidate_solutions[name] = solution
            return solution

        anchor_a = solve_anchor(
            "anchor_optimal",
            selection_objective,
            anchor_a_matrix,
            anchor_a_lower,
            anchor_a_upper,
            warm,
        )
        if anchor_a is not None:
            warm = anchor_a
        anchor_b = solve_anchor(
            "anchor_compact",
            selection_objective,
            matrix,
            lower_rows,
            upper_rows,
            warm,
        )
        if anchor_b is not None:
            warm = anchor_b

        def primary_loss(solution):
            return max(
                0.0,
                primary_sign
                * (float(primary[:n_lp] @ solution[:n_lp]) - primary_value)
                / primary_scale,
            )

        anchor_a_boundary = (
            float(boundary_objective @ anchor_a)
            if anchor_a is not None
            else min(tie_boundary, greedy_boundary)
        )
        anchor_b_boundary = (
            float(boundary_objective @ anchor_b)
            if anchor_b is not None
            else min(tie_boundary, greedy_boundary)
        )
        anchor_b_loss = primary_loss(anchor_b) if anchor_b is not None else 0.0
        boundary_gain = max(0.0, anchor_a_boundary - anchor_b_boundary)
        calibration_complete = anchor_a is not None and anchor_b is not None
        if strength is not None:
            calibrated_strength = float(strength)
            strength_source = "override"
        elif not calibration_complete:
            calibrated_strength = DEFAULT_COMPACTNESS_STRENGTH
            strength_source = "preset_fallback"
        elif boundary_gain <= max(1e-9, 1e-9 * abs(anchor_a_boundary)):
            calibrated_strength = 0.0
            strength_source = "degenerate_no_boundary_gain"
        elif anchor_b_loss <= 1e-9:
            calibrated_strength = 0.0
            strength_source = "degenerate_free_compactness"
        else:
            calibrated_strength = anchor_b_loss / (boundary_gain / boundary_zero)
            strength_source = "auto"
        balance_multiplier = (
            1.0
            if strength is not None
            else {"auto": 1.0, "efficient": 0.5, "compact": 2.0}[balance]
        )
        applied_strength = calibrated_strength * balance_multiplier
        report.update(
            {
                "strength": applied_strength,
                "strength_source": strength_source,
                "balance_multiplier": balance_multiplier,
                "anchor_points": {
                    "optimal": {
                        "primary_value": primary_value,
                        "loss": 0.0,
                        "boundary_km": anchor_a_boundary,
                    },
                    "compact": {
                        "primary_value": (
                            float(primary[:n_lp] @ anchor_b[:n_lp])
                            if anchor_b is not None
                            else None
                        ),
                        "loss": anchor_b_loss,
                        "boundary_km": anchor_b_boundary,
                    },
                },
            }
        )
        objective = np.zeros(n_total)
        objective[:n_lp] = primary_sign * primary[:n_lp] / primary_scale
        objective += applied_strength * boundary_objective / boundary_zero
        objective[f_base:z_base] += 1e-7
        if strength_source == "degenerate_no_boundary_gain":
            chosen_solution = anchor_a if anchor_a is not None else anchor_b
        elif strength_source == "degenerate_free_compactness":
            chosen_solution = anchor_b if anchor_b is not None else anchor_a
        else:
            balanced = solve_anchor(
                "balanced",
                objective,
                matrix,
                lower_rows,
                upper_rows,
                warm,
            )
            if balanced is not None:
                candidate_solutions["balanced"] = balanced
            ranked_solutions = [
                (name, solution, float(objective @ solution))
                for name, solution in candidate_solutions.items()
            ]
            fallback_totals = np.zeros(x_count)
            fallback_strata: dict[int, float] = defaultdict(float)
            for (stratum_id, variable_index), area in chosen.items():
                fallback_totals[variable_index] += area
                fallback_strata[stratum_id] += area
            fallback_full_count = sum(
                fallback_strata.get(stratum_id, 0.0) >= stratum_areas[stratum_id] - 1e-9
                for stratum_id in range(n_strata)
                if fallback_strata.get(stratum_id, 0.0) > _AREA_TOL
            )
            fallback_score = (
                primary_sign
                * float(primary[:x_count] @ fallback_totals)
                / primary_scale
                + applied_strength
                * _model_boundary(
                    chosen,
                    records,
                    adjacency,
                    perimeter,
                    adjacency_mode,
                    normalized_action_pair_weights,
                )
                / boundary_zero
                + 1e-7 * fallback_full_count
            )
            best_solution = (
                min(ranked_solutions, key=lambda item: item[2])
                if ranked_solutions
                else None
            )
            chosen_solution = (
                best_solution[1]
                if best_solution is not None
                and best_solution[2]
                < fallback_score - 1e-9 * max(1.0, abs(fallback_score))
                else None
            )
        report["solver_stages"] = solve_records
        report["milp_columns"] = n_total
        report["milp_rows"] = matrix.shape[0]
        last_solver_stage = solve_records.get(
            "balanced",
            solve_records.get(
                "anchor_compact", solve_records.get("anchor_optimal", {})
            ),
        )
        report["milp_status"] = last_solver_stage.get("status", "not_run")
        report["milp_gap"] = last_solver_stage.get("gap")
        report["milp_seconds"] = sum(
            stage["seconds"] for stage in solve_records.values()
        )
        report["milp_setup_seconds"] = sum(
            stage.get("model_setup_seconds", 0.0) + stage.get("warm_start_seconds", 0.0)
            for stage in solve_records.values()
        )
        report["milp_solver_seconds"] = sum(
            stage.get("solver_seconds", 0.0) for stage in solve_records.values()
        )

        if chosen_solution is not None:
            chosen_solution = chosen_solution.copy()
            selected_lp_values = chosen_solution[:n_lp].copy()
            selected_source = min(
                (
                    (name, float(objective @ solution))
                    for name, solution in candidate_solutions.items()
                ),
                key=lambda item: item[1],
            )[0]
            report["selected_anchor"] = selected_source

            # Keep the chosen primary objective and boundary fixed while re-solving
            # later lexicographic objectives over continuous allocation variables.
            chosen_primary = float(primary[:n_lp] @ chosen_solution[:n_lp])
            chosen_boundary = float(boundary_objective @ chosen_solution)
            polish_matrix = matrix
            polish_lower = lower_rows
            polish_upper = upper_rows
            polish_matrix, polish_lower, polish_upper = with_row(
                polish_matrix,
                polish_lower,
                polish_upper,
                primary_row,
                chosen_primary - tolerance(chosen_primary),
                chosen_primary + tolerance(chosen_primary),
            )
            polish_matrix, polish_lower, polish_upper = with_row(
                polish_matrix,
                polish_lower,
                polish_upper,
                boundary_objective,
                chosen_boundary - tolerance(chosen_boundary),
                chosen_boundary + tolerance(chosen_boundary),
            )
            polish_lower_bounds = lower.copy()
            polish_upper_bounds = upper.copy()
            polish_lower_bounds[y_base:z_base] = chosen_solution[y_base:z_base]
            polish_upper_bounds[y_base:z_base] = chosen_solution[y_base:z_base]
            continuous = np.zeros_like(integrality)
            polish_status = []
            primary_stage_index = next(
                (
                    index
                    for index, stage in enumerate(result.stages)
                    if stage is primary_stage
                ),
                -1,
            )
            for stage in result.stages[primary_stage_index + 1 :]:
                if stage["kind"] == "shortfall":
                    continue
                objective_vector = np.zeros(n_total)
                objective_vector[:n_lp] = stage["vector"][:n_lp]
                polish_seconds = (
                    None
                    if time_limit is None
                    else max(0.0, time_limit - (time.monotonic() - started))
                )
                if polish_seconds is not None and polish_seconds <= 0:
                    polish_status.append("time_limit")
                    break
                status, polished, _ = _solve_milp(
                    objective_vector,
                    continuous,
                    polish_lower_bounds,
                    polish_upper_bounds,
                    polish_matrix,
                    polish_lower,
                    polish_upper,
                    backend,
                    polish_seconds,
                    threads,
                    chosen_solution,
                    killed_callback,
                    0.0,
                )
                polish_status.append(status)
                if polished is None:
                    break
                chosen_solution = polished
                stage_value = float(objective_vector @ chosen_solution)
                polish_matrix, polish_lower, polish_upper = with_row(
                    polish_matrix,
                    polish_lower,
                    polish_upper,
                    objective_vector,
                    -np.inf,
                    stage_value + tolerance(stage_value),
                )
            selected_lp_values = chosen_solution[:n_lp].copy()
            report["polish_status"] = polish_status
            chosen = {
                (s, v): float(chosen_solution[x_base + k])
                for k, (s, v) in enumerate(pairs)
                if chosen_solution[x_base + k] > _AREA_TOL
            }
            folded = _fold_slivers(
                chosen,
                stratum_areas,
                a_min,
                records,
                model.cost,
            )
            folded_totals = np.zeros(x_count)
            for (_, variable_index), area in folded.items():
                folded_totals[variable_index] += area
            folded_value = float(primary[:x_count] @ folded_totals)
            folded_loss = max(
                0.0,
                primary_sign * (folded_value - primary_value) / primary_scale,
            )
            if folded_loss <= loss_cap + tolerance(loss_cap) and _model_boundary(
                folded,
                records,
                adjacency,
                perimeter,
                adjacency_mode,
                normalized_action_pair_weights,
            ) <= _model_boundary(
                chosen,
                records,
                adjacency,
                perimeter,
                adjacency_mode,
                normalized_action_pair_weights,
            ) + tolerance(chosen_boundary):
                chosen = folded
            report["method"] = (
                "adaptive_milp" if candidate_set == "incumbent_neighborhood" else "milp"
            )
            report["reason"] = (
                "Calibrated boundary-penalty optimization completed."
                if candidate_set == "all_variables"
                else (
                    "Calibrated spatial refinement completed within the searched "
                    f"{candidate_details.get('candidate_radius', 0)}-ring neighborhood; "
                    "the search did not cover all eligible pairs."
                )
            )
        else:
            if candidate_solutions:
                report["reason"] = (
                    "The MILP did not improve on the greedy or tie-rule allocation."
                )
            else:
                report["strength_source"] = "greedy_fallback"
                report["exact_solve_skipped"] = True
                report["reason"] = (
                    "The exact compactness solve did not find a solution within the "
                    "time limit."
                )

    if "strength_source" not in report:
        report["strength"] = 0.0
        report["strength_source"] = "greedy_fallback"
    report["model_boundary_km"]["selected"] = _model_boundary(
        chosen,
        records,
        adjacency,
        perimeter,
        adjacency_mode,
        normalized_action_pair_weights,
    )
    group_totals = np.zeros(x_count)
    for (_, v), area in chosen.items():
        group_totals[v] += area
    report["cost"] = float(model.cost[:x_count] @ group_totals)
    report["stage_values"] = {
        stage["name"]: float(stage["vector"] @ selected_lp_values)
        for stage in result.stages
    }
    if "primary_optimum" in report:
        primary_name = report["primary_objective"]
        if primary_name == "cost":
            final_primary = report["cost"]
        else:
            benefit_stage = next(
                (stage for stage in result.stages if stage["kind"] == "benefit"), None
            )
            final_primary = (
                -report["stage_values"][benefit_stage["name"]]
                if benefit_stage is not None
                else report["cost"]
            )
        denominator = max(abs(float(report["primary_optimum"])), 1e-12)
        loss = max(
            0.0,
            (
                final_primary - report["primary_optimum"]
                if primary_name == "cost"
                else report["primary_optimum"] - final_primary
            )
            / denominator,
        )
        selected_boundary = report["model_boundary_km"]["selected"]
        anchor_a = report.get("anchor_points", {}).get("optimal", {})
        anchor_boundary = anchor_a.get("boundary_km")
        report["primary_final"] = float(final_primary)
        report["primary_loss_percent"] = 100.0 * loss
        report["boundary_reduction_percent"] = (
            100.0 * (anchor_boundary - selected_boundary) / anchor_boundary
            if anchor_boundary is not None and anchor_boundary > 0
            else 0.0
        )
        report["tradeoff_points"] = [
            {"label": "most efficient", **anchor_a},
            {
                "label": "balanced",
                "primary_value": float(final_primary),
                "loss": loss,
                "boundary_km": selected_boundary,
            },
            {
                "label": "most compact within cap",
                **report.get("anchor_points", {}).get("compact", {}),
            },
        ]
    report["elapsed_seconds"] = time.monotonic() - started
    report["time_limit_overrun_seconds"] = (
        0.0 if time_limit is None else max(0.0, report["elapsed_seconds"] - time_limit)
    )
    timing_seconds["total"] = report["elapsed_seconds"]
    report["timings_seconds"] = timing_seconds
    demands: dict[tuple[int, str], float] = defaultdict(float)
    for (s, v), area in chosen.items():
        demands[(int(s), records[v]["intervention_id"])] += area
    return CompactnessResult(dict(demands), report, pixel_index)


def _fold_slivers(
    chosen: dict[tuple[int, int], float],
    stratum_areas: np.ndarray,
    a_min: np.ndarray,
    records: Sequence[Mapping[str, Any]],
    cost: np.ndarray,
    share: float = 1e-3,
) -> dict[tuple[int, int], float]:
    """Move solver-noise slivers into a used unit of the same intervention.

    Lock tolerances let the MILP place a negligible area (below ``share`` of a
    pixel) in an otherwise unused unit, which would write an extra pixel there.
    The sliver moves to the same variable if possible, else to the largest used
    unit of the same intervention at no higher cost per km².
    """
    chosen = dict(chosen)
    used: dict[int, float] = defaultdict(float)
    for (s, _), area in chosen.items():
        used[s] += area
    for key, _ in sorted(chosen.items(), key=lambda item: item[1]):
        s, v = key
        area = chosen.get(key, 0.0)
        if area <= 0 or area >= share * max(float(a_min[s]), _AREA_TOL):
            continue
        targets = [
            other
            for other, other_area in chosen.items()
            if other[0] != s
            and other_area > area
            and records[other[1]]["intervention_id"] == records[v]["intervention_id"]
            and float(cost[other[1]]) <= float(cost[v]) + 1e-12
            and stratum_areas[other[0]] - used[other[0]] >= area - 1e-9
        ]
        if not targets:
            continue
        target = min(targets, key=lambda other: (other[1] != v, -chosen[other]))
        del chosen[key]
        chosen[target] += area
        used[s] -= area
        used[target[0]] += area
    return chosen


def _compact_order(
    positions: np.ndarray,
    shape: Tuple[int, int],
    treated: np.ndarray,
    keys: Sequence[np.ndarray] = (),
) -> np.ndarray:
    """Order pixels by distance to treated pixels (or a seed), then benefit keys."""
    from scipy.ndimage import distance_transform_edt

    rows_idx, cols_idx = np.divmod(positions, shape[1])
    r0 = max(int(rows_idx.min()) - 1, 0)
    r1 = min(int(rows_idx.max()) + 2, shape[0])
    c0 = max(int(cols_idx.min()) - 1, 0)
    c1 = min(int(cols_idx.max()) + 2, shape[1])
    window = treated[r0:r1, c0:c1]
    ranked = [-key for key in reversed(list(keys))]
    if np.any(window):
        distance = distance_transform_edt(~window)[rows_idx - r0, cols_idx - c0]
    else:
        seed = int(np.lexsort((positions, *ranked))[0])
        distance = np.hypot(rows_idx - rows_idx[seed], cols_idx - cols_idx[seed])
    return positions[np.lexsort((positions, *ranked, distance))]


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
    value_layers: Optional[Mapping[str, np.ndarray]] = None,
    intervention_effectiveness: Optional[Mapping[str, np.ndarray]] = None,
    risk_values: Optional[np.ndarray] = None,
    arr_nodata: int = -32768,
    stratum_demands: Optional[Mapping[tuple[int, str], float]] = None,
    compact_fill: Optional[str] = None,
    patch_min_area_km2: float = 1.0,
    pixel_index: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Disaggregate an LP solution to whole pixels without exceeding LP quotas.

    ``stratum_demands`` (from :func:`improve_compactness`) fixes the km² per
    (stratum, intervention); otherwise group totals are split by benefit density
    and unit ID. Within a stratum pixels are taken in order of their own benefit
    (from ``value_layers``, densities per hectare), so the best pixels of a value
    bin are treated first. With ``compact_fill`` ("same_intervention" or
    "any_intervention"), whole strata are written first and partly filled strata
    grow outward from already treated pixels before benefit order.

    Goal achievement is measured on the written pixels: area goals sum pixel
    area and value goals sum each pixel's value (density x area), both times the
    goal's counting multiplier.
    """
    intervention_effectiveness = dict(intervention_effectiveness or {})
    if risk_values is not None:
        risk_values = np.asarray(risk_values, dtype=np.float64)
    _validate_raster_shapes(
        arr,
        land_types,
        pixel_areas_km2,
        risk_values,
        *intervention_effectiveness.values(),
    )
    if result.status != "optimal":
        raise ValueError("Only an optimal LP solution can be disaggregated.")
    if planning_units.unit_ids.shape != arr.shape:
        raise ValueError("Planning-unit IDs do not match the ARR raster.")
    if planning_units.stratum_ids is None:
        raise ValueError("Planning units need a stratum-ID raster.")
    if compact_fill not in (None, *ADJACENCY_MODES):
        raise ValueError(f"Unsupported compact fill mode: {compact_fill!r}.")
    value_layers = dict(value_layers or {})
    needed_layers = {
        goal["_value_layer_id"]
        for goal in (*model.goal_records, *model.objective_goals)
        if goal["_value_layer_id"] is not None
    }
    missing = needed_layers - set(value_layers)
    if missing:
        raise ValueError(f"Missing value layers for allocation: {sorted(missing)}")
    _validate_raster_shapes(arr, *(value_layers[k] for k in needed_layers))
    # Value per km² of each pixel (layers hold densities per hectare).
    densities = {
        layer_id: np.where(
            np.isfinite(value_layers[layer_id]), value_layers[layer_id], 0.0
        ).ravel()
        * 100.0
        for layer_id in needed_layers
    }
    effectiveness_values = {
        intervention_id: np.nan_to_num(
            np.asarray(values, dtype=np.float64).ravel(), nan=0.0
        )
        for intervention_id, values in intervention_effectiveness.items()
    }
    intervention_rows = [_as_mapping(row) for row in interventions]
    intervention_by_id = {row["id"]: row for row in intervention_rows}
    intervention_codes = {
        row["id"]: code for code, row in enumerate(intervention_rows, start=1)
    }
    if len(intervention_codes) > np.iinfo(np.int32).max:
        raise ValueError("Too many interventions for the allocation raster.")
    ranking = _ranking_keys(model, result)

    stratum_by_id = {int(row["stratum_id"]): row for row in planning_units.strata}
    if stratum_demands is None:
        demands = _disaggregate_by_tie_rule(
            model, result.variable_values, planning_units.strata, ranking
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
    flat_areas = pixel_areas_km2.ravel()
    actual_by_variable: dict[tuple[int, str], float] = defaultdict(float)
    used = np.zeros(arr.shape, dtype=bool)
    if pixel_index is None:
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
    # Written area (key None) and value per layer, by (group, intervention).
    measured: dict[tuple[int, str], dict[Optional[str], float]] = defaultdict(
        lambda: defaultdict(float)
    )
    running_cost = [0.0]

    def pairs_of(goal: Mapping[str, Any], field: str) -> dict[tuple[int, str], float]:
        pairs: dict[tuple[int, str], float] = {}
        for variable_index, number in goal[field].items():
            if number > 0:
                variable = model.variable_records[variable_index]
                pairs[(variable["group_index"], variable["intervention_id"])] = float(
                    number
                )
        return pairs

    goal_multipliers = {
        goal["id"]: pairs_of(goal, "_multipliers")
        for goal in (*model.goal_records, *model.objective_goals)
    }
    goal_coefficients = {
        goal["id"]: pairs_of(goal, "_coefficients")
        for goal in (*model.goal_records, *model.objective_goals)
    }

    # Pixels counted by an at-most goal are never rounded up past the demand,
    # so whole-pixel rounding cannot exceed a hard limit.
    capped_pairs = {
        pair
        for goal in model.goal_records
        if goal.get("direction") == "at_most"
        for pair in goal_coefficients[goal["id"]]
    }

    def unit_cost(stratum_id: int, intervention_id: str) -> float:
        return float(
            intervention_by_id[intervention_id].get("relative_cost_per_km2", 1)
        ) * float(
            (stratum_by_id[stratum_id].get("intervention_costs") or {}).get(
                intervention_id, 1.0
            )
        )

    def unused_positions(stratum_id: int) -> np.ndarray:
        order, starts, _, _ = pixel_index
        positions = order[starts[stratum_id] : starts[stratum_id + 1]]
        return positions[~used.ravel()[positions]]

    def pixel_keys(
        positions: np.ndarray,
        pair: tuple[int, str],
        stratum: Mapping[str, Any],
        intervention_id: str,
    ) -> list[np.ndarray]:
        keys = []
        for key in ranking:
            total = np.zeros(positions.size)
            for layer_id, factor, by_pair, counting in key:
                multiplier = by_pair.get(pair)
                if not multiplier:
                    continue
                density = 1.0 if layer_id is None else densities[layer_id][positions]
                pixel_multiplier = multiplier
                if counting in ("effective_area", "net_bau", "net_improvement_vs_bau"):
                    if intervention_id in effectiveness_values:
                        pixel_effectiveness = effectiveness_values[intervention_id][
                            positions
                        ]
                        if (
                            counting == "effective_area"
                            or int(stratum["arr_class"]) == 3
                        ):
                            mean_effectiveness = float(
                                (stratum.get("intervention_effectiveness") or {}).get(
                                    intervention_id, 0.0
                                )
                            )
                            if mean_effectiveness > 0:
                                pixel_multiplier *= (
                                    pixel_effectiveness / mean_effectiveness
                                )
                        elif risk_values is not None:
                            pixel_risk = np.nan_to_num(
                                risk_values.ravel()[positions], nan=0.0
                            )
                            mean_effectiveness_risk = float(
                                (
                                    stratum.get("intervention_effectiveness_risk") or {}
                                ).get(intervention_id, 0.0)
                            )
                            if mean_effectiveness_risk > 0:
                                pixel_multiplier = multiplier * (
                                    pixel_effectiveness
                                    * pixel_risk
                                    / mean_effectiveness_risk
                                )
                total = total + factor * pixel_multiplier * density
            keys.append(total)
        return keys

    def fill(stratum_id: int, intervention_id: str, target_area: float, compact):
        stratum = stratum_by_id[stratum_id]
        positions = unused_positions(stratum_id)
        if positions.size == 0:
            return target_area
        pair = (group_of_stratum.get(stratum_id, -1), intervention_id)
        keys = pixel_keys(positions, pair, stratum, intervention_id)
        if compact:
            treated = (
                intervention_raster == intervention_codes[intervention_id]
                if compact_fill == "same_intervention"
                else used
            )
            positions = _compact_order(positions, arr.shape, treated, keys)
        else:
            positions = positions[
                np.lexsort((positions, *[-key for key in reversed(keys)]))
            ]
        remaining = target_area
        tolerance = 1e-9 * max(1.0, target_area)
        cost = unit_cost(stratum_id, intervention_id)
        totals = measured[pair]
        capped = pair in capped_pairs
        for position in positions:
            area = float(flat_areas[position])
            # A pixel short of the demand by solver noise (0.1% of it) is written,
            # unless that could push an at-most goal over its limit.
            slack = tolerance if capped else max(tolerance, 1e-3 * area)
            if area <= remaining + slack:
                used.ravel()[position] = True
                class_raster.ravel()[position] = int(stratum["arr_class"])
                intervention_raster.ravel()[position] = intervention_codes[
                    intervention_id
                ]
                actual_by_variable[(stratum_id, intervention_id)] += area
                totals[None] += area
                intervention = intervention_by_id[intervention_id]
                effectiveness = float(intervention.get("effectiveness", 1.0))
                if intervention_id in effectiveness_values:
                    effectiveness *= float(
                        effectiveness_values[intervention_id][position]
                    )
                arr_class = int(stratum["arr_class"])
                risk = (
                    float(risk_values.ravel()[position])
                    if risk_values is not None
                    and np.isfinite(risk_values.ravel()[position])
                    else 0.0
                )
                totals[("effective_area", None)] += area * effectiveness
                totals[("net_bau", None)] += (
                    area * effectiveness * (1.0 if arr_class == 3 else risk)
                )
                for layer_id, density in densities.items():
                    pixel_value = float(density[position])
                    totals[layer_id] += area * pixel_value
                    totals[("effective_area", layer_id)] += (
                        area * effectiveness * pixel_value
                    )
                    totals[("net_bau", layer_id)] += (
                        area
                        * effectiveness
                        * (1.0 if arr_class == 3 else risk)
                        * pixel_value
                    )
                running_cost[0] += area * cost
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

    def goal_achieved(goal: Mapping[str, Any]) -> float:
        if goal.get("_outcome_id"):
            return sum(
                area * coefficient
                for pair, coefficient in goal_coefficients[goal["id"]].items()
                if (area := measured[pair][None]) > 0
            )
        layer_id = goal["_value_layer_id"]
        counting = goal.get("counting", "treated_area")
        if counting in ("effective_area", "net_bau", "net_improvement_vs_bau"):
            measure_key = (
                "effective_area" if counting == "effective_area" else "net_bau"
            )
            return sum(
                measured[pair][(measure_key, layer_id)]
                for pair in goal_multipliers[goal["id"]]
                if pair in measured
            )
        return sum(
            multiplier * measured[pair][layer_id] if pair in measured else 0.0
            for pair, multiplier in goal_multipliers[goal["id"]].items()
        )

    # Whole-pixel rounding can leave an at-least goal short by a fraction of a
    # pixel per contributing group. Round up by whole pixels where that keeps
    # at-most goals and any budget satisfied; the extra cost is reported.
    lp_shortfall = {row["id"]: row["shortfall"] for row in result.goals}
    pixel_step = float(np.max(pixel_areas_km2[~outside])) if (~outside).any() else 0.0
    at_most_goals = [
        goal for goal in model.goal_records if goal.get("direction") == "at_most"
    ]
    budgeted = model.budget is not None and model.objective in (
        "best_progress",
        "max_benefit",
    )
    for goal in model.goal_records:
        if goal.get("direction", "at_least") != "at_least" or pixel_step <= 0:
            continue
        if lp_shortfall.get(goal["id"], 0.0) > 1e-8:
            continue
        target = float(goal["_target"])
        tried: set[tuple[int, str]] = set()
        while goal_achieved(goal) + 1e-8 * max(1.0, abs(target)) < target:
            candidates = sorted(
                (
                    pair
                    for pair in goal_coefficients[goal["id"]]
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
                goal_achieved(other)
                + goal_coefficients[other["id"]].get(pair, 0.0) * pixel_step
                > float(other["_target"]) + 1e-8 * max(1.0, abs(other["_target"]))
                for other in at_most_goals
                if pair in goal_coefficients[other["id"]]
            ):
                continue
            if budgeted:
                worst = max(
                    unit_cost(int(s), intervention_id)
                    for s in model.group_records[group_index]["source_stratum_ids"]
                )
                if running_cost[0] + worst * pixel_step > float(model.budget) + 1e-8:
                    continue
            before = measured[pair][None]
            fill_group(group_index, intervention_id, pixel_step)
            if measured[pair][None] > before:
                carry[pair] = 0.0
                tried.discard(pair)

    unit_ids = planning_units.unit_ids.ravel()
    in_unit = unit_ids >= 0
    if in_unit.any():
        n_units = int(unit_ids[in_unit].max()) + 1
        areas = flat_areas.astype(np.float64)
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

    actual_cost = sum(
        area * unit_cost(stratum_id, intervention_id)
        for (stratum_id, intervention_id), area in actual_by_variable.items()
    )

    goal_results = []
    for goal in model.goal_records:
        achieved = goal_achieved(goal)
        target = float(goal["_target"])
        direction = goal.get("direction", "at_least")
        tolerance = 1e-8 * max(1.0, abs(target))
        satisfied = (
            achieved + tolerance >= target
            if direction == "at_least"
            else achieved <= target + tolerance
        )
        goal_results.append(
            {
                "id": goal["id"],
                "name": goal.get("name", goal["id"]),
                "measure": (
                    "outcome"
                    if goal.get("_outcome_id")
                    else "area"
                    if goal["_value_layer_id"] is None
                    else "value"
                ),
                "value_layer_id": goal["_value_layer_id"],
                "outcome_id": goal.get("_outcome_id"),
                "unit": goal.get("_outcome_unit"),
                "period": goal.get("_outcome_period"),
                "denominator_area_km2": goal.get("_denominator_area_km2"),
                "denominator_value": goal.get("_denominator_value"),
                "counting": goal.get("counting", "treated_area"),
                "direction": direction,
                "target": target,
                "achieved": achieved,
                "shortfall": max(0.0, target - achieved)
                if direction == "at_least"
                else 0.0,
                "satisfied": satisfied,
            }
        )

    all_goal_records = (*model.goal_records, *model.objective_goals)
    contributing_pairs = {
        goal["id"]: set(goal_coefficients[goal["id"]]) for goal in all_goal_records
    }
    allocated_pair_area = defaultdict(float)
    for (stratum_id, intervention_id), area in actual_by_variable.items():
        group_index = group_of_stratum.get(stratum_id)
        if group_index is not None:
            allocated_pair_area[(group_index, intervention_id)] += area
    goal_allocated_areas = {
        goal_id: float(sum(allocated_pair_area.get(pair, 0.0) for pair in pairs))
        for goal_id, pairs in contributing_pairs.items()
    }
    goal_overlaps = []
    goal_ids = list(contributing_pairs)
    for index, first_id in enumerate(goal_ids):
        for second_id in goal_ids[index + 1 :]:
            shared_pairs = contributing_pairs[first_id] & contributing_pairs[second_id]
            overlap_area = sum(
                allocated_pair_area.get(pair, 0.0) for pair in shared_pairs
            )
            if overlap_area > 0:
                goal_overlaps.append(
                    {
                        "goal_ids": [first_id, second_id],
                        "allocated_area_km2": float(overlap_area),
                    }
                )
    for row in goal_results:
        row["allocated_area_km2"] = goal_allocated_areas[row["id"]]
    lp_objectives = {row["id"]: row for row in result.objectives}
    objective_results = []
    for goal in model.objective_goals:
        value = goal_achieved(goal)
        best = lp_objectives.get(goal["id"], {}).get("best")
        objective_results.append(
            {
                "id": goal["id"],
                "name": goal.get("name", goal["id"]),
                "direction": goal.get("direction"),
                "value_layer_id": goal["_value_layer_id"],
                "outcome_id": goal.get("_outcome_id"),
                "unit": goal.get("_outcome_unit"),
                "period": goal.get("_outcome_period"),
                "weight": goal["_weight"],
                "value": value,
                "best": best,
                "allocated_area_km2": goal_allocated_areas[goal["id"]],
                "share_of_best": value / best
                if best is not None and abs(best) > 1e-12
                else None,
            }
        )
    summary = {
        "status": "optimal"
        if all(row["satisfied"] for row in goal_results)
        else "whole_pixel_gap",
        "lp_cost": result.objective_cost,
        "actual_cost": actual_cost,
        "lp_benefit": result.benefit,
        "lp_goals": result.goals,
        "lp_objectives": result.objectives,
        "goals": goal_results,
        "goal_overlaps": goal_overlaps,
        "objectives": objective_results,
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
    value_layers: Optional[Mapping[str, np.ndarray]] = None,
    intervention_effectiveness: Optional[Mapping[str, np.ndarray]] = None,
    risk_values: Optional[np.ndarray] = None,
    arr_nodata: int = -32768,
    stratum_demands: Optional[Mapping[tuple[int, str], float]] = None,
    compact_fill: Optional[str] = None,
    patch_min_area_km2: float = 1.0,
    pixel_index: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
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
        value_layers=value_layers,
        intervention_effectiveness=intervention_effectiveness,
        risk_values=risk_values,
        arr_nodata=arr_nodata,
        stratum_demands=stratum_demands,
        compact_fill=compact_fill,
        patch_min_area_km2=patch_min_area_km2,
        pixel_index=pixel_index,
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
    value_layers: Optional[Mapping[str, np.ndarray]] = None,
    exclusion_mask: Optional[np.ndarray] = None,
    region_masks: Optional[Mapping[str, np.ndarray]] = None,
    goal_regions: Optional[Sequence[Mapping[str, Any]]] = None,
    risk_values: Optional[np.ndarray] = None,
    intervention_costs: Optional[Mapping[str, np.ndarray]] = None,
    intervention_effectiveness: Optional[Mapping[str, np.ndarray]] = None,
    settings: Optional[Any] = None,
    arr_nodata: int = -32768,
    land_type_nodata: Optional[int] = None,
    killed_callback=None,
    progress_callback=None,
    land_cover_scope: Optional[np.ndarray] = None,
    value_layer_bins: Optional[Mapping[str, int]] = None,
) -> Tuple[dict[str, Any], Optional[str]]:
    """Build units, solve, and write an allocation for aligned raster arrays.

    ``value_layers`` maps value-layer IDs to per-hectare density arrays (NaN for
    nodata). Only layers referenced by a goal are used; pixels lacking a value in
    any of them are ineligible. ``value_layer_bins`` sets independent bin counts
    for those layers. ``exclusion_mask`` marks plan-level exclusions.
    ``intervention_costs`` maps intervention IDs to per-pixel cost multipliers
    (NaN for nodata); each intervention's ``cost_classes`` (default 32) sets
    how finely the optimizer distinguishes its costs.
    """
    run_started = time.monotonic()
    phase_timings: dict[str, float] = {}
    setting_values = _as_mapping(settings) if settings is not None else {}
    compactness = setting_values.get("compactness", True)
    if not isinstance(compactness, bool):
        raise ValueError("compactness must be a boolean.")
    compactness_balance = setting_values.get("compactness_balance", "auto")
    compactness_max_loss = float(
        setting_values.get("compactness_max_loss_percent", 10.0)
    )
    compactness_strength = setting_values.get("compactness_strength")
    if compactness_strength is not None:
        compactness_strength = float(compactness_strength)
    adjacency_mode = "same_intervention"
    compactness_action_weights = setting_values.get("compactness_action_weights")
    compactness_mode = setting_values.get("compactness_mode", "balanced")
    time_limit = setting_values.get("max_run_seconds", 600)
    solver_threads = setting_values.get("threads", 0)
    worker_threads = setting_values.get("worker_threads", 1)
    solver_backend = setting_values.get("solver_backend", "scipy")
    if (
        isinstance(solver_threads, bool)
        or not isinstance(solver_threads, (int, np.integer))
        or not 0 <= solver_threads <= 64
    ):
        raise ValueError("threads must be between zero and 64.")
    if (
        isinstance(worker_threads, bool)
        or not isinstance(worker_threads, (int, np.integer))
        or not 1 <= worker_threads <= 16
    ):
        raise ValueError("worker_threads must be between 1 and 16.")
    compactness_max_candidates = int(
        setting_values.get(
            "compactness_max_candidates", DEFAULT_COMPACTNESS_MAX_CANDIDATES
        )
    )
    compactness_time_limit = setting_values.get("compactness_time_limit_seconds")
    # Reserve some of the budget for writing outputs after optimization.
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
    if exclusion_mask is not None and exclusion_mask.shape != arr.shape:
        raise ValueError("The exclusion mask must match the ARR raster.")
    referenced_layers = {
        _as_mapping(goal).get("value_layer_id")
        for goal in goals
        if not _as_mapping(goal).get("note_only")
    } - {None, ""}
    unknown_layers = referenced_layers - set(value_layers or {})
    if unknown_layers:
        raise ValueError(
            "Targets or objectives reference value layers that were not supplied: "
            f"{sorted(unknown_layers)}"
        )
    unknown_bin_layers = set(value_layer_bins or {}) - set(value_layers or {})
    if unknown_bin_layers:
        raise ValueError(
            f"Class counts reference unknown value layers: {sorted(unknown_bin_layers)}"
        )
    used_value_layers = {
        layer_id: np.asarray(value_layers[layer_id], dtype=np.float64)
        for layer_id in sorted(referenced_layers)
    }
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
        amount = float(goal.get("amount") or 0)
        unit = goal.get("unit", "km2")
        if unit == "ha":
            target_km2 = amount / 100.0
        elif unit == "km2":
            target_km2 = amount
        elif unit == "custom":
            target_km2 = amount * float(goal.get("hectares_per_unit") or 0) / 100.0
        elif unit == "percent_region":
            target_km2 = (
                amount
                / 100.0
                * float(np.sum(pixel_areas_km2[compiled_scope_masks[scope_id]]))
            )
        else:
            target_km2 = 0.0
        if target_km2 > 0:
            scope_goal_regions.append({"region_id": scope_id, "target_km2": target_km2})
    for request in goal_regions or ():
        region_id = request.get("region_id")
        if region_id in (region_masks or {}):
            planning_region_masks.setdefault(region_id, region_masks[region_id])
            scope_goal_regions.append(dict(request))
    if killed_callback and killed_callback():
        raise RuntimeError("Optimization cancelled before planning-unit construction.")
    intervention_costs = {
        intervention_id: np.asarray(costs, dtype=np.float64)
        for intervention_id, costs in (intervention_costs or {}).items()
    }
    intervention_effectiveness = {
        intervention_id: np.asarray(values, dtype=np.float64)
        for intervention_id, values in (intervention_effectiveness or {}).items()
    }
    intervention_ids = {row["id"] for row in scoped_interventions}
    unknown_costs = set(intervention_costs) - intervention_ids
    if unknown_costs:
        raise ValueError(
            f"Cost rasters reference unknown interventions: {sorted(unknown_costs)}"
        )
    unknown_effectiveness = set(intervention_effectiveness) - intervention_ids
    if unknown_effectiveness:
        raise ValueError(
            "Effectiveness rasters reference unknown interventions: "
            f"{sorted(unknown_effectiveness)}"
        )
    risk_bins = setting_values.get(
        "risk_bins", setting_values.get("cost_risk_bins", DEFAULT_VALUE_BINS)
    )
    phase_started = time.monotonic()
    planning_units = build_planning_units(
        arr=arr,
        pixel_areas_km2=pixel_areas_km2,
        land_types=land_types,
        value_layers=used_value_layers,
        region_masks=planning_region_masks,
        goal_regions=scope_goal_regions,
        risk_values=risk_values,
        intervention_costs=intervention_costs,
        intervention_effectiveness=intervention_effectiveness,
        target_cells=int(setting_values.get("planning_unit_target_cells", 500_000)),
        cell_size_km=setting_values.get("planning_unit_size_km"),
        arr_nodata=arr_nodata,
        land_type_nodata=land_type_nodata,
        exclusion_mask=exclusion_mask,
        value_layer_bins={
            layer_id: count
            for layer_id, count in (value_layer_bins or {}).items()
            if layer_id in used_value_layers
        },
        risk_bins=risk_bins,
        max_strata=setting_values.get("max_strata", DEFAULT_MAX_STRATA),
        intervention_cost_bins={
            row["id"]: row.get("cost_classes") or DEFAULT_VALUE_BINS
            for row in scoped_interventions
            if row["id"] in intervention_costs
        },
        intervention_effectiveness_bins={
            row["id"]: row.get("effectiveness_classes") or DEFAULT_VALUE_BINS
            for row in scoped_interventions
            if row["id"] in intervention_effectiveness
        },
        worker_threads=int(setting_values.get("worker_threads", 1)),
    )
    phase_timings["planning_units"] = time.monotonic() - phase_started
    n_units = (
        int(np.max(planning_units.unit_ids) + 1)
        if np.any(planning_units.unit_ids >= 0)
        else 0
    )
    logger.info(
        "Planning units built in %.1f s: %s units and %s strata.",
        phase_timings["planning_units"],
        f"{n_units:,}",
        f"{len(planning_units.strata):,}",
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
    phase_started = time.monotonic()
    model = build_model(
        planning_units.strata,
        scoped_interventions,
        scoped_goals,
        objective=setting_values.get("objective", "min_cost"),
        budget=setting_values.get("budget"),
        region_areas_km2=region_areas,
        combination=setting_values.get("objective_combination", "weighted"),
        tolerance=float(
            setting_values.get("objective_tolerance", DEFAULT_OBJECTIVE_TOLERANCE)
        ),
    )
    phase_timings["lp_model"] = time.monotonic() - phase_started
    matrix_storage_bytes = sum(
        values.nbytes
        for values in (model.matrix.data, model.matrix.indices, model.matrix.indptr)
    )
    lp_numeric_storage_bytes = (
        matrix_storage_bytes + model.rhs.nbytes + model.cost.nbytes
    )
    logger.info(
        "LP model built in %.1f s: %s variables, %s constraints, %s "
        "nonzero coefficients (%.1f MiB numeric storage).",
        phase_timings["lp_model"],
        f"{len(model.variable_records):,}",
        f"{model.matrix.shape[0]:,}",
        f"{model.matrix.nnz:,}",
        lp_numeric_storage_bytes / (1024 * 1024),
    )
    if progress_callback:
        progress_callback(30.0)
    phase_started = time.monotonic()
    result = solve_model(
        model,
        backend=solver_backend,
        time_limit=None if time_limit is None else solve_seconds_left(),
        threads=solver_threads,
        killed_callback=killed_callback,
        progress_callback=lambda pct: (
            progress_callback(30.0 + pct * 0.4) if progress_callback else None
        ),
    )
    phase_timings["lp_solve"] = time.monotonic() - phase_started
    report = {
        "status": result.status,
        "message": result.message,
        "objective": model.objective,
        "solver": result.solver,
        "elapsed_seconds": result.elapsed_seconds,
        "runtime_seconds": phase_timings,
        "memory_bytes": {
            "lp_constraint_matrix": int(matrix_storage_bytes),
            "lp_numeric_arrays": int(lp_numeric_storage_bytes),
        },
        "cost_lp": result.objective_cost,
        "weighted_shortfall_lp": result.weighted_shortfall,
        "benefit_lp": result.benefit,
        "objectives_lp": result.objectives,
        "stages": [
            {"kind": stage["kind"], "name": stage["name"], "value": stage["value"]}
            for stage in result.stages
        ],
        "goals_lp": result.goals,
        "capacity_checks": model.goal_rows.get("_capacities", []),
        "warnings": list(model.warnings),
        "settings": {
            "planning_unit_target_cells": int(
                setting_values.get("planning_unit_target_cells", 500_000)
            ),
            "planning_unit_size_km": setting_values.get("planning_unit_size_km"),
            "compactness_max_candidates": compactness_max_candidates,
            "compactness_mode": compactness_mode,
            "compactness_time_limit_seconds": compactness_time_limit,
            "compactness_mip_gap": DEFAULT_COMPACTNESS_MIP_GAP,
            "write_reserve_seconds": None
            if time_limit is None
            else _write_reserve_seconds(time_limit),
            "solver_backend": solver_backend,
            "threads": solver_threads,
            "worker_threads": worker_threads,
            "compactness": compactness,
            "compactness_balance": compactness_balance,
            "compactness_max_loss_percent": compactness_max_loss,
            "compactness_strength": compactness_strength,
            "compactness_action_weights": compactness_action_weights,
            "objective_combination": model.combination,
            "objective_tolerance": model.tolerance,
            "value_layer_bins": planning_units.value_bins,
            "risk_bins": risk_bins,
            "max_strata": setting_values.get("max_strata", DEFAULT_MAX_STRATA),
            "budget": model.budget,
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
            "excluded_area_km2": planning_units.excluded_area_km2,
            "value_nodata_area_km2": planning_units.value_nodata_area_km2,
            "value_bins": planning_units.value_bins,
        },
    }
    if solver_backend == "scipy" and solver_threads:
        report["warnings"].append(
            "The requested solver thread count is supported only by highspy."
        )
    if result.status != "optimal":
        phase_timings["total"] = time.monotonic() - run_started
        if progress_callback:
            progress_callback(100.0)
        return report, None
    stratum_demands = None
    allocation_pixel_index = None
    if not compactness:
        report["compactness"] = {"mode": "off"}
    else:
        if progress_callback:
            progress_callback(70.0)
        remaining = solve_seconds_left()
        compactness_budget = (
            DEFAULT_COMPACTNESS_TIME_LIMIT
            if compactness_time_limit is None
            else float(compactness_time_limit)
        )
        if remaining is None:
            remaining = compactness_budget
        else:
            remaining = min(remaining, compactness_budget)
        phase_started = time.monotonic()
        compact = improve_compactness(
            planning_units,
            pixel_areas_km2,
            model,
            result,
            scoped_interventions,
            balance=compactness_balance,
            max_loss_percent=compactness_max_loss,
            strength=compactness_strength,
            adjacency_mode=adjacency_mode,
            outer_edge_factor=float(
                setting_values.get("compactness_outer_edge_factor", 1.0)
            ),
            max_candidates=compactness_max_candidates,
            backend=solver_backend,
            time_limit=remaining,
            threads=solver_threads,
            killed_callback=killed_callback,
            mode=compactness_mode,
            action_pair_weights=compactness_action_weights,
        )
        phase_timings["compactness"] = time.monotonic() - phase_started
        stratum_demands = compact.stratum_demands
        allocation_pixel_index = compact.pixel_index
        report["compactness"] = compact.report
        if compact.report.get("exact_solve_skipped"):
            report["warnings"].append(compactness_skipped_warning(compact.report))
        elif compact.report.get("candidate_scope") == "incumbent_neighborhood":
            report["warnings"].append(
                "Spatial refinement searched only the reported neighborhood around "
                "the feasible incumbent; its solver gap does not certify a global "
                "spatial optimum."
            )
    if killed_callback and killed_callback():
        raise RuntimeError("Optimization cancelled before allocation writing.")
    if progress_callback:
        progress_callback(90.0)
    phase_started = time.monotonic()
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
        value_layers=used_value_layers,
        intervention_effectiveness=intervention_effectiveness,
        risk_values=risk_values,
        arr_nodata=arr_nodata,
        stratum_demands=stratum_demands,
        compact_fill=None if not compactness else adjacency_mode,
        patch_min_area_km2=float(setting_values.get("patch_min_area_km2", 1.0)),
        pixel_index=allocation_pixel_index,
    )
    phase_timings["allocation_and_output"] = time.monotonic() - phase_started
    if model.budget is not None:
        allocation_report["unspent_budget"] = max(
            0.0, float(model.budget) - allocation_report["actual_cost"]
        )
    report["allocation"] = allocation_report
    report["status"] = allocation_report["status"]
    phase_timings["total"] = time.monotonic() - run_started
    logger.info(
        "Optimization phase timings (s): %s",
        ", ".join(f"{name}={seconds:.1f}" for name, seconds in phase_timings.items()),
    )
    if progress_callback:
        progress_callback(100.0)
    return report, output_path
