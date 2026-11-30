"""Preview calculations for LDN prioritization."""

import math
from typing import Optional

import numpy as np

from ..util import sampled_raster_values


def land_cover_legend_classes(nesting) -> list[dict]:
    """Return the selected land-cover nesting's child classes for scoring UIs."""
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


def land_cover_category_scores(nesting, preferences) -> dict[str, float]:
    """Validate class preferences against a stored legend and normalize its keys."""
    valid_codes = {item["code"] for item in land_cover_legend_classes(nesting)}
    scores = {}
    for code, score in preferences.items():
        if isinstance(code, bool):
            raise ValueError(f"Invalid land-cover class code: {code!r}.")
        try:
            numeric_code = int(code)
            numeric_score = float(score)
        except (TypeError, ValueError) as error:
            raise ValueError("Land-cover codes and scores must be numeric.") from error
        if str(numeric_code) != str(code) and not isinstance(code, int):
            raise ValueError(f"Invalid land-cover class code: {code!r}.")
        if numeric_code not in valid_codes:
            raise ValueError(
                f"Land-cover class code {numeric_code} is not in the legend."
            )
        if not math.isfinite(numeric_score) or not 0 <= numeric_score <= 1:
            raise ValueError("Land-cover class scores must be finite values in [0, 1].")
        scores[str(numeric_code)] = numeric_score
    return scores


def estimate_selection(
    score_path: str,
    band_index: int,
    mode: str,
    threshold: float,
    area_km2: float,
    scored_area_km2: Optional[float],
) -> dict:
    """Estimate selection size from sampled scores; the final run remains exact."""
    sample = sampled_raster_values(score_path, band_index)
    values = sample["values"]
    if values.size == 0:
        return {"has_scores": False, "sampled": sample["sampled"]}
    result: dict = {
        "has_scores": True,
        "sampled": True,
        "scored_area_km2": scored_area_km2,
    }
    if mode == "threshold":
        fraction = float(np.count_nonzero(values >= threshold)) / values.size
        result["selected_fraction"] = fraction
        if scored_area_km2 is not None:
            result["selected_area_km2"] = fraction * scored_area_km2
    else:
        if scored_area_km2 is None or scored_area_km2 <= 0:
            result["selected_fraction"] = None
        elif area_km2 >= scored_area_km2:
            result["selected_fraction"] = 1.0
            result["selected_area_km2"] = scored_area_km2
            result["binding_score"] = None
        else:
            fraction = area_km2 / scored_area_km2
            result["selected_fraction"] = fraction
            result["selected_area_km2"] = area_km2
            result["binding_score"] = float(np.quantile(values, 1 - fraction))
    return result
