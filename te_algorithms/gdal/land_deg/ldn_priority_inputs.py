"""Preview calculations for LDN prioritization."""

import math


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
