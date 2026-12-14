"""Reporting for LDN Planning Tool results.

Generates:
  - Excel workbook (ARR summary, hotspot ranking, BAU projection, scenario
    balance sheet).
  - JSON report for machine-readable output.
"""

import datetime as dt
import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font

from ... import __version__
from .. import xl

logger = logging.getLogger(__name__)

_bold = Font(bold=True)
_h_align = Alignment(horizontal="center", wrap_text=True)
_c_align = Alignment(horizontal="center")


def _measure_label(row: Dict[str, Any]) -> str:
    outcome_id = row.get("outcome_id")
    if outcome_id:
        detail = f"Outcome: {outcome_id}"
        if row.get("unit"):
            detail += f" ({row['unit']}"
            if row.get("period"):
                detail += f", {row['period']}"
            detail += ")"
        return detail
    layer_id = row.get("value_layer_id")
    return "Area (km²)" if not layer_id else f"Value: {layer_id}"


def load_hotspot_zones(vector_path: str) -> list:
    """Read ranked hotspot features for the tabular report."""
    from osgeo import ogr

    dataset = ogr.Open(str(vector_path), 0)
    if dataset is None:
        raise ValueError(f"Cannot open hotspot results: {vector_path}")
    layer = dataset.GetLayer(0)
    if layer is None:
        raise ValueError(f"Hotspot results contain no layer: {vector_path}")
    zones = []
    for feature in layer:
        zones.append(
            {
                "fid": feature.GetFID(),
                "zone_id": feature.GetField("zone_id")
                if feature.GetFieldIndex("zone_id") >= 0
                else feature.GetFID(),
                "total_pixels": feature.GetField("total_pixels"),
                "deg_pixels": feature.GetField("deg_pixels"),
                "deg_area_km2": feature.GetField("deg_area_km2"),
                "deg_fraction": feature.GetField("deg_fraction"),
                "priority_rank": feature.GetField("priority_rank"),
            }
        )
    return zones


def _hcell(sheet, row, col, val):
    c = sheet.cell(row=row, column=col, value=val)
    c.font = _bold
    c.alignment = _h_align
    c.border = xl.thin_border


def _dcell(sheet, row, col, val, fmt=None):
    c = sheet.cell(row=row, column=col, value=val)
    c.alignment = _c_align
    c.border = xl.thin_border
    if fmt:
        c.number_format = fmt


# ---------------------------------------------------------------------------
# ARR Summary sheet
# ---------------------------------------------------------------------------


def _write_arr_sheet(sheet, arr_summary: Dict[str, Any]) -> None:
    sheet.title = "ARR Summary"
    xl.maybe_add_image_to_sheet("trends_earth_logo_bl_300width.png", sheet)
    sheet.cell(
        row=1, column=1, value="LDN Planning — Avoid/Reduce/Reverse Summary"
    ).font = Font(bold=True, size=14)
    headers = [
        "ARR Class",
        "Area (km²)",
        "% of Total",
    ]
    for col, h in enumerate(headers, 1):
        _hcell(sheet, 4, col, h)

    total = arr_summary.get("total_km2", 1) or 1
    rows = [
        ("Avoid", arr_summary.get("avoid_km2", 0)),
        ("Reduce", arr_summary.get("reduce_km2", 0)),
        ("Reverse", arr_summary.get("reverse_km2", 0)),
    ]
    for r, (label, area) in enumerate(rows, start=5):
        _dcell(sheet, r, 1, label)
        _dcell(sheet, r, 2, round(area, 2), "#,##0.00")
        _dcell(sheet, r, 3, round(100 * area / total, 2), "0.00")

    note_row = 5 + len(rows) + 1
    note = (
        "Note: Only Reverse actions generate counterbalancing gains. "
        "Avoid and Reduce prevent losses but do not generate gains "
        "(Cowie et al. 2018; GPG Addendum 2025)."
    )
    sheet.cell(row=note_row, column=1, value=note).alignment = Alignment(wrap_text=True)
    sheet.column_dimensions["A"].width = 20
    sheet.column_dimensions["B"].width = 16
    sheet.column_dimensions["C"].width = 14


# ---------------------------------------------------------------------------
# Hotspot sheet
# ---------------------------------------------------------------------------


def _write_land_types_sheet(sheet, summary: Dict[str, Any]) -> None:
    sheet.append(["Source layers", ", ".join(summary.get("layer_names", []))])
    sheet.append(["Land types", summary.get("n_land_types", 0)])
    sheet.append(["Total area (km²)", summary.get("total_area_km2", 0.0)])
    sheet.append([])
    sheet.append(
        ["Land type", "Label", "Pixels", "Area (km²)", "Share of area", "Class codes"]
    )
    for cell in sheet[sheet.max_row]:
        cell.font = _bold
    for row in summary.get("land_types", []):
        sheet.append(
            [
                row["land_type_id"],
                row["label"],
                row["pixels"],
                row["area_km2"],
                row["fraction"],
                " / ".join(str(value) for value in row.get("values", [])),
            ]
        )
        sheet.cell(row=sheet.max_row, column=6).data_type = "s"
        sheet.cell(row=sheet.max_row, column=2).data_type = "s"
        sheet.cell(row=sheet.max_row, column=5).number_format = "0.0%"
    sheet.column_dimensions["A"].width = 18
    sheet.column_dimensions["B"].width = 40


def _write_hotspot_sheet(
    sheet, hotspot_zones: Optional[List[Dict[str, Any]]] = None
) -> None:
    sheet.title = "Hotspot Ranking"
    xl.maybe_add_image_to_sheet("trends_earth_logo_bl_300width.png", sheet)
    sheet.cell(row=1, column=1, value="Degradation Hotspot Ranking").font = Font(
        bold=True, size=14
    )
    headers = [
        "Priority Rank",
        "Zone ID",
        "Total Pixels",
        "Degraded Pixels",
        "Degraded Area (km²)",
        "Degraded Fraction (%)",
    ]
    for col, h in enumerate(headers, 1):
        _hcell(sheet, 4, col, h)

    if not hotspot_zones:
        sheet.cell(row=5, column=1, value="No hotspot data available.")
        return

    for row, zone in enumerate(hotspot_zones, start=5):
        _dcell(sheet, row, 1, zone.get("priority_rank"))
        _dcell(sheet, row, 2, zone["zone_id"])
        _dcell(sheet, row, 3, zone.get("total_pixels"))
        _dcell(sheet, row, 4, zone.get("deg_pixels"))
        _dcell(sheet, row, 5, round(zone.get("deg_area_km2", 0), 2), "#,##0.00")
        _dcell(
            sheet,
            row,
            6,
            round(100 * zone.get("deg_fraction", 0), 2),
            "0.00",
        )


# ---------------------------------------------------------------------------
# BAU sheet
# ---------------------------------------------------------------------------


def _write_bau_sheet(sheet, bau_summary: Dict[str, Any]) -> None:
    sheet.title = "BAU Projection"
    xl.maybe_add_image_to_sheet("trends_earth_logo_bl_300width.png", sheet)
    sheet.cell(
        row=1, column=1, value="Business-As-Usual Degradation Projection"
    ).font = Font(bold=True, size=14)

    target_year = bau_summary.get("target_year", "")
    rows = [
        ("Year (start of baseline)", bau_summary.get("year_initial")),
        ("Year (end of baseline / reporting)", bau_summary.get("year_final")),
        ("Projection target year", target_year),
        ("Total land area (km²)", bau_summary.get("total_area_km2")),
        (
            "Degraded area — baseline (km²)",
            bau_summary.get("degraded_area_baseline_km2"),
        ),
        ("Degraded fraction — baseline (%)", bau_summary.get("pct_degraded_baseline")),
        (
            "Degraded area — reporting (km²)",
            bau_summary.get("degraded_area_reporting_km2"),
        ),
        (
            "Degraded fraction — reporting (%)",
            bau_summary.get("pct_degraded_reporting"),
        ),
        (
            "Annual net change in degraded area (km²/yr)",
            bau_summary.get("annual_change_km2"),
        ),
        (
            f"BAU projection {target_year} (km²)",
            bau_summary.get(f"bau_projection_{target_year}_km2"),
        ),
        (
            "LDN target (= baseline degraded area, km²)",
            bau_summary.get("ldntarget_km2"),
        ),
        ("Shortfall above baseline target (km²)", bau_summary.get("shortfall_km2")),
    ]

    _hcell(sheet, 3, 1, "Metric")
    _hcell(sheet, 3, 2, "Value")
    for r, (label, val) in enumerate(rows, start=4):
        sheet.cell(row=r, column=1, value=label).alignment = Alignment(wrap_text=True)
        if isinstance(val, float):
            _dcell(sheet, r, 2, round(val, 2), "#,##0.00")
        else:
            _dcell(sheet, r, 2, val)

    note_row = 4 + len(rows) + 1
    sheet.cell(
        row=note_row,
        column=1,
        value=(
            "LDN frame of reference: the target equals the baseline (no net loss). "
            "Neutrality is the minimum objective; more ambitious targets "
            "(net gain) are encouraged."
        ),
    ).alignment = Alignment(wrap_text=True)
    sheet.column_dimensions["A"].width = 45
    sheet.column_dimensions["B"].width = 20


def _write_bau_zones_sheet(
    sheet, zones, target_year: int, label: str = "Jurisdiction"
) -> None:
    """Per-zone BAU statistics sheet (used for both jurisdictions and land types)."""
    sheet.title = f"BAU by {label}"
    xl.maybe_add_image_to_sheet("trends_earth_logo_bl_300width.png", sheet)
    sheet.cell(
        row=1, column=1, value=f"BAU Projection \u2014 Per-{label} Statistics"
    ).font = Font(bold=True, size=14)
    headers = [
        label,
        "Total Area (km\u00b2)",
        "Degraded \u2014 Baseline (km\u00b2)",
        "Degraded \u2014 Baseline (%)",
        "Degraded \u2014 Reporting (km\u00b2)",
        "Degraded \u2014 Reporting (%)",
        "Annual Change (km\u00b2/yr)",
        f"BAU Projection {target_year} (km\u00b2)",
        "LDN Target (km\u00b2)",
        "Shortfall (km\u00b2)",
    ]
    for col, h in enumerate(headers, 1):
        _hcell(sheet, 4, col, h)

    if not zones:
        sheet.cell(row=5, column=1, value=f"No {label.lower()} data available.")
        return

    proj_key = f"bau_projection_{target_year}_km2"
    for row, z in enumerate(zones, start=5):
        _dcell(sheet, row, 1, z.get("zone_name", ""))
        _dcell(sheet, row, 2, round(z.get("total_area_km2", 0) or 0, 2), "#,##0.00")
        _dcell(
            sheet,
            row,
            3,
            round(z.get("degraded_area_baseline_km2", 0) or 0, 2),
            "#,##0.00",
        )
        _dcell(sheet, row, 4, round(z.get("pct_degraded_baseline", 0) or 0, 2), "0.00")
        v = z.get("degraded_area_reporting_km2")
        _dcell(sheet, row, 5, round(v, 2) if v is not None else "", "#,##0.00")
        v = z.get("pct_degraded_reporting")
        _dcell(sheet, row, 6, round(v, 2) if v is not None else "", "0.00")
        v = z.get("annual_change_km2")
        _dcell(sheet, row, 7, round(v, 3) if v is not None else "", "#,##0.000")
        v = z.get(proj_key)
        _dcell(sheet, row, 8, round(v, 2) if v is not None else "", "#,##0.00")
        _dcell(sheet, row, 9, round(z.get("ldntarget_km2", 0) or 0, 2), "#,##0.00")
        v = z.get("shortfall_km2")
        _dcell(sheet, row, 10, round(v, 2) if v is not None else "", "#,##0.00")

    for col_letter, width in zip(
        "ABCDEFGHIJ", [28, 14, 22, 20, 22, 20, 20, 22, 14, 14]
    ):
        sheet.column_dimensions[col_letter].width = width


# ---------------------------------------------------------------------------
# Scenario sheet
# ---------------------------------------------------------------------------


def _write_scenario_sheet(sheet, scenario_summary: Dict[str, Any]) -> None:
    sheet.title = "Scenario Balance Sheet"
    xl.maybe_add_image_to_sheet("trends_earth_logo_bl_300width.png", sheet)
    sheet.cell(
        row=1, column=1, value="LDN Planning — Scenario Balance Sheet"
    ).font = Font(bold=True, size=14)

    # Totals
    total_start = 5
    totals = [
        (
            "Gains from Reverse (counterbalancing) (km²)",
            scenario_summary.get("gains_km2_reverse", 0),
        ),
        (
            "Avoided losses from Reduce (km²)",
            scenario_summary.get("avoided_losses_km2_reduce", 0),
        ),
        (
            "Avoided losses from Avoid (km²)",
            scenario_summary.get("avoided_losses_km2_avoid", 0),
        ),
        ("Total gains (km²)", scenario_summary.get("total_gains_km2", 0)),
        (
            "Total avoided losses (km²)",
            scenario_summary.get("total_avoided_losses_km2", 0),
        ),
    ]
    _hcell(sheet, total_start, 1, "Summary")
    _hcell(sheet, total_start, 2, "km²")
    for r, (label, val) in enumerate(totals, start=total_start + 1):
        sheet.cell(row=r, column=1, value=label)
        _dcell(sheet, r, 2, round(val, 2), "#,##0.00")

    note_row = total_start + len(totals) + 2
    note = " ".join(
        value
        for value in (
            scenario_summary.get("net_balance_note", ""),
            scenario_summary.get("net_balance_interpretation", ""),
        )
        if value
    )
    sheet.cell(row=note_row, column=1, value=note).alignment = Alignment(wrap_text=True)
    sheet.column_dimensions["A"].width = 40
    sheet.column_dimensions["B"].width = 16


def _write_scenario_breakdown_sheet(
    sheet, title: str, rows: List[Dict[str, Any]], first_col_header: str
) -> None:
    """Per-land-type scenario breakdown sheet."""
    sheet.title = title
    xl.maybe_add_image_to_sheet("trends_earth_logo_bl_300width.png", sheet)
    sheet.cell(row=1, column=1, value=f"LDN Planning — {title}").font = Font(
        bold=True, size=14
    )
    headers = [
        first_col_header,
        "Gains — Reverse (km²)",
        "Avoided Losses — Reduce (km²)",
        "Avoided Losses — Avoid (km²)",
        "Total Gains (km²)",
        "Total Avoided Losses (km²)",
    ]
    for col, h in enumerate(headers, 1):
        _hcell(sheet, 4, col, h)

    if not rows:
        sheet.cell(row=5, column=1, value="No data available.")
        return

    for r, item in enumerate(rows, start=5):
        _dcell(sheet, r, 1, item.get("name", ""))
        _dcell(sheet, r, 2, round(item.get("gains_km2", 0) or 0, 2), "#,##0.00")
        _dcell(
            sheet,
            r,
            3,
            round(item.get("avoided_losses_reduce_km2", 0) or 0, 2),
            "#,##0.00",
        )
        _dcell(
            sheet,
            r,
            4,
            round(item.get("avoided_losses_avoid_km2", 0) or 0, 2),
            "#,##0.00",
        )
        _dcell(sheet, r, 5, round(item.get("total_gains_km2", 0) or 0, 2), "#,##0.00")
        _dcell(
            sheet,
            r,
            6,
            round(item.get("total_avoided_losses_km2", 0) or 0, 2),
            "#,##0.00",
        )
    sheet.cell(
        row=6 + len(rows),
        column=1,
        value=(
            "Projected effects only; avoided-loss estimates are upper bounds and "
            "do not establish like-for-like LDN achievement."
        ),
    ).alignment = Alignment(wrap_text=True)

    note_row = 5 + len(rows) + 1
    sheet.cell(
        row=note_row,
        column=1,
        value=(
            "Only Reverse gains count toward LDN counterbalancing; Avoid/Reduce "
            "are avoided losses (upper bound). Per-land-type accounting mirrors "
            "the GPG Addendum 'like for like' principle."
        ),
    ).alignment = Alignment(wrap_text=True)
    for col_letter, width in zip("ABCDEF", [30, 20, 26, 26, 18, 24]):
        sheet.column_dimensions[col_letter].width = width


def _write_projection_summary_sheet(sheet, projection: Dict[str, Any]) -> None:
    """BAU-vs-scenario comparison over the planning horizon."""
    sheet.title = "BAU vs Scenario"
    xl.maybe_add_image_to_sheet("trends_earth_logo_bl_300width.png", sheet)
    sheet.cell(row=1, column=1, value="LDN Planning — BAU vs Scenario").font = Font(
        bold=True, size=14
    )

    target_year = projection.get("target_year", "")
    rows = [
        ("Baseline degraded area (km²)", projection.get("degraded_area_baseline_km2")),
        (
            "Reporting degraded area (km²)",
            projection.get("degraded_area_reporting_km2"),
        ),
        (f"BAU projection {target_year} (km²)", projection.get("bau_projection_km2")),
        ("LDN target (= baseline, km²)", projection.get("ldntarget_km2")),
        ("Scenario gains — Reverse (km²)", projection.get("scenario_gains_km2")),
        (
            "Scenario avoided losses — Avoid+Reduce (km²)",
            projection.get("scenario_avoided_losses_km2"),
        ),
        (
            "Total scenario contribution (km²)",
            projection.get("scenario_contribution_km2"),
        ),
        (
            f"Scenario-adjusted degraded area {target_year} (km²)",
            projection.get("scenario_degraded_km2"),
        ),
        ("BAU shortfall above target (km²)", projection.get("bau_shortfall_km2")),
        (
            "Remaining shortfall after scenario (km²)",
            projection.get("remaining_shortfall_km2"),
        ),
        ("Shortfall gap closed (%)", projection.get("gap_closed_pct")),
        (
            "Simplified aggregate neutrality indicator (not like-for-like)",
            projection.get("neutral"),
        ),
    ]
    _hcell(sheet, 3, 1, "Metric")
    _hcell(sheet, 3, 2, "Value")
    for r, (label, val) in enumerate(rows, start=4):
        sheet.cell(row=r, column=1, value=label).alignment = Alignment(wrap_text=True)
        if isinstance(val, bool):
            _dcell(sheet, r, 2, "Yes" if val else "No")
        elif isinstance(val, float):
            _dcell(sheet, r, 2, round(val, 2), "#,##0.00")
        else:
            _dcell(sheet, r, 2, val)

    note_row = 4 + len(rows) + 1
    sheet.cell(
        row=note_row, column=1, value=projection.get("note", "")
    ).alignment = Alignment(wrap_text=True)
    sheet.column_dimensions["A"].width = 48
    sheet.column_dimensions["B"].width = 20

    # Optional per-jurisdiction neutrality table
    by_jurisdiction = projection.get("by_jurisdiction") or []
    if by_jurisdiction:
        start = note_row + 2
        headers = [
            "Jurisdiction",
            f"BAU Projection {target_year} (km\u00b2)",
            "LDN Target (km\u00b2)",
            "Scenario Contribution (km\u00b2)",
            f"Scenario-Adjusted {target_year} (km\u00b2)",
            "Gap Closed (%)",
            "Aggregate-neutrality indicator (not like-for-like)",
        ]
        for col, h in enumerate(headers, 1):
            _hcell(sheet, start, col, h)
        for r, z in enumerate(by_jurisdiction, start=start + 1):
            _dcell(sheet, r, 1, z.get("zone_name", ""))
            _dcell(sheet, r, 2, round(z.get("bau_projection_km2", 0), 2), "#,##0.00")
            _dcell(sheet, r, 3, round(z.get("ldntarget_km2", 0), 2), "#,##0.00")
            _dcell(
                sheet,
                r,
                4,
                round(z.get("scenario_contribution_km2", 0), 2),
                "#,##0.00",
            )
            _dcell(sheet, r, 5, round(z.get("scenario_degraded_km2", 0), 2), "#,##0.00")
            _dcell(sheet, r, 6, round(z.get("gap_closed_pct", 0), 1), "0.0")
            _dcell(sheet, r, 7, "Yes" if z.get("neutral") else "No")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _percent(fraction: Optional[float]) -> Optional[float]:
    if fraction is None or not math.isfinite(float(fraction)):
        return None
    return 100.0 * float(fraction)


def save_ldn_planning_excel(
    output_path: Path,
    arr_summary: Optional[Dict[str, Any]] = None,
    hotspot_zones: Optional[List[Dict[str, Any]]] = None,
    bau_summary: Optional[Dict[str, Any]] = None,
    scenario_summary: Optional[Dict[str, Any]] = None,
    projection_summary: Optional[Dict[str, Any]] = None,
    saved_plan_comparison: Optional[Dict[str, Any]] = None,
    land_types_summary: Optional[Dict[str, Any]] = None,
    optimization_summary: Optional[Dict[str, Any]] = None,
) -> None:
    """Save LDN Planning results to an Excel workbook.

    Only sheets for which data are provided are written.
    """
    wb = Workbook()
    first = True

    def _next_sheet(title: str):
        nonlocal first
        if first:
            ws = wb.active
            ws.title = title
            first = False
            return ws
        return wb.create_sheet(title)

    if arr_summary is not None:
        _write_arr_sheet(_next_sheet("ARR Summary"), arr_summary)
    if optimization_summary is not None:
        ws = _next_sheet("LDN Plan")
        ws.append(["Optimization status", optimization_summary.get("status")])
        ws.append(["Objective", optimization_summary.get("objective")])
        ws.append(["Solver", optimization_summary.get("solver")])
        ws.append(["LP cost", optimization_summary.get("cost_lp")])
        allocation = optimization_summary.get("allocation") or {}
        ws.append(["Actual cost", allocation.get("actual_cost")])
        budget = (optimization_summary.get("settings") or {}).get("budget")
        if budget is not None:
            ws.append(["Budget", budget])
            ws.append(["Unspent budget", allocation.get("unspent_budget")])
        ws.append(["Whole-pixel feasible", allocation.get("whole_pixel_feasible")])
        units = optimization_summary.get("planning_units") or {}
        ws.append(["Excluded area (km²)", units.get("excluded_area_km2")])
        ws.append(["Area without value data (km²)", units.get("value_nodata_area_km2")])
        compactness = optimization_summary.get("compactness") or {}
        if compactness:
            ws.append(["Compactness mode", compactness.get("mode")])
        if compactness.get("mode", "off") != "off":
            ws.append(["Compactness method", compactness.get("method")])
            ws.append(
                [
                    "Exact compactness solve",
                    "Skipped" if compactness.get("exact_solve_skipped") else "Used",
                ]
            )
            ws.append(
                [
                    "Compactness solver status",
                    compactness.get("milp_status", "not run"),
                ]
            )
            ws.append(
                [
                    "Compactness optimality gap achieved (%)",
                    _percent(compactness.get("milp_gap")),
                ]
            )
            ws.append(
                [
                    "Compactness optimality gap target (%)",
                    _percent(compactness.get("mip_rel_gap_target")),
                ]
            )
            ws.append(["Compactness note", compactness.get("reason")])
            if compactness.get("strength") is not None:
                ws.append(["Compactness balance", compactness.get("balance")])
                ws.append(
                    ["Compactness penalty strength (λ)", compactness.get("strength")]
                )
                ws.append(
                    [
                        "Maximum primary-objective loss (%)",
                        compactness.get("maximum_loss_percent"),
                    ]
                )
                ws.append(
                    [
                        "Actual primary-objective loss (%)",
                        compactness.get("primary_loss_percent"),
                    ]
                )
                ws.append(
                    [
                        "Boundary reduction (%)",
                        compactness.get("boundary_reduction_percent"),
                    ]
                )
                objective_name = compactness.get("primary_objective")
                if objective_name in ("cost", "benefit"):
                    outcome = (
                        "increased cost"
                        if objective_name == "cost"
                        else "reduced benefit"
                    )
                    loss = compactness.get("primary_loss_percent")
                    boundary_reduction = compactness.get("boundary_reduction_percent")
                    if loss is not None and boundary_reduction is not None:
                        ws.append(
                            [
                                "Compactness summary",
                                (
                                    f"Reduced total edge length by "
                                    f"{float(boundary_reduction):.1f}% and "
                                    f"{outcome} by {float(loss):.1f}%."
                                ),
                            ]
                        )
                for point in compactness.get("tradeoff_points") or []:
                    ws.append(
                        [
                            "Compactness trade-off",
                            point.get("label"),
                            point.get("primary_value"),
                            point.get("loss"),
                            point.get("boundary_km"),
                        ]
                    )
        for warning in optimization_summary.get("warnings") or []:
            ws.append(["Warning", warning])
        ws.append([])
        ws.append(
            [
                "Target or objective",
                "Measure",
                "Accounting",
                "Applies to",
                "Direction",
                "Target",
                "Denominator",
                "Achieved",
                "Shortfall",
                "Allocated area (km²)",
                "Satisfied",
            ]
        )
        goal_scopes = (optimization_summary.get("scope_labels") or {}).get(
            "goals"
        ) or {}
        for row in allocation.get("goals", optimization_summary.get("goals_lp", [])):
            denominator = row.get("denominator_area_km2")
            if denominator is None:
                denominator = row.get("denominator_value")
            applies_to = (
                goal_scopes.get(row.get("id"), {}).get("applies_to", {}).get("summary")
                or "Whole area"
            )
            ws.append(
                [
                    row.get("name", row.get("id")),
                    _measure_label(row),
                    row.get("counting"),
                    applies_to,
                    row.get("direction"),
                    row.get("target"),
                    denominator,
                    row.get("achieved"),
                    row.get("shortfall"),
                    row.get("allocated_area_km2"),
                    row.get("satisfied"),
                ]
            )
        overlaps = allocation.get("goal_overlaps") or []
        if overlaps:
            ws.append([])
            ws.append(
                [
                    "Shared allocation across targets and objectives",
                    "Allocated area (km²)",
                ]
            )
            for overlap in overlaps:
                ws.append(
                    [
                        " · ".join(overlap.get("goal_ids") or []),
                        overlap.get("allocated_area_km2"),
                    ]
                )
        objectives = allocation.get(
            "objectives", optimization_summary.get("objectives_lp", [])
        )
        if objectives:
            ws.append([])
            ws.append(
                [
                    "Objective",
                    "Measure",
                    "Direction",
                    "Weight",
                    "Achieved",
                    "Best possible",
                    "Share of best",
                ]
            )
            for row in objectives:
                ws.append(
                    [
                        row.get("name", row.get("id")),
                        _measure_label(row),
                        row.get("direction"),
                        row.get("weight"),
                        row.get("value"),
                        row.get("best"),
                        row.get("share_of_best"),
                    ]
                )
        # Goal and layer names are user text; never let them become formulas.
        for cells in ws.iter_rows():
            for cell in cells:
                if isinstance(cell.value, str):
                    cell.data_type = "s"
    if land_types_summary is not None:
        _write_land_types_sheet(_next_sheet("Land Types"), land_types_summary)
    if hotspot_zones is not None:
        _write_hotspot_sheet(_next_sheet("Hotspot Ranking"), hotspot_zones)
    if bau_summary is not None:
        _write_bau_sheet(_next_sheet("BAU Projection"), bau_summary)
        bau_land_types = bau_summary.get("land_types_bau")
        if bau_land_types:
            _write_bau_zones_sheet(
                _next_sheet("BAU by Land Type"),
                bau_land_types,
                bau_summary.get("target_year", ""),
                label="Land Type",
            )
        bau_jurisdictions = bau_summary.get("jurisdictions")
        if bau_jurisdictions:
            _write_bau_zones_sheet(
                _next_sheet("BAU by Jurisdiction"),
                bau_jurisdictions,
                bau_summary.get("target_year", ""),
                label="Jurisdiction",
            )
    if scenario_summary is not None:
        _write_scenario_sheet(_next_sheet("Scenario Balance Sheet"), scenario_summary)
        by_land_type = scenario_summary.get("by_land_type")
        if by_land_type:
            _write_scenario_breakdown_sheet(
                _next_sheet("Scenario by Land Type"),
                "Scenario by Land Type",
                by_land_type,
                "Land Type",
            )
        by_jurisdiction = scenario_summary.get("by_jurisdiction")
        if by_jurisdiction:
            _write_scenario_breakdown_sheet(
                _next_sheet("Scenario by Jurisdiction"),
                "Scenario by Jurisdiction",
                by_jurisdiction,
                "Jurisdiction",
            )
    if projection_summary is not None:
        _write_projection_summary_sheet(
            _next_sheet("BAU vs Scenario"), projection_summary
        )
    if saved_plan_comparison is not None:
        sheet = _next_sheet("Saved plan comparison")
        sheet.append(["Metric", "Previous", "Current", "Difference"])
        for row in saved_plan_comparison["metrics"]:
            sheet.append(
                [row[key] for key in ("metric", "previous", "current", "difference")]
            )
        sheet.append([saved_plan_comparison["note"]])

    try:
        wb.save(str(output_path))
        logger.info("LDN Planning table saved to %s", output_path)
    except OSError as error:
        raise RuntimeError(
            f"Could not save LDN Planning table to {output_path}. "
            "Check that the file is accessible and not already open."
        ) from error


def save_ldn_planning_json(
    output_path: Path,
    task_name: str = "LDN Planning",
    arr_summary: Optional[Dict[str, Any]] = None,
    hotspot_summary: Optional[Dict[str, Any]] = None,
    bau_summary: Optional[Dict[str, Any]] = None,
    scenario_summary: Optional[Dict[str, Any]] = None,
    projection_summary: Optional[Dict[str, Any]] = None,
    extra_data: Optional[Dict[str, Any]] = None,
    land_types_summary: Optional[Dict[str, Any]] = None,
    optimization_summary: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Save LDN Planning results to a JSON file and return the report dict."""
    report = {
        "task_name": task_name,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "te_algorithms_version": __version__,
        "arr": arr_summary,
        "hotspots": hotspot_summary,
        "bau": bau_summary,
        "scenario": scenario_summary,
        "projection": projection_summary,
        "optimization": optimization_summary,
    }
    if land_types_summary is not None:
        report["land_types"] = land_types_summary
    if extra_data is not None:
        report.update(extra_data)
    output_path = Path(output_path)
    try:
        output_path.write_text(
            json.dumps(
                report,
                default=str if extra_data is None else None,
                indent=2,
                allow_nan=extra_data is None,
            ),
            encoding="utf-8",
        )
        logger.info("LDN Planning JSON saved to %s", output_path)
    except OSError as error:
        raise RuntimeError(
            f"Could not save LDN Planning JSON to {output_path}."
        ) from error
    return report
