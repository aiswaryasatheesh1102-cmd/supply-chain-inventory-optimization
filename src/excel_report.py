"""Excel workbook for non-coders.

The ``SKU_Policy`` sheet is a live calculator: change a service level, holding rate, lead time or
demand figure (blue cells) and safety stock, reorder point, EOQ and order quantity recalculate.
"""
from __future__ import annotations

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src import config as C

FONT = "Arial"
HDR_FILL = PatternFill("solid", start_color="1757AC")
INPUT_FONT = Font(name=FONT, size=10, color="0000FF")
BASE = Font(name=FONT, size=10)
BOLD = Font(name=FONT, size=10, bold=True)
HDR_FONT = Font(name=FONT, size=10, bold=True, color="FFFFFF")
KEY_FILL = PatternFill("solid", start_color="FFFF00")
THIN = Side(style="thin", color="D9D9D9")


def _header(ws, row, headers, col0=1):
    for j, h in enumerate(headers):
        c = ws.cell(row=row, column=col0 + j, value=h)
        c.font, c.fill = HDR_FONT, HDR_FILL
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[row].height = 32


def _widths(ws, widths):
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w


def _write_table(ws, df: pd.DataFrame, row0: int, fmts: dict[str, str] | None = None, col0: int = 1):
    fmts = fmts or {}
    _header(ws, row0, list(df.columns), col0)
    for i, rec in enumerate(df.itertuples(index=False), start=row0 + 1):
        for j, (col, v) in enumerate(zip(df.columns, rec)):
            c = ws.cell(row=i, column=col0 + j, value=v)
            c.font = BASE
            if col in fmts:
                c.number_format = fmts[col]
    ws.freeze_panes = ws.cell(row=row0 + 1, column=col0)
    return row0 + len(df)


def build(path, summary: dict, best_uniform, snapshot: pd.DataFrame, cls: pd.DataFrame,
          forecast_agg: pd.DataFrame, sc: pd.DataFrame, by_class: pd.DataFrame,
          robustness: pd.DataFrame, sensitivity: pd.DataFrame):
    wb = Workbook()

    # ------------------------------------------------------------ Summary
    ws = wb.active
    ws.title = "Summary"
    cur, opt = summary["current"], summary["optimized"]
    ws["A1"] = "Supply chain & inventory optimization - results summary"
    ws["A1"].font = Font(name=FONT, size=14, bold=True)
    ws["A2"] = ("Synthetic data: 150 SKUs, 13 suppliers, 24 months. Policies designed on year 1, "
                "evaluated out-of-sample on year 2.")
    ws["A2"].font = Font(name=FONT, size=10, italic=True)
    _header(ws, 4, ["Metric (year 2)", "Current rule (14 / 30 days)", "Optimised policy", "Change"])
    rows = [
        ("Average inventory value (Rs)", cur["avg_inventory_value"], opt["avg_inventory_value"], "#,##0"),
        ("Fill rate (units served / demanded)", cur["fill_rate"], opt["fill_rate"], "0.0%"),
        ("In-stock days (avg across SKUs)", cur["in_stock_days_pct"], opt["in_stock_days_pct"], "0.0%"),
        ("Holding cost (Rs)", cur["holding_cost"], opt["holding_cost"], "#,##0"),
        ("Ordering cost (Rs)", cur["ordering_cost"], opt["ordering_cost"], "#,##0"),
        ("Lost-sales margin (Rs)", cur["lost_margin"], opt["lost_margin"], "#,##0"),
        ("Total cost (Rs)", cur["total_cost"], opt["total_cost"], "#,##0"),
        ("Purchase orders placed", cur["n_orders"], opt["n_orders"], "#,##0"),
    ]
    for i, (lab, a, b, fmt) in enumerate(rows, start=5):
        ws.cell(row=i, column=1, value=lab).font = BASE
        ca = ws.cell(row=i, column=2, value=a); ca.number_format = fmt; ca.font = BASE
        cb = ws.cell(row=i, column=3, value=b); cb.number_format = fmt; cb.font = BASE
        d = ws.cell(row=i, column=4)
        if fmt == "0.0%":
            d.value = f"=C{i}-B{i}"; d.number_format = '+0.0%;-0.0%;-'
        else:
            d.value = f"=IF(B{i}=0,0,C{i}/B{i}-1)"; d.number_format = '+0.0%;-0.0%;-'
        d.font = BOLD
    for r in (5, 11):
        for c in range(1, 5):
            ws.cell(row=r, column=c).fill = KEY_FILL
    r0 = 15
    ws.cell(row=r0, column=1, value="Robustness: 20 random lead-time scenarios (year 2)").font = BOLD
    notes = [
        ("Total-cost saving, mean", robustness["cost_saving_pct"].mean(), "0.0%"),
        ("Total-cost saving, worst scenario", robustness["cost_saving_pct"].min(), "0.0%"),
        ("Total-cost saving, best scenario", robustness["cost_saving_pct"].max(), "0.0%"),
        ("Inventory value change, mean", robustness["inventory_change_pct"].mean(), "+0.0%;-0.0%"),
    ]
    for i, (lab, v, fmt) in enumerate(notes, start=r0 + 1):
        ws.cell(row=i, column=1, value=lab).font = BASE
        c = ws.cell(row=i, column=2, value=float(v)); c.number_format = fmt; c.font = BASE
    ws.cell(row=r0 + 6, column=1, value=(
        f"Best single uniform rule found by grid search on a validation window: reorder at {best_uniform[0]} "
        f"days of cover, order {best_uniform[1]} days of demand. Costs: holding {C.HOLDING_RATE:.0%} of unit cost a year, "
        "ordering cost per PO by supplier, lost sale = unit margin.")).font = Font(name=FONT, size=9, italic=True)
    _widths(ws, [44, 28, 22, 12])

    # -------------------------------------------------------- Assumptions
    wa = wb.create_sheet("Assumptions")
    wa["A1"] = "Assumptions (blue = editable input; the SKU_Policy sheet recalculates from these)"
    wa["A1"].font = Font(name=FONT, size=12, bold=True)
    _header(wa, 4, ["ABC class", "Target service level"])
    for i, (k, v) in enumerate(C.SERVICE_LEVEL.items(), start=5):
        wa.cell(row=i, column=1, value=k).font = BASE
        c = wa.cell(row=i, column=2, value=v); c.font, c.number_format, c.fill = INPUT_FONT, "0.0%", KEY_FILL
    wa["A9"] = "Annual holding rate (% of unit cost)"
    wa["A9"].font = BASE
    wa["B9"] = C.HOLDING_RATE
    wa["B9"].font, wa["B9"].number_format, wa["B9"].fill = INPUT_FONT, "0.0%", KEY_FILL
    wa["A11"] = ("Source: assumed values for this synthetic case (typical retail range for holding cost 18-26%). "
                 "Service levels follow common ABC practice: 98% / 95% / 90%.")
    wa["A11"].font = Font(name=FONT, size=9, italic=True)
    _widths(wa, [42, 22])

    # ---------------------------------------------------------- SKU_Policy
    wp = wb.create_sheet("SKU_Policy")
    wp["A1"] = "Per-SKU policy calculator (blue = input data as of start of year 2, black = formulas)"
    wp["A1"].font = Font(name=FONT, size=12, bold=True)
    heads = ["SKU", "Category", "Supplier", "Segment", "ABC class", "Avg daily demand", "Daily demand SD",
             "Lead time mean (d)", "Lead time SD (d)", "Unit cost (Rs)", "Cost per PO (Rs)", "Case pack", "MOQ",
             "Service level", "z-score", "Safety stock (units)", "Reorder point (units)", "EOQ (units)",
             "Order qty (units)", "Safety stock value (Rs)", "Cover at reorder point (days)"]
    _header(wp, 3, heads)
    cost_by_sup = None  # order cost is carried in the snapshot via supplier lookup done by caller
    for i, r in enumerate(snapshot.itertuples(index=False), start=4):
        vals = [r.sku_id, r.category, r.supplier_id, r.segment, r.segment[0], r.avg_daily_demand,
                r.daily_demand_sd, r.lead_time_mean, r.lead_time_sd, r.unit_cost, r.order_cost,
                r.case_pack, r.moq]
        for j, v in enumerate(vals, start=1):
            c = wp.cell(row=i, column=j, value=v)
            c.font = INPUT_FONT if j >= 6 else BASE
            if j in (6, 7, 8, 9):
                c.number_format = "0.00"
            if j in (10, 11):
                c.number_format = "#,##0.00"
        f = {
            14: f"=INDEX(Assumptions!$B$5:$B$7,MATCH(E{i},Assumptions!$A$5:$A$7,0))",
            15: f"=NORMSINV(N{i})",
            16: f"=ROUNDUP(O{i}*SQRT(H{i}*G{i}^2+F{i}^2*I{i}^2),0)",
            17: f"=ROUNDUP(F{i}*H{i}+O{i}*SQRT(H{i}*G{i}^2+F{i}^2*I{i}^2),0)",
            18: f"=SQRT(2*F{i}*365*K{i}/(Assumptions!$B$9*J{i}))",
            19: f"=ROUNDUP(MAX(R{i},M{i})/L{i},0)*L{i}",
            20: f"=P{i}*J{i}",
            21: f"=IF(F{i}=0,0,Q{i}/F{i})",
        }
        fm = {14: "0.0%", 15: "0.00", 16: "#,##0", 17: "#,##0", 18: "#,##0.0", 19: "#,##0",
              20: "#,##0", 21: "0.0"}
        for col, formula in f.items():
            c = wp.cell(row=i, column=col, value=formula)
            c.font, c.number_format = BASE, fm[col]
    wp.freeze_panes = "B4"
    _widths(wp, [11, 17, 9, 9, 9, 12, 12, 12, 12, 12, 12, 9, 8, 10, 9, 12, 12, 10, 12, 14, 12])
    wp.cell(row=len(snapshot) + 6, column=1,
            value="Safety stock = z x sqrt(L x sd_d^2 + d^2 x sd_L^2); ROP = d x L + SS; EOQ = sqrt(2 x annual demand x cost per PO / (holding rate x unit cost)); "
                  "order qty = EOQ rounded up to case pack, at least MOQ.").font = Font(name=FONT, size=9, italic=True)

    # ------------------------------------------------------------ ABC_XYZ
    wc = wb.create_sheet("ABC_XYZ")
    t = cls[["sku_id", "category", "units", "revenue", "rev_share", "cum_share", "abc", "weekly_cv", "xyz", "segment"]]
    _write_table(wc, t, 1, {"units": "#,##0", "revenue": "#,##0", "rev_share": "0.00%", "cum_share": "0.0%",
                            "weekly_cv": "0.00"})
    _widths(wc, [11, 18, 10, 14, 10, 11, 7, 11, 7, 9])

    # ---------------------------------------------------- Forecast_Accuracy
    wf = wb.create_sheet("Forecast_Accuracy")
    t = forecast_agg.reset_index()[["label", "median_wape", "value_weighted_wape", "mean_bias", "improvement_vs_naive"]]
    t.columns = ["Method", "Median SKU WAPE", "Revenue-weighted WAPE", "Mean bias", "Improvement vs naive"]
    _write_table(wf, t, 1, {"Median SKU WAPE": "0.0%", "Revenue-weighted WAPE": "0.0%", "Mean bias": "+0.0%;-0.0%",
                            "Improvement vs naive": "0.0%"})
    _widths(wf, [28, 16, 22, 12, 20])

    # ------------------------------------------------ Policy_Comparison
    wq = wb.create_sheet("Policy_Comparison")
    wq["A1"] = "By ABC class, year 2"
    wq["A1"].font = BOLD
    _write_table(wq, by_class.reset_index(), 2,
                 {c: "#,##0" for c in by_class.columns} | {"fill_current": "0.0%", "fill_optimized": "0.0%"})
    r = 2 + len(by_class) + 4
    wq.cell(row=r - 1, column=1, value="Cost sensitivity: same simulated outcomes re-priced (policies not re-optimised)").font = BOLD
    s = sensitivity.copy()
    _write_table(wq, s, r, {"holding_rate": "0%", "stockout_penalty_mult": "0.0x", "current_cost": "#,##0",
                            "optimized_cost": "#,##0", "saving_pct": "0.0%"})
    wq.freeze_panes = None
    _widths(wq, [16, 18, 18, 18, 18, 18, 18, 16])

    # --------------------------------------------------- Supplier_Scorecard
    wsup = wb.create_sheet("Supplier_Scorecard")
    cols = ["rank", "supplier_id", "supplier_name", "region", "n_pos", "spend", "spend_share", "on_time_pct",
            "avg_lead_time", "lead_time_cv", "in_full_pct", "defect_rate", "score", "tier",
            "safety_stock_value", "ss_share"]
    t = sc.sort_values("rank")[cols]
    _write_table(wsup, t, 1, {"spend": "#,##0", "spend_share": "0.0%", "on_time_pct": "0.0%", "avg_lead_time": "0.0",
                              "lead_time_cv": "0.00", "in_full_pct": "0.0%", "defect_rate": "0.00%", "score": "0.0",
                              "safety_stock_value": "#,##0", "ss_share": "0.0%"})
    _widths(wsup, [6, 11, 26, 10, 8, 14, 11, 11, 12, 12, 11, 11, 8, 11, 16, 10])

    wb.save(path)
