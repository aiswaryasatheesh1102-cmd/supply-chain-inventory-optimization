"""Static PNG charts (matplotlib).

Style rules: one axis per chart, thin marks, recessive grid, direct labels, text in neutral
inks (never the series colour), blue as the single accent and grey for the baseline.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = {"A": "#1757ac", "B": "#338ced", "C": "#84b9f3"}          # ordinal blue ramp
SEQ_HEAT = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e"]


def _style(ax, grid_axis="y"):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _title(fig, title, sub=None):
    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=13, fontweight="bold", color=INK)
    if sub:
        fig.text(0.01, 0.985 - 0.055, sub, ha="left", va="top", fontsize=9.5, color=INK2)


def _save(fig, name):
    C.CHART_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.CHART_DIR / name, dpi=160, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------------ 1. Pareto
def pareto(cls: pd.DataFrame):
    n = len(cls)
    x = np.arange(1, n + 1) / n * 100
    y = cls["cum_share"].to_numpy() * 100
    n80 = int((cls["abc"] == "A").sum())
    n95 = int((cls["abc"].isin(["A", "B"])).sum())

    fig, ax = plt.subplots(figsize=(8.2, 5), facecolor="white")
    fig.subplots_adjust(top=0.82, left=0.09, right=0.97, bottom=0.12)
    _title(fig, "A small share of SKUs drives most of the revenue",
           "Cumulative share of year-1 revenue, SKUs ranked from highest to lowest revenue")
    ax.plot(np.r_[0, x], np.r_[0, y], color=BLUE, linewidth=2)
    for share, cnt, cls_ in ((80, n80, "A"), (95, n95, "B")):
        px = cnt / n * 100
        ax.plot([px, px], [0, share], color=GREY, linewidth=1, linestyle=(0, (3, 3)))
        ax.plot([0, px], [share, share], color=GREY, linewidth=1, linestyle=(0, (3, 3)))
        ax.scatter([px], [share], s=36, color=BLUE, zorder=3, edgecolor="white", linewidth=1.5)
    ax.annotate(f"{n80} SKUs ({n80 / n:.0%})\n= 80% of revenue\n(class A)", (n80 / n * 100, 80),
                xytext=(n80 / n * 100 + 4, 40), fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.annotate(f"{n95} SKUs ({n95 / n:.0%}) = 95%\n(A + B)", (n95 / n * 100, 95),
                xytext=(n95 / n * 100 + 6, 80), fontsize=9.5, color=INK,
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.8))
    ax.text(97, 8, f"Class C: {n - n95} SKUs,\n{100 - 95}% of revenue", ha="right", fontsize=9.5, color=INK2)
    ax.set_xlim(0, 100); ax.set_ylim(0, 102)
    ax.set_xlabel("% of SKUs (ranked by revenue)", color=INK2, fontsize=9.5)
    ax.set_ylabel("Cumulative % of revenue", color=INK2, fontsize=9.5)
    _style(ax, "y")
    _save(fig, "01_pareto_abc.png")


# ------------------------------------------------------------- 2. ABC-XYZ matrix
def abc_xyz_matrix(cnt: pd.DataFrame, share: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.4, 5), facecolor="white")
    fig.subplots_adjust(top=0.80, left=0.13, right=0.97, bottom=0.12)
    _title(fig, "ABC-XYZ segmentation: value vs demand predictability",
           "Cell = number of SKUs; below it, the share of year-1 revenue")
    vals = cnt.to_numpy()
    mx = max(vals.max(), 1)
    for i, a in enumerate("ABC"):
        for j, z in enumerate("XYZ"):
            v = int(cnt.loc[a, z])
            shade = SEQ_HEAT[min(int(v / mx * 5.99), 5)] if v else "#f4f4f4"
            ax.add_patch(plt.Rectangle((j, 2 - i), 0.97, 0.97, color=shade))
            dark = shade in SEQ_HEAT[3:]
            ax.text(j + 0.485, 2 - i + 0.58, str(v), ha="center", va="center", fontsize=18,
                    fontweight="bold", color="white" if dark else INK)
            ax.text(j + 0.485, 2 - i + 0.25, f"{share.loc[a, z]:.1%} of revenue", ha="center",
                    va="center", fontsize=9, color="white" if dark else INK)
    ax.set_xlim(0, 3); ax.set_ylim(0, 3)
    ax.set_xticks([0.485, 1.485, 2.485]); ax.set_xticklabels(["X  stable", "Y  variable", "Z  erratic"])
    ax.set_yticks([2.485, 1.485, 0.485]); ax.set_yticklabels(["A  top 80%", "B  next 15%", "C  last 5%"])
    ax.xaxis.tick_top(); ax.tick_params(length=0, labelsize=10, colors=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    _save(fig, "02_abc_xyz_matrix.png")


# ------------------------------------------------------------- 3. Forecast accuracy
def forecast_accuracy(agg: pd.DataFrame):
    a = agg.sort_values("value_weighted_wape", ascending=False)
    best = a["value_weighted_wape"].idxmin()
    fig, ax = plt.subplots(figsize=(8.2, 4.3), facecolor="white")
    fig.subplots_adjust(top=0.78, left=0.27, right=0.95, bottom=0.14)
    _title(fig, "Seasonality-aware smoothing forecasts best",
           "One-week-ahead error, last 13 weeks, revenue-weighted WAPE (lower is better)")
    colors = [BLUE if m == best else GREY for m in a.index]
    bars = ax.barh(a["label"], a["value_weighted_wape"] * 100, color=colors, height=0.55)
    for b, (m, r) in zip(bars, a.iterrows()):
        txt = f"{r['value_weighted_wape']:.1%}"
        if m != "naive":
            txt += f"   ({r['improvement_vs_naive']:.0%} better than naive)"
        ax.text(b.get_width() + 0.3, b.get_y() + b.get_height() / 2, txt, va="center", fontsize=9.5, color=INK)
    ax.set_xlim(0, a["value_weighted_wape"].max() * 100 * 1.65)
    ax.set_xlabel("Weighted absolute percentage error (%)", color=INK2, fontsize=9.5)
    _style(ax, "x")
    ax.tick_params(axis="y", labelsize=10, colors=INK)
    _save(fig, "03_forecast_accuracy.png")


# ------------------------------------------------------------- 4. Policy comparison
def policy_comparison(summary: dict):
    cur, opt = summary["current"], summary["optimized"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 5), facecolor="white",
                                 gridspec_kw=dict(width_ratios=[1, 1.15]))
    fig.subplots_adjust(top=0.80, left=0.07, right=0.97, bottom=0.14, wspace=0.28)
    _title(fig, "Optimised policy: less stock, fewer stockouts, lower total cost",
           "Out-of-sample year 2, same demand and same lead-time draws for both policies")

    # panel 1: average inventory value
    vals = [cur["avg_inventory_value"] / 1e5, opt["avg_inventory_value"] / 1e5]
    bars = a1.bar(["Current rule\n(14 / 30 days)", "Optimised\npolicy"], vals, color=[GREY, BLUE], width=0.5)
    for b, v in zip(bars, vals):
        a1.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"Rs {v:,.0f} lakh", ha="center",
                fontsize=10, color=INK)
    chg = opt["avg_inventory_value"] / cur["avg_inventory_value"] - 1
    a1.set_title(f"Average inventory value ({chg:+.0%})", loc="left", fontsize=10.5, color=INK)
    a1.set_ylim(0, max(vals) * 1.15); a1.set_ylabel("Rs lakh", color=INK2, fontsize=9.5)
    _style(a1, "y")

    # panel 2: stacked annual cost
    comps = [("holding_cost", "Holding", BLUE), ("ordering_cost", "Ordering", ORANGE),
             ("lost_margin", "Lost sales (margin)", AQUA)]
    labels = ["Current rule", "Optimised policy"]
    for k, (name, lab, col) in enumerate(comps):
        base = [sum(s[c[0]] for c in comps[:k]) / 1e5 for s in (cur, opt)]
        v = [s[name] / 1e5 for s in (cur, opt)]
        bars = a2.bar(labels, v, bottom=base, color=col, width=0.5, edgecolor="white", linewidth=2, label=lab)
        for b, vv, bb in zip(bars, v, base):
            if vv > 6:
                a2.text(b.get_x() + b.get_width() / 2, bb + vv / 2, f"{vv:,.0f}", ha="center", va="center",
                        fontsize=9, color="white")
    tot = [cur["total_cost"] / 1e5, opt["total_cost"] / 1e5]
    for i, t in enumerate(tot):
        a2.text(i, t + max(tot) * 0.02, f"Rs {t:,.0f} lakh", ha="center", fontsize=10, color=INK, fontweight="bold")
    sav = 1 - opt["total_cost"] / cur["total_cost"]
    a2.set_title(f"Annual cost (Rs lakh), {sav:.0%} lower", loc="left", fontsize=10.5, color=INK)
    a2.set_ylim(0, max(tot) * 1.15)
    a2.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK2)
    _style(a2, "y")
    _save(fig, "04_policy_comparison.png")


# ------------------------------------------------------------- 5. By ABC class
def by_class(table: pd.DataFrame):
    """table: index ABC class, columns inv_current, inv_optimized (Rs lakh)."""
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor="white")
    fig.subplots_adjust(top=0.80, left=0.09, right=0.97, bottom=0.13)
    _title(fig, "Where the saving comes from: class A stock falls, class C carries a little more",
           "Average inventory value by ABC class, year 2 (Rs lakh)")
    x = np.arange(len(table)); w = 0.34
    b1 = ax.bar(x - w / 2 - 0.01, table["inv_current"], w, color=GREY, label="Current rule", edgecolor="white", linewidth=2)
    b2 = ax.bar(x + w / 2 + 0.01, table["inv_optimized"], w, color=BLUE, label="Optimised policy", edgecolor="white", linewidth=2)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + table.to_numpy().max() * 0.015,
                    f"{b.get_height():,.0f}", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([f"Class {c}" for c in table.index], fontsize=10, color=INK)
    ax.set_ylim(0, table.to_numpy().max() * 1.15)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK2)
    _style(ax, "y")
    _save(fig, "05_inventory_by_class.png")


# ------------------------------------------------------------- 6. Supplier scorecard
def supplier_scorecard(sc: pd.DataFrame):
    s = sc.sort_values("score")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 5.6), facecolor="white",
                                 gridspec_kw=dict(width_ratios=[1.05, 1]))
    fig.subplots_adjust(top=0.82, left=0.2, right=0.97, bottom=0.12, wspace=0.55)
    _title(fig, "Unreliable suppliers force the most safety stock",
           "Left: composite score (0-100) from on-time, in-full, defects, lead-time variability, lead time.  "
           "Right: share of purchase spend vs share of safety-stock value")
    col = {"Preferred": BLUE, "Watch": "#84b9f3", "At risk": ORANGE}
    labels = [f"{r.supplier_name}" for r in s.itertuples()]
    bars = a1.barh(labels, s["score"], color=[col[t] for t in s["tier"]], height=0.6)
    for b, r in zip(bars, s.itertuples()):
        a1.text(b.get_width() + 1.2, b.get_y() + b.get_height() / 2, f"{r.score:.0f}  {r.tier}", va="center",
                fontsize=9, color=INK)
    a1.set_xlim(0, 125)
    _style(a1, "x"); a1.tick_params(axis="y", labelsize=9, colors=INK)

    y = np.arange(len(s)); h = 0.36
    a2.barh(y + h / 2 + 0.01, s["spend_share"] * 100, h, color=GREY, label="Share of spend", edgecolor="white", linewidth=1.5)
    a2.barh(y - h / 2 - 0.01, s["ss_share"] * 100, h, color=BLUE, label="Share of safety-stock value", edgecolor="white", linewidth=1.5)
    a2.set_yticks(y); a2.set_yticklabels([])
    a2.set_xlabel("%", color=INK2, fontsize=9.5)
    a2.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK2)
    _style(a2, "x")
    _save(fig, "06_supplier_scorecard.png")


# ------------------------------------------------------------- 7. SKU trace
def sku_trace(sku_id: str, label: str, cur_trace: dict, opt_trace: dict, start_date: pd.Timestamp):
    n = len(cur_trace["on_hand"])
    dates = pd.date_range(start_date, periods=n)
    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor="white")
    fig.subplots_adjust(top=0.80, left=0.07, right=0.84, bottom=0.12)
    _title(fig, f"Example SKU {sku_id}: stock level over year 2",
           f"{label}. End-of-day units on hand; flat segments at zero are lost sales")
    ax.plot(dates, cur_trace["on_hand"], color=GREY, linewidth=1.4)
    ax.plot(dates, opt_trace["on_hand"], color=BLUE, linewidth=1.4)
    ax.text(dates[-1] + pd.Timedelta(days=4), max(cur_trace["on_hand"][-1], 90), "Current rule", color=INK2, fontsize=9.5, va="bottom")
    ax.text(dates[-1] + pd.Timedelta(days=4), opt_trace["on_hand"][-1], "Optimised", color=INK, fontsize=9.5, va="center")
    ax.set_ylabel("Units on hand", color=INK2, fontsize=9.5)
    ax.set_ylim(bottom=0)
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    _style(ax, "y")
    _save(fig, "07_sku_stock_trace.png")
