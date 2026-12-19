"""Supplier performance scorecard built from the purchase-order log.

Metrics per supplier
    on_time_pct     share of POs received within the quoted lead time
    avg_lead_time   mean actual lead time (days)
    lead_time_cv    sd / mean of actual lead time  (predictability)
    in_full_pct     share of POs received at >= 98% of the ordered quantity
    defect_rate     defective units / units received
Composite score = weighted min-max score (0-100); weights below.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_io import Data

WEIGHTS = {"on_time_pct": 0.35, "in_full_pct": 0.25, "defect_rate": 0.15,
           "lead_time_cv": 0.15, "avg_lead_time": 0.10}
HIGHER_IS_BETTER = {"on_time_pct": True, "in_full_pct": True, "defect_rate": False,
                    "lead_time_cv": False, "avg_lead_time": False}


def _minmax(s: pd.Series, higher_better: bool) -> pd.Series:
    rng = s.max() - s.min()
    z = (s - s.min()) / rng if rng else pd.Series(1.0, index=s.index)
    return z if higher_better else 1 - z


def scorecard(data: Data, policy_snapshot: pd.DataFrame | None = None) -> pd.DataFrame:
    po = data.pos.merge(data.skus[["unit_cost"]], left_on="sku_id", right_index=True)
    po["spend"] = po["qty_ordered"] * po["unit_cost"]
    po["on_time"] = po["actual_lead_days"] <= po["promised_lead_days"]
    po["in_full"] = po["qty_received"] >= 0.98 * po["qty_ordered"]
    po["delay"] = (po["actual_lead_days"] - po["promised_lead_days"]).clip(lower=0)

    g = po.groupby("supplier_id")
    sc = pd.DataFrame({
        "n_pos": g.size(),
        "spend": g["spend"].sum(),
        "on_time_pct": g["on_time"].mean(),
        "avg_lead_time": g["actual_lead_days"].mean(),
        "lead_time_cv": g["actual_lead_days"].std() / g["actual_lead_days"].mean(),
        "avg_delay_when_late": po[~po["on_time"]].groupby("supplier_id")["delay"].mean(),
        "in_full_pct": g["in_full"].mean(),
        "defect_rate": g["defect_units"].sum() / g["qty_received"].sum(),
    })
    sc["spend_share"] = sc["spend"] / sc["spend"].sum()
    sc.insert(0, "supplier_name", data.suppliers.loc[sc.index, "supplier_name"])
    sc.insert(1, "region", data.suppliers.loc[sc.index, "region"])

    score = sum(w * _minmax(sc[m], HIGHER_IS_BETTER[m]) for m, w in WEIGHTS.items()) * 100
    sc["score"] = score.round(1)
    sc["rank"] = sc["score"].rank(ascending=False, method="min").astype(int)
    sc["tier"] = np.where(sc["score"] >= 70, "Preferred",
                          np.where(sc["score"] >= 40, "Watch", "At risk"))

    if policy_snapshot is not None:
        ss = policy_snapshot.groupby("supplier_id")["safety_stock_value"].sum()
        sc["safety_stock_value"] = ss
        sc["ss_share"] = ss / ss.sum()
    return sc.sort_values("score", ascending=False).reset_index()
