"""ABC-XYZ classification.

ABC  : value contribution (cumulative share of revenue)
XYZ  : demand predictability (coefficient of variation of weekly demand)

Computed on year 1 only, so the classes used by the policy never see year 2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.data_io import Data


def classify(data: Data, end_day: int = C.FY1_END) -> pd.DataFrame:
    d = data.demand[:, :end_day]
    skus = data.skus

    units = d.sum(axis=1)
    revenue = units * skus["unit_price"].to_numpy()
    n_weeks = end_day // 7
    weekly = d[:, : n_weeks * 7].reshape(len(skus), n_weeks, 7).sum(axis=2)
    cv = weekly.std(axis=1, ddof=1) / np.maximum(weekly.mean(axis=1), 1e-9)

    out = pd.DataFrame({
        "category": skus["category"],
        "units": units.astype(int),
        "revenue": revenue,
        "mean_daily": d.mean(axis=1),
        "std_daily": d.std(axis=1, ddof=1),
        "weekly_cv": cv,
    }, index=skus.index)

    out = out.sort_values("revenue", ascending=False)
    out["rev_share"] = out["revenue"] / out["revenue"].sum()
    out["cum_share"] = out["rev_share"].cumsum()
    before = out["cum_share"] - out["rev_share"]              # share accumulated *before* this SKU
    out["abc"] = np.where(before < C.ABC_CUTOFFS[0], "A",
                          np.where(before < C.ABC_CUTOFFS[1], "B", "C"))
    out["xyz"] = np.where(out["weekly_cv"] < C.XYZ_CUTOFFS[0], "X",
                          np.where(out["weekly_cv"] < C.XYZ_CUTOFFS[1], "Y", "Z"))
    out["segment"] = out["abc"] + out["xyz"]
    return out.reset_index()


def matrix(cls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(SKU count, revenue share) pivots with ABC as rows and XYZ as columns."""
    cnt = cls.pivot_table(index="abc", columns="xyz", values="sku_id", aggfunc="count", fill_value=0)
    share = cls.pivot_table(index="abc", columns="xyz", values="rev_share", aggfunc="sum", fill_value=0)
    for m in (cnt, share):
        m.reindex(index=list("ABC"), columns=list("XYZ"))
    return (cnt.reindex(index=list("ABC"), columns=list("XYZ"), fill_value=0),
            share.reindex(index=list("ABC"), columns=list("XYZ"), fill_value=0))
