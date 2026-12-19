"""Demand forecasting back-test.

Walk-forward, one-week-ahead evaluation on the last ``FORECAST_TEST_WEEKS`` weeks.
Methods (all implemented from scratch with numpy, no external forecasting library):

* naive       last week
* ma4 / ma13  moving average of the last 4 / 13 weeks
* ses         simple exponential smoothing, alpha tuned per SKU on training weeks
* seasonal    SES on a seasonally-adjusted series (monthly indices learned on training
              weeks only and shrunk towards 1.0)

Error metrics: WAPE = sum|A-F| / sum(A) and bias = sum(F-A) / sum(A).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src.data_io import Data

METHODS = ["naive", "ma4", "ma13", "ses", "seasonal"]
LABELS = {"naive": "Naive (last week)", "ma4": "Moving avg (4w)", "ma13": "Moving avg (13w)",
          "ses": "Exp. smoothing", "seasonal": "Seasonal exp. smoothing"}


def _weekly(data: Data) -> tuple[np.ndarray, np.ndarray]:
    n_weeks = C.N_DAYS // 7
    w = data.demand[:, : n_weeks * 7].reshape(len(data.skus), n_weeks, 7).sum(axis=2)
    mid = data.dates[: n_weeks * 7].to_numpy().reshape(n_weeks, 7)[:, 3]
    months = pd.DatetimeIndex(mid).month.to_numpy()
    return w, months


def _ses_levels(series: np.ndarray, alpha: float) -> np.ndarray:
    """level[t] = state after observing series[t]."""
    lv = np.empty_like(series, dtype=float)
    lv[0] = series[:4].mean()
    for t in range(1, len(series)):
        lv[t] = alpha * series[t] + (1 - alpha) * lv[t - 1]
    return lv


def _best_alpha(train: np.ndarray) -> float:
    best, best_sse = C.SES_ALPHAS[0], np.inf
    for a in C.SES_ALPHAS:
        lv = _ses_levels(train, a)
        sse = float(np.sum((train[1:] - lv[:-1]) ** 2))
        if sse < best_sse:
            best, best_sse = a, sse
    return best


def backtest(data: Data) -> tuple[pd.DataFrame, dict]:
    """Return (per-SKU error table, aggregate table) and a dict of raw forecasts."""
    W, months = _weekly(data)
    n_sku, n_weeks = W.shape
    test0 = n_weeks - C.FORECAST_TEST_WEEKS
    price = data.skus["unit_price"].to_numpy()

    fc = {m: np.zeros((n_sku, C.FORECAST_TEST_WEEKS)) for m in METHODS}
    actual = W[:, test0:]

    for i in range(n_sku):
        y = W[i]
        train = y[:test0]

        # --- simple methods
        for j, t in enumerate(range(test0, n_weeks)):
            fc["naive"][i, j] = y[t - 1]
            fc["ma4"][i, j] = y[t - 4:t].mean()
            fc["ma13"][i, j] = y[t - 13:t].mean()

        # --- SES
        a = _best_alpha(train)
        lv = _ses_levels(y, a)                                  # uses only past obs when read at t-1
        for j, t in enumerate(range(test0, n_weeks)):
            fc["ses"][i, j] = lv[t - 1]

        # --- seasonal SES (indices from training weeks only)
        overall = max(train.mean(), 1e-9)
        idx = np.ones(13)
        for m in range(1, 13):
            sel = train[months[:test0] == m]
            if len(sel):
                raw = sel.mean() / overall
                idx[m] = 1 + C.SEASONAL_SHRINK * (raw - 1)
        adj = y / idx[months]
        a2 = _best_alpha(adj[:test0])
        lv2 = _ses_levels(adj, a2)
        for j, t in enumerate(range(test0, n_weeks)):
            fc["seasonal"][i, j] = lv2[t - 1] * idx[months[t]]

    rows = []
    for i, sid in enumerate(data.skus.index):
        tot = actual[i].sum()
        if tot <= 0:
            continue
        for m in METHODS:
            f = fc[m][i]
            rows.append(dict(sku_id=sid, method=m,
                             wape=np.abs(actual[i] - f).sum() / tot,
                             bias=(f - actual[i]).sum() / tot,
                             abs_err_value=(np.abs(actual[i] - f) * price[i]).sum(),
                             actual_value=(actual[i] * price[i]).sum()))
    per = pd.DataFrame(rows)

    agg = (per.groupby("method")
              .apply(lambda g: pd.Series({
                  "median_wape": g["wape"].median(),
                  "value_weighted_wape": g["abs_err_value"].sum() / g["actual_value"].sum(),
                  "mean_bias": g["bias"].mean()}), include_groups=False)
              .reindex(METHODS))
    agg["label"] = [LABELS[m] for m in agg.index]
    base = agg.loc["naive", "value_weighted_wape"]
    agg["improvement_vs_naive"] = 1 - agg["value_weighted_wape"] / base
    return per, agg, fc, actual
