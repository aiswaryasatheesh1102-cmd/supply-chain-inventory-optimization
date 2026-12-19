"""Build the three competing policies and evaluate them out-of-sample.

* current  : uniform rule of thumb (reorder at 14 days of cover, order 30 days)
* tuned    : the best uniform rule found by grid search on a validation window in year 1
              (a fair, non-strawman baseline: still "one rule for every SKU")
* optimized: ABC-driven service levels + safety stock (demand and lead-time variability)
              + EOQ lot sizes, refreshed every 4 weeks from trailing demand

Policies are designed on year 1 only and evaluated on year 2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src import inventory_policy as ip
from src.data_io import Data
from src.simulation import SimInputs, build_sim_inputs, simulate, summarize


def planner_lead_times(data: Data) -> pd.DataFrame:
    """Lead-time mean / sd per supplier estimated from year-1 POs only (what a planner would know)."""
    po = data.pos[data.pos["order_day"] < C.FY1_END]
    g = po.groupby("supplier_id")["actual_lead_days"].agg(lt_mean="mean", lt_sd="std")
    return g


def _arrays(data: Data):
    s = data.skus
    order_cost = data.suppliers.loc[s["supplier_id"], "order_cost_inr"].to_numpy(float)
    return (s["unit_cost"].to_numpy(float), order_cost,
            s["case_pack"].to_numpy(int), s["moq"].to_numpy(int))


def make_optimized_fn(data: Data, cls: pd.DataFrame):
    cost, S, pack, moq = _arrays(data)
    lt = planner_lead_times(data).loc[data.skus["supplier_id"]]
    lt_mean, lt_sd = lt["lt_mean"].to_numpy(), lt["lt_sd"].to_numpy()
    svc = cls.set_index("sku_id").loc[data.skus.index, "abc"].map(C.SERVICE_LEVEL).to_numpy()

    def fn(i: int, t: int, hist: np.ndarray):
        rop, q, _ = ip.optimized_policy(hist.mean(), hist.std(ddof=1), lt_mean[i], lt_sd[i],
                                        svc[i], cost[i], S[i], pack[i], moq[i])
        return rop, q
    return fn


def make_uniform_fn(data: Data, rop_days: float, q_days: float):
    _, _, pack, moq = _arrays(data)

    def fn(i: int, t: int, hist: np.ndarray):
        return ip.uniform_policy(hist.mean(), rop_days, q_days, pack[i], moq[i])
    return fn


def tune_uniform(data: Data, sim: SimInputs) -> tuple[tuple[int, int], pd.DataFrame]:
    """Grid-search the best single (reorder-days, order-days) rule on the validation window."""
    rows = []
    for rd in C.GRID_ROP_DAYS:
        for qd in C.GRID_Q_DAYS:
            res = simulate(data, sim, make_uniform_fn(data, rd, qd), C.VALIDATION_START, C.FY1_END)
            s = summarize(res)
            rows.append(dict(rop_days=rd, q_days=qd, **s))
    grid = pd.DataFrame(rows)
    best = grid.loc[grid["total_cost"].idxmin()]
    return (int(best["rop_days"]), int(best["q_days"])), grid


def parameter_snapshot(data: Data, cls: pd.DataFrame, as_of: int = C.FY1_END) -> pd.DataFrame:
    """The recommended policy per SKU as of the start of year 2."""
    cost, S, pack, moq = _arrays(data)
    lt = planner_lead_times(data).loc[data.skus["supplier_id"]]
    c = cls.set_index("sku_id").loc[data.skus.index]
    rows = []
    for i, sid in enumerate(data.skus.index):
        hist = data.demand[i, as_of - C.LOOKBACK_DAYS:as_of]
        d, sd = hist.mean(), hist.std(ddof=1)
        svc = C.SERVICE_LEVEL[c.loc[sid, "abc"]]
        lt_m, lt_s = lt["lt_mean"].iloc[i], lt["lt_sd"].iloc[i]
        rop, q, ss = ip.optimized_policy(d, sd, lt_m, lt_s, svc, cost[i], S[i], pack[i], moq[i])
        rows.append(dict(
            sku_id=sid, category=data.skus.loc[sid, "category"], supplier_id=data.skus.loc[sid, "supplier_id"],
            segment=c.loc[sid, "segment"], service_level=svc,
            avg_daily_demand=d, daily_demand_sd=sd, lead_time_mean=lt_m, lead_time_sd=lt_s,
            safety_stock=int(np.ceil(ss)), reorder_point=rop,
            eoq=round(ip.eoq(d * 365, S[i], cost[i]), 1), order_qty=q,
            unit_cost=cost[i], order_cost=S[i], case_pack=int(pack[i]), moq=int(moq[i]),
            safety_stock_value=int(np.ceil(ss)) * cost[i],
            avg_inventory_target=ss + q / 2,
        ))
    return pd.DataFrame(rows)


def evaluate_all(data: Data, cls: pd.DataFrame, sim: SimInputs) -> dict:
    best, grid = tune_uniform(data, sim)
    policies = {
        "current":   make_uniform_fn(data, *C.UNIFORM_BASELINE),
        "tuned":     make_uniform_fn(data, *best),
        "optimized": make_optimized_fn(data, cls),
    }
    results = {name: simulate(data, sim, fn, C.FY1_END, C.N_DAYS) for name, fn in policies.items()}
    return dict(best_uniform=best, grid=grid, results=results,
                summary={k: summarize(v) for k, v in results.items()})


def cost_sensitivity(cur: pd.DataFrame, opt: pd.DataFrame) -> pd.DataFrame:
    """Re-price the *same* simulated outcomes under different cost assumptions.

    Holding cost scales linearly with the holding rate, lost margin with the stockout
    penalty multiplier. Policies are not re-optimised, so this is a conservative check.
    """
    rows = []
    for h in (0.18, C.HOLDING_RATE, 0.26):
        for m in (0.5, C.STOCKOUT_PENALTY_MULT, 2.0):
            def total(r):
                return (r["holding_cost"].sum() * h / C.HOLDING_RATE + r["ordering_cost"].sum()
                        + r["lost_margin"].sum() * m / C.STOCKOUT_PENALTY_MULT)
            c, o = total(cur), total(opt)
            rows.append(dict(holding_rate=h, stockout_penalty_mult=m, current_cost=c,
                             optimized_cost=o, saving_pct=1 - o / c))
    return pd.DataFrame(rows)


def seed_robustness(data: Data, cls: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """Repeat the year-2 comparison under n different random lead-time scenarios."""
    cur_fn = make_uniform_fn(data, *C.UNIFORM_BASELINE)
    opt_fn = make_optimized_fn(data, cls)
    rows = []
    for k in range(n):
        sim = build_sim_inputs(data, seed=C.SEED + 100 + k)
        a = summarize(simulate(data, sim, cur_fn, C.FY1_END, C.N_DAYS))
        b = summarize(simulate(data, sim, opt_fn, C.FY1_END, C.N_DAYS))
        rows.append(dict(scenario=k + 1,
                         cost_saving_pct=1 - b["total_cost"] / a["total_cost"],
                         inventory_change_pct=b["avg_inventory_value"] / a["avg_inventory_value"] - 1,
                         fill_rate_current=a["fill_rate"], fill_rate_optimized=b["fill_rate"]))
    return pd.DataFrame(rows)
