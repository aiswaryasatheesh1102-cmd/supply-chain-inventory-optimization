"""Daily inventory simulation used to compare ordering policies on the same demand.

Mechanics (per SKU, per day):
    1. goods due today are received
    2. demand is served from on-hand stock; unmet demand is lost (lost sales)
    3. holding cost accrues on end-of-day stock
    4. if inventory position (on-hand + on-order) <= reorder point, order enough
       whole lots of Q to get back above it; lead time and any short shipment are
       drawn from the supplier's own historical PO outcomes

Fairness: every policy sees identical demand AND identical lead-time draws
(the k-th order of a SKU always gets the k-th draw), so differences between
policies come from the policy only, not from luck.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from src import config as C
from src.data_io import Data

MAX_ORDERS = 3000
PolicyFn = Callable[[int, int, np.ndarray], tuple[int, int]]   # (sku_idx, day, history) -> (rop, q)


@dataclass
class SimInputs:
    lt_samples: dict      # supplier_id -> array of actual lead times (days)
    fill_samples: dict    # supplier_id -> array of received/ordered fractions
    draw_idx: np.ndarray  # (n_sku, MAX_ORDERS) indices into the supplier samples (common random numbers)


def build_sim_inputs(data: Data, seed: int = C.SEED) -> SimInputs:
    lt, fill = {}, {}
    for sid, g in data.pos.groupby("supplier_id"):
        lt[sid] = g["actual_lead_days"].to_numpy()
        fill[sid] = (g["qty_received"] / g["qty_ordered"]).to_numpy()
    rng = np.random.default_rng(seed + 1)
    return SimInputs(lt, fill, rng.random((len(data.skus), MAX_ORDERS)))


def simulate(data: Data, sim: SimInputs, policy: PolicyFn, start: int, end: int,
             trace: set | None = None) -> pd.DataFrame:
    """Simulate days [start, end) for every SKU; return a per-SKU results table.

    ``trace`` is an optional set of sku_ids whose end-of-day stock and reorder point are
    recorded; they are returned in ``result.attrs['traces']``.
    """
    skus = data.skus
    traces: dict = {}
    h = C.HOLDING_RATE / 365.0
    rows = []
    for i, (sid, r) in enumerate(skus.iterrows()):
        dem = data.demand[i]
        cost, price = r["unit_cost"], r["unit_price"]
        S = data.suppliers.loc[r["supplier_id"], "order_cost_inr"]
        lts, fills = sim.lt_samples[r["supplier_id"]], sim.fill_samples[r["supplier_id"]]
        draws = sim.draw_idx[i]

        on_hand = float(np.ceil(C.INITIAL_COVER_DAYS * dem[start - C.LOOKBACK_DAYS:start].mean()))
        pipeline: list[list[float]] = []            # [arrival_day, qty]
        rop, q = policy(i, start, dem[start - C.LOOKBACK_DAYS:start])
        n_orders = 0
        demanded = sold = lost = hold_units = 0.0
        rec = {"on_hand": [], "rop": []} if trace and sid in trace else None
        stockout_days = 0

        for t in range(start, end):
            if (t - start) % C.REVIEW_EVERY == 0 and t != start:
                rop, q = policy(i, t, dem[t - C.LOOKBACK_DAYS:t])

            if pipeline:                                           # 1. receipts
                due = [p for p in pipeline if p[0] <= t]
                if due:
                    on_hand += sum(p[1] for p in due)
                    pipeline = [p for p in pipeline if p[0] > t]

            d = dem[t]                                             # 2. demand
            s = min(on_hand, d)
            on_hand -= s
            demanded += d
            sold += s
            if d > s:
                lost += d - s
                stockout_days += 1
            hold_units += on_hand                                  # 3. holding
            if rec is not None:
                rec["on_hand"].append(on_hand)
                rec["rop"].append(rop)

            ip = on_hand + sum(p[1] for p in pipeline)             # 4. reorder
            if ip <= rop and q > 0:
                lots = int((rop - ip) // q) + 1
                qty = lots * q
                k = int(draws[n_orders] * len(lts))
                lt = max(1, int(lts[k]))
                got = float(np.floor(qty * min(1.0, fills[k])))
                pipeline.append([t + lt, got])
                n_orders += 1

        if rec is not None:
            traces[sid] = {k: np.array(v) for k, v in rec.items()}
        days = end - start
        margin = price - cost
        rows.append(dict(
            sku_id=sid, demanded=demanded, sold=sold, lost_units=lost,
            fill_rate=sold / demanded if demanded else 1.0,
            in_stock_days_pct=1 - stockout_days / days,
            n_orders=n_orders,
            avg_on_hand=hold_units / days,
            avg_inventory_value=hold_units / days * cost,
            holding_cost=hold_units * cost * h,
            ordering_cost=n_orders * S,
            lost_margin=lost * margin * C.STOCKOUT_PENALTY_MULT,
        ))
    out = pd.DataFrame(rows).set_index("sku_id")
    out["total_cost"] = out["holding_cost"] + out["ordering_cost"] + out["lost_margin"]
    out.attrs["traces"] = traces
    return out


def summarize(res: pd.DataFrame) -> dict:
    return dict(
        fill_rate=float(res["sold"].sum() / res["demanded"].sum()),
        avg_inventory_value=float(res["avg_inventory_value"].sum()),
        holding_cost=float(res["holding_cost"].sum()),
        ordering_cost=float(res["ordering_cost"].sum()),
        lost_margin=float(res["lost_margin"].sum()),
        total_cost=float(res["total_cost"].sum()),
        n_orders=int(res["n_orders"].sum()),
        lost_units=float(res["lost_units"].sum()),
        in_stock_days_pct=float(res["in_stock_days_pct"].mean()),
    )
