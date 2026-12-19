"""Classical inventory policy maths: safety stock, reorder point and EOQ.

Continuous-review (s, Q) policy:
    * reorder point  ROP = d * L + SS
    * safety stock   SS  = z * sqrt(L * sd_d^2 + d^2 * sd_L^2)
                          (demand AND lead-time uncertainty)
    * order quantity Q   = EOQ = sqrt(2 * D * S / H), then rounded up to the case pack
                          and floored at the supplier MOQ

Symbols: d / sd_d = mean / std of daily demand, L / sd_L = mean / std of lead time (days),
D = annual demand, S = cost per purchase order, H = annual holding cost per unit,
z = normal quantile of the target cycle service level.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from src import config as C


def z_value(service_level: float) -> float:
    return NormalDist().inv_cdf(service_level)


def safety_stock(d: float, sd_d: float, lt: float, sd_lt: float, service_level: float) -> float:
    var = lt * sd_d ** 2 + (d ** 2) * sd_lt ** 2
    return z_value(service_level) * math.sqrt(max(var, 0.0))


def eoq(annual_demand: float, order_cost: float, unit_cost: float,
        holding_rate: float = C.HOLDING_RATE) -> float:
    h = holding_rate * unit_cost
    if annual_demand <= 0 or h <= 0:
        return 0.0
    return math.sqrt(2 * annual_demand * order_cost / h)


def round_order_qty(q: float, case_pack: int, moq: int) -> int:
    """Round up to a whole number of case packs and never go below the MOQ."""
    q = max(q, moq)
    return int(math.ceil(q / case_pack) * case_pack)


def optimized_policy(d: float, sd_d: float, lt: float, sd_lt: float, service_level: float,
                     unit_cost: float, order_cost: float, case_pack: int, moq: int) -> tuple[int, int, float]:
    """Return (reorder_point, order_qty, safety_stock) for one SKU."""
    ss = safety_stock(d, sd_d, lt, sd_lt, service_level)
    rop = int(math.ceil(d * lt + ss))
    q = round_order_qty(eoq(d * 365, order_cost, unit_cost), case_pack, moq)
    return rop, q, ss


def uniform_policy(d: float, rop_days: float, q_days: float, case_pack: int, moq: int) -> tuple[int, int]:
    """Rule-of-thumb policy: same days of cover for every SKU."""
    return int(math.ceil(d * rop_days)), round_order_qty(d * q_days, case_pack, moq)
