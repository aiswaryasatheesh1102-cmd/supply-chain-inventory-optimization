"""Loading helpers shared by every analysis module."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import config as C


@dataclass
class Data:
    skus: pd.DataFrame        # indexed by sku_id
    suppliers: pd.DataFrame   # indexed by supplier_id
    pos: pd.DataFrame         # purchase-order log, with a day index for order_date
    demand: np.ndarray        # (n_sku, N_DAYS) daily units, rows aligned with skus
    dates: pd.DatetimeIndex


def load_data() -> Data:
    skus = pd.read_csv(C.DATA_DIR / "skus.csv").set_index("sku_id")
    suppliers = pd.read_csv(C.DATA_DIR / "suppliers.csv").set_index("supplier_id")
    pos = pd.read_csv(C.DATA_DIR / "purchase_orders.csv", parse_dates=["order_date", "receipt_date"])
    start = pd.Timestamp(C.START_DATE)
    pos["order_day"] = (pos["order_date"] - start).dt.days

    long = pd.read_csv(C.DATA_DIR / "daily_demand.csv", parse_dates=["date"])
    wide = long.pivot(index="sku_id", columns="date", values="units").reindex(skus.index)
    return Data(skus=skus, suppliers=suppliers, pos=pos,
                demand=wide.to_numpy(dtype=float), dates=pd.DatetimeIndex(wide.columns))
