"""Synthetic data generator.

Produces four CSV files in ``data/``:

* ``skus.csv``            SKU master (category, cost, price, supplier, pack size, MOQ)
* ``suppliers.csv``       supplier master (region, quoted lead time, cost per PO)
* ``daily_demand.csv``    24 months of daily unit demand per SKU (long format)
* ``purchase_orders.csv`` historical PO log with promised vs actual lead time,
                          quantity received and defects

The generator hides each supplier's true behaviour (lead-time mean/sd, delay
probability, short-shipment probability, defect rate). The analysis code only
sees the PO log, exactly as a real analyst would.

Run:  python -m src.generate_data
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C

# --------------------------------------------------------------------------
# Supplier behaviour (hidden "truth": only the PO log reveals it)
# id, name, region, mean_lt, sd_lt, delay_prob, delay_days, short_prob, defect_rate, order_cost
# --------------------------------------------------------------------------
SUPPLIERS = [
    ("S01", "Regional Agro Mills",     "Domestic",  4, 1.0, 0.05, 2, 0.05, 0.004,  900),
    ("S02", "National Grain Traders",  "Domestic",  7, 2.0, 0.10, 3, 0.12, 0.006, 1400),
    ("S03", "Gujarat Oil & Foods",     "Domestic",  6, 1.5, 0.08, 3, 0.08, 0.005, 1200),
    ("S04", "FreshPack Foods",         "Domestic",  5, 1.2, 0.06, 2, 0.06, 0.005, 1000),
    ("S05", "Southern Foods Co-op",    "Domestic",  9, 3.0, 0.18, 4, 0.20, 0.010, 1300),
    ("S06", "AquaBev Distributors",    "Domestic",  3, 0.8, 0.04, 2, 0.04, 0.003,  800),
    ("S07", "CoolDrink Imports",       "Import",   15, 4.0, 0.22, 6, 0.18, 0.012, 3500),
    ("S08", "CrunchTime Snacks",       "Domestic",  4, 1.0, 0.05, 2, 0.05, 0.004,  900),
    ("S09", "Metro Snack Wholesalers", "Domestic",  6, 2.2, 0.14, 3, 0.14, 0.008, 1100),
    ("S10", "BeautyCo India",          "Domestic",  8, 2.5, 0.10, 3, 0.10, 0.006, 1800),
    ("S11", "GlobalCare Imports",      "Import",   21, 5.0, 0.25, 7, 0.20, 0.014, 4200),
    ("S12", "HomeEssentials Ltd",      "Domestic", 10, 3.0, 0.15, 4, 0.15, 0.009, 1600),
    ("S13", "CleanPro Manufacturing",  "Domestic",  5, 1.3, 0.06, 2, 0.06, 0.004, 1100),
]

# category -> (n_skus, cost range INR, margin range, median daily demand, demand sigma,
#             annual amplitude, peak day-of-year, festive boost, supplier ids, supplier weights)
CATEGORIES = {
    "Staples & Grains": dict(n=25, cost=(40, 600),  margin=(0.08, 0.15), med=35, sig=1.2,
                             amp=0.05, peak=300, fest=0.15,
                             sup=["S01", "S02", "S03"], w=[0.5, 0.3, 0.2]),
    "Packaged Food":    dict(n=30, cost=(20, 350),  margin=(0.12, 0.22), med=18, sig=1.3,
                             amp=0.08, peak=300, fest=0.25,
                             sup=["S03", "S04", "S05"], w=[0.25, 0.5, 0.25]),
    "Beverages":        dict(n=25, cost=(15, 250),  margin=(0.10, 0.20), med=30, sig=1.2,
                             amp=0.30, peak=135, fest=0.10,
                             sup=["S06", "S07"], w=[0.75, 0.25]),
    "Snacks":           dict(n=25, cost=(10, 120),  margin=(0.15, 0.25), med=40, sig=1.3,
                             amp=0.10, peak=300, fest=0.40,
                             sup=["S08", "S09"], w=[0.6, 0.4]),
    "Personal Care":    dict(n=25, cost=(40, 800),  margin=(0.20, 0.35), med=8,  sig=1.4,
                             amp=0.08, peak=20,  fest=0.20,
                             sup=["S10", "S11"], w=[0.7, 0.3]),
    "Household":        dict(n=20, cost=(30, 700),  margin=(0.15, 0.28), med=6,  sig=1.4,
                             amp=0.06, peak=100, fest=0.30,
                             sup=["S12", "S13"], w=[0.5, 0.5]),
}
CAT_PREFIX = {"Staples & Grains": "STP", "Packaged Food": "PKG", "Beverages": "BEV",
              "Snacks": "SNK", "Personal Care": "PRC", "Household": "HHD"}

SLOW_SHARE = 0.12   # share of SKUs that are slow, intermittent movers

# Festive-season demand peaks (modelled around Diwali in both years)
FESTIVE_DATES = ["2025-10-20", "2026-11-08"]


def _build_skus(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for cat, p in CATEGORIES.items():
        for i in range(1, p["n"] + 1):
            cost = float(np.exp(rng.uniform(np.log(p["cost"][0]), np.log(p["cost"][1]))))
            margin = rng.uniform(*p["margin"])
            base = p["med"] * np.exp(p["sig"] * rng.standard_normal()) * (cost / 150.0) ** -0.3
            base = float(np.clip(base, 0.2, 400))
            if rng.random() < SLOW_SHARE:           # slow / intermittent mover
                base = float(rng.uniform(0.2, 1.0))
            case_pack = int(rng.choice([6, 12, 24] if cost < 100 else [1, 6, 12]))
            moq = case_pack * int(rng.integers(1, 6))
            supplier = str(rng.choice(p["sup"], p=p["w"]))
            rows.append(dict(
                sku_id=f"{CAT_PREFIX[cat]}-{i:03d}", category=cat,
                unit_cost=round(cost, 2), unit_price=round(cost * (1 + margin), 2),
                supplier_id=supplier, case_pack=case_pack, moq=moq,
                _base=base, _amp=p["amp"], _peak=p["peak"], _fest=p["fest"],
            ))
    return pd.DataFrame(rows)


def _build_demand(skus: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Daily demand matrix (n_sku x N_DAYS): negative-binomial noise around a mean that
    combines weekday pattern, annual season, festive peak, trend and promotions."""
    dates = pd.date_range(C.START_DATE, periods=C.N_DAYS)
    t = np.arange(C.N_DAYS)
    wk = np.array([0.93, 0.90, 0.92, 0.96, 1.05, 1.22, 1.02])
    wk = wk / wk.mean()
    weekday = wk[dates.dayofweek.values]
    doy = dates.dayofyear.values

    # festive ramp: rises over 12 days before the date, falls over 2 days after
    ramp = np.zeros(C.N_DAYS)
    for d in pd.to_datetime(FESTIVE_DATES):
        off = (dates - d).days.values
        ramp = np.maximum(ramp, np.where((off >= -12) & (off <= 0), 1 + off / 12.0, 0.0))
        ramp = np.maximum(ramp, np.where((off > 0) & (off <= 2), 1 - off / 3.0, 0.0))

    n = len(skus)
    mean = np.zeros((n, C.N_DAYS))
    for i, r in skus.iterrows():
        season = 1 + r["_amp"] * np.cos(2 * np.pi * (doy - r["_peak"]) / 365.25)
        fest = 1 + r["_fest"] * ramp
        growth = rng.normal(0.05, 0.08)
        trend = (1 + growth) ** (t / 365.0)
        promo = np.ones(C.N_DAYS)
        for _ in range(int(rng.integers(0, 4))):
            s = int(rng.integers(0, C.N_DAYS - 10))
            promo[s: s + int(rng.integers(5, 11))] = rng.uniform(1.4, 2.2)
        mean[i] = r["_base"] * weekday * season * fest * trend * promo

    k = np.exp(rng.uniform(np.log(2), np.log(40), size=(n, 1)))   # over-dispersion
    lam = rng.gamma(shape=k, scale=mean / k)
    return rng.poisson(lam).astype(int)


def _build_pos(skus: pd.DataFrame, demand: np.ndarray, rng: np.random.Generator) -> pd.DataFrame:
    """Historical PO log: ~30 days of cover per order, supplier behaviour drawn from the hidden truth."""
    sup = {s[0]: s for s in SUPPLIERS}
    start = pd.Timestamp(C.START_DATE)
    rows, po = [], 1
    for i, r in skus.iterrows():
        s = sup[r["supplier_id"]]
        _, _, _, mean_lt, sd_lt, delay_p, delay_d, short_p, defect, _ = s
        quoted = int(np.ceil(mean_lt + 0.5 * sd_lt))
        dbar = max(demand[i].mean(), 0.05)
        q_base = max(r["moq"], int(np.ceil(30 * dbar / r["case_pack"]) * r["case_pack"]))
        day = int(rng.integers(0, 10))
        while day < C.N_DAYS - 25:
            lt = max(1, int(round(rng.normal(mean_lt, sd_lt))))
            if rng.random() < delay_p:
                lt += delay_d + int(rng.integers(0, 3))
            q = int(max(r["moq"], np.ceil(q_base * rng.uniform(0.85, 1.15) / r["case_pack"]) * r["case_pack"]))
            got = int(round(q * rng.uniform(0.7, 0.95))) if rng.random() < short_p else q
            rows.append(dict(
                po_id=f"PO{po:05d}", sku_id=r["sku_id"], supplier_id=r["supplier_id"],
                order_date=(start + pd.Timedelta(days=day)).date(),
                receipt_date=(start + pd.Timedelta(days=day + lt)).date(),
                promised_lead_days=quoted, actual_lead_days=lt,
                qty_ordered=q, qty_received=got,
                defect_units=int(rng.binomial(got, defect)),
            ))
            po += 1
            day += max(3, int(round(q / dbar * rng.lognormal(0, 0.2))))
    return pd.DataFrame(rows)


def generate(seed: int = C.SEED) -> None:
    rng = np.random.default_rng(seed)
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)

    skus = _build_skus(rng)
    demand = _build_demand(skus, rng)
    pos = _build_pos(skus, demand, rng)

    sup_df = pd.DataFrame(
        [dict(supplier_id=s[0], supplier_name=s[1], region=s[2],
              quoted_lead_days=int(np.ceil(s[3] + 0.5 * s[4])), order_cost_inr=s[9])
         for s in SUPPLIERS])

    dates = pd.date_range(C.START_DATE, periods=C.N_DAYS)
    dem_long = pd.DataFrame({
        "date": np.tile(dates.date, len(skus)),
        "sku_id": np.repeat(skus["sku_id"].values, C.N_DAYS),
        "units": demand.ravel(),
    })

    skus.drop(columns=[c for c in skus.columns if c.startswith("_")]).to_csv(C.DATA_DIR / "skus.csv", index=False)
    sup_df.to_csv(C.DATA_DIR / "suppliers.csv", index=False)
    dem_long.to_csv(C.DATA_DIR / "daily_demand.csv", index=False)
    pos.to_csv(C.DATA_DIR / "purchase_orders.csv", index=False)
    print(f"skus={len(skus)} suppliers={len(sup_df)} demand_rows={len(dem_long):,} POs={len(pos):,}")


if __name__ == "__main__":
    generate()
