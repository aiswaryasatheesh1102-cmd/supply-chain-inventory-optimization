"""Central configuration: paths, business assumptions and tunable parameters.

Everything a reviewer might want to change lives here, so the rest of the code
contains no magic numbers.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"

SEED = 42

# ---------------------------------------------------------------- calendar
START_DATE = "2024-12-01"
N_DAYS = 730          # 24 months of daily history
FY1_END = 365         # day index where year 1 ends (exclusive)
                      # Year 1 = design window (classification, parameters, tuning)
                      # Year 2 = out-of-sample test window for every policy

# ------------------------------------------------------- cost assumptions
HOLDING_RATE = 0.22           # annual holding cost as a share of unit cost
                              # (cost of capital + storage + shrinkage/expiry)
STOCKOUT_PENALTY_MULT = 1.0   # lost-sale cost = this x unit margin per unmet unit

# ---------------------------------------------------- ABC / XYZ analysis
ABC_CUTOFFS = (0.80, 0.95)    # cumulative revenue share: A <= 80%, B <= 95%, C rest
XYZ_CUTOFFS = (0.25, 0.50)    # coefficient of variation of weekly demand:
                              # X < 0.25 (stable), Y < 0.50, Z >= 0.50 (erratic)

# Target cycle service level by ABC class
SERVICE_LEVEL = {"A": 0.98, "B": 0.95, "C": 0.90}

# --------------------------------------------------------- forecasting
FORECAST_TEST_WEEKS = 13      # walk-forward evaluation on the last 13 weeks
SES_ALPHAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
SEASONAL_SHRINK = 0.5         # shrink monthly seasonal indices towards 1.0

# ------------------------------------------------------------ simulation
REVIEW_EVERY = 28             # policy parameters are refreshed every 4 weeks
LOOKBACK_DAYS = 90            # trailing window used to estimate demand mean / sd
INITIAL_COVER_DAYS = 20       # common starting stock (days of demand) for all policies
UNIFORM_BASELINE = (14, 30)   # "current practice": reorder at 14 days of cover,
                              # order 30 days of demand, for every SKU
GRID_ROP_DAYS = [7, 10, 14, 18, 21, 28, 35]   # tuned uniform rule: search grid
GRID_Q_DAYS = [14, 21, 30, 45, 60]
VALIDATION_START = 180        # tuning window = days 180..365 (inside year 1)
