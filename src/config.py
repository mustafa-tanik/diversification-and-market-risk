"""Paths and fixed parameters of the historical replication."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIVERSE_FILE = ROOT / "data" / "universe.csv"
PUBLISHED_TABLES = ROOT / "tables"

# Local inputs and regenerated outputs. Both directories are excluded from version control.
LOCAL_DATA = ROOT / "data" / "local"
PRICES_FILE = LOCAL_DATA / "monthly_prices.csv"
MARKET_CAPS_FILE = LOCAL_DATA / "crsp_market_caps.csv"
VW_RETURNS_FILE = LOCAL_DATA / "value_weighted_returns.csv"
CONCENTRATION_FILE = LOCAL_DATA / "concentration_summary.csv"
RESULTS = ROOT / "results"

# Historical sample. The first price month is used only to compute the January 2010 return.
SCREENING_DATE = "2026-12-26"
FIRST_PRICE_MONTH = "2009-12"
LAST_MONTH = "2026-11"
CRSP_CUTOFF = "2025-12-31"
MARKET = "^GSPC"

SEED = 595
PORTFOLIO_SIZES = [5, 10, 25, 50]
SIGNIFICANCE = 0.05

# Statistical settings used in the paper.
NEWEY_WEST_LAGS = 12
ROLLING_WINDOW = 12
MIN_EXPANDING_VOLATILITY = 12
MIN_EXPANDING_BETA = 24
ROLLING_STOCK = "WCC"
RANDOM_PORTFOLIO_DRAWS = 20_000
BETA_SIMULATIONS = 5_000
