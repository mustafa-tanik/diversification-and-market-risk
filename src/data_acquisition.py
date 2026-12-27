"""Data acquisition for the historical replication and the optional sample refresh.

Usage, from the repository root:
    python src/data_acquisition.py             Download prices for the frozen universe.
    python src/data_acquisition.py --crsp      Download CRSP market capitalizations (WRDS account).
    python src/data_acquisition.py --refresh   Draw a new sample from current index constituents.
"""

import argparse
import time
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

import config

SECTORS = [
    "Consumer Discretionary",
    "Financials",
    "Industrials",
    "Information Technology",
    "Health Care",
]
INDEX_QUOTA = {500: 4, 400: 3, 600: 3}
SMALL_CAP_SECTORS = SECTORS[:3]
SMALL_CAP_LIMIT = 5e9
MAX_MISSING_SHARE = 0.05

# CRSP lists Covista under its former ticker. Lennar has two share classes, and Class A is used.
CRSP_TICKERS = {"CVSA": "ATGE"}
LENNAR_CLASS_A = 52708
COVISTA = 76708


# Historical replication


def load_universe():
    """Return the frozen universe in alphabetical order by ticker."""
    universe = pd.read_csv(config.UNIVERSE_FILE, index_col="ticker")
    if len(universe) != 50 or not universe.index.is_unique:
        raise ValueError("The frozen universe must contain 50 distinct tickers.")
    if not universe.index.is_monotonic_increasing:
        raise ValueError("The frozen universe must be in alphabetical order.")
    return universe


def price_months(last_month=config.LAST_MONTH):
    return pd.period_range(config.FIRST_PRICE_MONTH, last_month, freq="M")


def download_prices(symbols, months):
    """Download month-end prices adjusted for splits and dividends from Yahoo Finance."""
    import yfinance as yf

    raw = yf.download(
        symbols,
        start=str(months[0].start_time.date()),
        end=str((months[-1] + 1).start_time.date()),
        interval="1mo",
        auto_adjust=True,
        progress=False,
        threads=3,
        timeout=30,
        group_by="column",
    )
    if raw is None or raw.empty:
        return pd.DataFrame(index=months, columns=symbols, dtype=float)
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(symbols[0])
    close.index = close.index.tz_localize(None).to_period("M")
    if close.index.has_duplicates:
        raise ValueError("Duplicate monthly observations detected.")
    close = close.reindex(index=months, columns=symbols)
    return close.where(np.isfinite(close) & (close > 0))


def download_with_retry(symbols, months):
    """Download prices and retry once for symbols that return no data."""
    prices = download_prices(symbols, months)
    empty = prices.columns[prices.isna().all()].tolist()
    if empty:
        time.sleep(2)
        prices[empty] = download_prices(empty, months)
    return prices


def save_historical_prices(path=config.PRICES_FILE):
    """Download prices for the frozen universe and the S&P 500 over the fixed sample period."""
    prices = download_with_retry([*load_universe().index, config.MARKET], price_months())
    missing = prices.isna().sum()
    if missing.any():
        raise ValueError(
            "Incomplete price histories, possibly caused by a ticker change or an outage:\n"
            + missing[missing > 0].to_string()
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, index_label="Month")


def compute_returns(prices):
    """Convert month-end prices into simple returns dated at calendar month-end."""
    returns = prices.pct_change(fill_method=None).iloc[1:]
    returns.index = returns.index.to_timestamp(how="end").normalize()
    returns.index.name = "MonthEnd"
    return returns


def load_returns(path=config.PRICES_FILE):
    """Return stock returns and the market return for the historical sample."""
    if not Path(path).exists():
        raise FileNotFoundError(
            "Price data not found in data/local. Run: python src/data_acquisition.py"
        )
    prices = pd.read_csv(path, index_col="Month")
    prices.index = pd.PeriodIndex(prices.index, freq="M")
    prices = prices.reindex(index=price_months(), columns=[*load_universe().index, config.MARKET])
    if prices.isna().any(axis=None):
        raise ValueError("The price file does not cover the full historical sample.")
    returns = compute_returns(prices)
    return returns.drop(columns=config.MARKET), returns[config.MARKET].rename("Market")


# CRSP market capitalizations


def map_permnos(connection, tickers, cutoff=config.CRSP_CUTOFF):
    """Match tickers to PERMNOs as of the last CRSP month at or before the cutoff."""
    names = connection.raw_sql(
        """
        SELECT DISTINCT permno, ticker
        FROM crsp.msf_v2
        WHERE mthcaldt = (SELECT MAX(mthcaldt) FROM crsp.msf_v2 WHERE mthcaldt <= %(cutoff)s)
        AND ticker IN %(tickers)s
        """,
        params={
            "cutoff": cutoff,
            "tickers": tuple(CRSP_TICKERS.get(ticker, ticker) for ticker in tickers),
        },
    )
    names["ticker"] = names["ticker"].str.strip()
    names["permno"] = names["permno"].astype(int)
    names = names[(names["ticker"] != "LEN") | (names["permno"] == LENNAR_CLASS_A)]
    current_tickers = {former: current for current, former in CRSP_TICKERS.items()}
    names["ticker"] = names["ticker"].replace(current_tickers)

    if sorted(names["ticker"]) != sorted(tickers) or not names["permno"].is_unique:
        unmatched = sorted(set(tickers) - set(names["ticker"]))
        repeated = sorted(names.loc[names["ticker"].duplicated(), "ticker"])
        raise ValueError(f"CRSP mapping failed. Unmatched: {unmatched}. Repeated: {repeated}.")
    permnos = names.set_index("ticker")["permno"]
    if permnos["LEN"] != LENNAR_CLASS_A or permnos["CVSA"] != COVISTA:
        raise ValueError("Unexpected PERMNO for LEN or CVSA.")
    return permnos


def download_market_caps(connection, tickers, cutoff=config.CRSP_CUTOFF):
    """Return month-end market capitalizations by ticker. Missing values are not imputed."""
    permnos = map_permnos(connection, tickers, cutoff)
    crsp = connection.raw_sql(
        """
        SELECT permno, mthcaldt, mthcap
        FROM crsp.msf_v2
        WHERE permno IN %(permnos)s
        AND mthcaldt BETWEEN %(start)s AND %(cutoff)s
        """,
        params={
            "permnos": tuple(permnos.tolist()),
            "start": str(price_months()[0].start_time.date()),
            "cutoff": cutoff,
        },
        date_cols=["mthcaldt"],
    )
    crsp["ticker"] = crsp["permno"].astype(int).map({v: k for k, v in permnos.items()})
    crsp["Month"] = crsp["mthcaldt"].dt.to_period("M")
    caps = crsp.pivot(index="Month", columns="ticker", values="mthcap").astype(float)
    caps = caps.reindex(index=price_months(cutoff[:7]), columns=list(tickers))
    return caps.where(caps > 0)


def save_market_caps(path=config.MARKET_CAPS_FILE):
    """Download the CRSP panel. The wrds package handles authentication in the terminal."""
    try:
        import wrds
    except ImportError:
        print("The wrds package is not installed. Run: pip install -r requirements-wrds.txt")
        return False
    try:
        connection = wrds.Connection()
    except Exception as error:
        print(f"WRDS connection unavailable ({type(error).__name__}). No CRSP data were saved.")
        return False
    try:
        caps = download_market_caps(connection, load_universe().index)
    finally:
        connection.close()
    path.parent.mkdir(parents=True, exist_ok=True)
    caps.to_csv(path, index_label="Month")
    return True


# Optional refresh: original stratified sampling applied to current index constituents


def read_index_constituents(number):
    """Read the constituents of the S&P 500, 400 or 600 from Wikipedia."""
    import requests

    columns = ["Symbol", "Security", "GICS Sector"]
    response = requests.get(
        f"https://en.wikipedia.org/wiki/List_of_S%26P_{number}_companies",
        headers={"User-Agent": "AcademicReplication/1.0"},
        timeout=30,
    )
    response.raise_for_status()
    aliases = {
        "Ticker": "Symbol",
        "Ticker symbol": "Symbol",
        "Company": "Security",
        "Sector": "GICS Sector",
    }
    for table in pd.read_html(StringIO(response.text)):
        table = table.rename(columns=aliases)
        if set(columns).issubset(table.columns) and len(table) > 300:
            return table[columns].assign(Index=number)
    raise ValueError(f"Constituent table not found for the S&P {number}.")


def candidate_pool():
    pool = pd.concat([read_index_constituents(n) for n in (500, 400, 600)], ignore_index=True)
    pool = pool.rename(columns={"GICS Sector": "Sector"}).dropna()
    pool["Symbol"] = pool["Symbol"].str.strip().str.replace(r"\[.*?\]", "", regex=True)
    pool["Sector"] = pool["Sector"].str.strip()
    pool["Yahoo"] = pool["Symbol"].str.replace(".", "-", regex=False)
    return pool.drop_duplicates("Yahoo").sort_values("Symbol").set_index("Symbol")


def current_market_cap(symbol):
    """Return the current market capitalization in U.S. dollars, or NaN if unavailable."""
    import yfinance as yf

    for _ in range(2):
        try:
            info = yf.Ticker(symbol).fast_info
            if info["currency"] != "USD":
                return np.nan
            cap = float(info["market_cap"])
            if np.isfinite(cap) and cap > 0:
                return cap
        except Exception as error:
            print(symbol, type(error).__name__)
        time.sleep(1)
    return np.nan


def draw_sample(pool, get_prices, get_cap=current_market_cap, seed=config.SEED):
    """Draw 50 stocks stratified by sector and index, replacing incomplete histories.

    Each stratum is permuted once. A rejected stock is replaced by the next draw from the same
    stratum. One S&P 600 slot in each of three sectors requires a capitalization below $5 billion.
    """
    rng = np.random.default_rng(seed)
    queues, slots = {}, []
    for sector in SECTORS:
        for index, count in INDEX_QUOTA.items():
            stratum = pool.index[(pool["Sector"] == sector) & (pool["Index"] == index)]
            queues[sector, index] = list(rng.permutation(stratum))
            for j in range(count):
                slots.append(
                    (sector, index, sector in SMALL_CAP_SECTORS and index == 600 and j == 0)
                )

    log, chosen, prices = [], {}, {}

    def draw(slot):
        sector, index, needs_small_cap = slots[slot]
        while queues[sector, index]:
            ticker = queues[sector, index].pop()
            if not needs_small_cap:
                return ticker, np.nan
            cap = get_cap(pool.at[ticker, "Yahoo"])
            if cap < SMALL_CAP_LIMIT:
                return ticker, cap
            reason = "Cap unavailable" if pd.isna(cap) else "Cap >= $5bn"
            log.append([slot, ticker, reason, np.nan, cap])
        raise ValueError(f"No eligible candidates left in {sector}, S&P {index}.")

    pending = list(range(len(slots)))
    while pending:
        batch = {slot: draw(slot) for slot in pending}
        data = get_prices([pool.at[ticker, "Yahoo"] for ticker, _ in batch.values()])
        empty = data.isna().all()
        if empty.sum() >= 3 or empty.all():
            raise RuntimeError("Possible Yahoo Finance outage. Retry later.")
        pending = []
        for slot, (ticker, cap) in batch.items():
            series = data[pool.at[ticker, "Yahoo"]]
            missing = series.isna().mean()
            if missing == 0:
                reason = "Selected"
                chosen[slot], prices[ticker] = ticker, series
            else:
                reason = "Over 5% missing" if missing > MAX_MISSING_SHARE else "Gap up to 5%"
                pending.append(slot)
            log.append([slot, ticker, reason, missing, cap])

    log = pd.DataFrame(log, columns=["Slot", "Symbol", "Decision", "MissingShare", "CapUSD"])
    log["FinalTicker"] = log["Slot"].map(chosen)
    tickers = sorted(chosen.values())
    return pool.loc[tickers], pd.DataFrame(prices)[tickers], log


def refresh_sample():
    """Apply the sampling procedure to current data and save it in a separate dated folder."""
    today = pd.Timestamp.now(tz="America/New_York").date()
    folder = config.LOCAL_DATA / f"refresh_{today}"
    if folder.exists():
        raise FileExistsError(f"{folder.name} already exists in data/local.")
    months = price_months(pd.Period(today, freq="M") - 1)
    pool = candidate_pool()
    universe, prices, log = draw_sample(pool, lambda symbols: download_with_retry(symbols, months))
    prices[config.MARKET] = download_prices([config.MARKET], months)[config.MARKET]
    folder.mkdir(parents=True)
    pool.to_csv(folder / "candidates.csv")
    universe.to_csv(folder / "universe.csv")
    prices.to_csv(folder / "monthly_prices.csv", index_label="Month")
    log.to_csv(folder / "screening_log.csv", index=False)
    print(f"Saved a new sample to data/local/{folder.name}. Historical inputs were not changed.")


def main():
    parser = argparse.ArgumentParser(description="Acquire data for the replication.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--crsp", action="store_true", help="download CRSP market capitalizations")
    group.add_argument("--refresh", action="store_true", help="draw a new sample in a new folder")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing local file")
    args = parser.parse_args()

    if args.refresh:
        refresh_sample()
        return
    path = config.MARKET_CAPS_FILE if args.crsp else config.PRICES_FILE
    if path.exists() and not args.overwrite:
        print(f"data/local/{path.name} already exists. Use --overwrite to replace it.")
        return
    saved = save_market_caps() if args.crsp else save_historical_prices()
    if saved is not False:
        print(f"Saved data/local/{path.name}.")


if __name__ == "__main__":
    main()
