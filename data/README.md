# Data

Raw data are not distributed with this repository. The files below must be obtained from the original providers, whose terms of use apply.

| File | Content | Source | Distributed |
|---|---|---|---|
| `data/universe.csv` | Frozen list of 50 tickers with company, GICS sector, and S&P index membership (500, 400, or 600) | Wikipedia constituent lists, December 26, 2026 | Yes |
| `data/local/monthly_prices.csv` | Month-end adjusted prices | Yahoo Finance | No |
| `data/local/crsp_market_caps.csv` | Month-end market capitalizations | CRSP through WRDS, subscription required | No |
| `data/local/value_weighted_returns.csv`, `data/local/concentration_summary.csv` | Intermediate files derived from CRSP weights, written by the notebook | Computed | No |

The directory `data/local/` is excluded from version control.

## Sample dates

| Sample | Months | Observations |
|---|---|---|
| Prices | December 2009 through November 2026 | 204 |
| Returns | January 2010 through November 2026 | 203 |
| Market capitalizations | December 2009 through December 2025 | 193 |
| Value-weighted comparison | March 2011 through January 2026 | 179 |

These dates are fixed in `src/config.py` and do not depend on the current date.

## Input formats

- `monthly_prices.csv` contains a `Month` column in `YYYY-MM` format, one column per ticker, and `^GSPC` for the S&P 500 price index.
- `crsp_market_caps.csv` contains a `Month` column in `YYYY-MM` format and one column per ticker. The unit does not affect the weights. Missing values remain blank.

## Acquisition

Run from the repository root:

```
python src/data_acquisition.py            # Yahoo Finance prices for the frozen universe
python src/data_acquisition.py --crsp     # CRSP capitalizations, requires requirements-wrds.txt
python src/data_acquisition.py --refresh  # New sample from current index constituents
```

An existing file is replaced only with `--overwrite`. The CRSP command opens a connection with the `wrds` package, which asks for credentials in the terminal. This project does not store them.

## Cleaning

- Stock prices are adjusted for splits and dividends. The S&P 500 series is a price index and excludes dividends.
- Returns are simple monthly returns. All 50 stocks must have a price in every month, and no value is imputed or winsorized.
- CRSP capitalizations are read from `crsp.msf_v2` and matched by PERMNO as of December 31, 2025. Covista (CVSA) is matched through its former ticker ATGE, PERMNO 76708. Lennar (LEN) uses Class A shares, PERMNO 52708.
- Weights use the capitalization of the previous month. A month enters the comparison only if all 50 lagged capitalizations are available. The comparison begins in March 2011 because the capitalization history of Novanta (NOVT) is incomplete before that date.

## Historical replication and sample refresh

The historical replication always uses `universe.csv` and never repeats the stock selection. The `--refresh` option applies the original stratified sampling procedure to current index constituents, prices, and capitalizations. It writes to a dated folder in `data/local/` and does not change the historical inputs. The notebook does not read refreshed samples.

## Limitations

- Yahoo Finance revises adjusted prices and may change ticker symbols, so a new download can differ slightly from the archived data. The download stops with a message if a price history is incomplete.
- The screening-date constituent lists and market capitalizations are not distributed. Table A.2 of the paper records the rejected candidates and is available in `tables/`.
