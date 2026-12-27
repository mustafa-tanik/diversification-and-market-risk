"""Market model regressions of raw returns on the S&P 500 price return."""

import pandas as pd
import statsmodels.api as sm
from scipy import stats

import config

# Assumed in the paper only to illustrate the effect of omitting index dividends.
ILLUSTRATIVE_DIVIDEND_YIELD = 0.02


def fit_market_model(returns, market, **options):
    """Estimate an OLS regression of returns on a constant and the market return."""
    return sm.OLS(returns, sm.add_constant(market.rename("Market"))).fit(**options)


def select_regression_stocks(universe, seed=config.SEED):
    """Draw two stocks at random from each sector."""
    selected = universe.groupby("sector").sample(n=2, random_state=seed)
    return selected.sort_values("sector", kind="stable").index.tolist()


def regression_table(stock_returns, market, universe):
    """Table 5: intercepts, slopes and fit for the ten selected stocks."""
    rows = {}
    for ticker in select_regression_stocks(universe):
        model = fit_market_model(stock_returns[ticker], market)
        beta, beta_error = model.params["Market"], model.bse["Market"]
        rows[ticker] = {
            "sector": universe.at[ticker, "sector"],
            "alpha_pct": model.params["const"] * 100,
            "alpha_se_pct": model.bse["const"] * 100,
            "beta": beta,
            "beta_se": beta_error,
            "r_squared": model.rsquared,
            "residual_volatility_pct": model.mse_resid**0.5 * 100,
            "alpha_t": model.tvalues["const"],
            "p_alpha_zero": model.pvalues["const"],
            "p_beta_zero": model.pvalues["Market"],
            "p_beta_one": 2 * stats.t.sf(abs(beta - 1) / beta_error, model.df_resid),
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("ticker")


def regression_statistics(table):
    """Counts of rejections cited in Section 5 of the paper."""
    differs_from_one = table["p_beta_one"] < config.SIGNIFICANCE
    return pd.Series(
        {
            "betas_different_from_zero": (table["p_beta_zero"] < config.SIGNIFICANCE).sum(),
            "betas_above_one": (differs_from_one & (table["beta"] > 1)).sum(),
            "betas_below_one": (differs_from_one & (table["beta"] < 1)).sum(),
            "anf_beta_indistinguishable_from_one": not differs_from_one["ANF"],
            "positive_alphas": (table["alpha_pct"] > 0).sum(),
            "significant_alphas": (table["p_alpha_zero"] < config.SIGNIFICANCE).sum(),
            "largest_alpha_t": table["alpha_t"].abs().max(),
            "largest_alpha_t_is_bro": table["alpha_t"].abs().idxmax() == "BRO",
            "illustrative_alpha_overstatement": ILLUSTRATIVE_DIVIDEND_YIELD / 12 * 100,
        }
    )
