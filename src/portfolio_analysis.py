"""Portfolio formation, variance decomposition and value weighting.

Functions take returns in decimal form. Tables report percent, and variances are in squared
percent, which equals the scaling by 10^-4 used in the paper.
"""

import numpy as np
import pandas as pd
from scipy import stats

import config
from market_model import fit_market_model
from statistical_tests import pitman_morgan

SIZES = config.PORTFOLIO_SIZES


# Equal-weighted portfolios


def average_variance_covariance(returns):
    """Return the average variance and the average pairwise covariance of a set of stocks."""
    covariance = returns.cov().to_numpy()
    n = len(covariance)
    trace = np.trace(covariance)
    return trace / n, (covariance.sum() - trace) / (n * (n - 1))


def equal_weighted_returns(stock_returns, sizes=SIZES):
    """Return equal-weighted portfolios of the first N stocks in alphabetical order."""
    return pd.DataFrame({n: stock_returns.iloc[:, :n].mean(axis=1) for n in sizes})


def random_selection_volatility(stock_returns, sizes=SIZES):
    """Return the volatility implied by the expected variance of N randomly selected stocks."""
    variance, covariance = average_variance_covariance(stock_returns)
    return pd.Series({n: np.sqrt(variance / n + (1 - 1 / n) * covariance) for n in sizes})


def portfolio_summary(stock_returns, portfolios, market):
    """Table 1, Panel A: moments and market exposure of equal-weighted portfolios."""
    models = {n: fit_market_model(portfolios[n], market) for n in portfolios}
    table = pd.DataFrame(
        {
            "mean_pct": portfolios.mean() * 100,
            "volatility_pct": portfolios.std() * 100,
            "random_selection_volatility_pct": random_selection_volatility(stock_returns) * 100,
            "skewness": portfolios.apply(stats.skew),
            "excess_kurtosis": portfolios.apply(stats.kurtosis),
            "market_beta": {n: model.params["Market"] for n, model in models.items()},
            "r_squared": {n: model.rsquared for n, model in models.items()},
        }
    )
    return table.rename_axis("n_stocks")


def variance_decomposition(stock_returns, portfolios):
    """Table 1, Panel B: contributions of individual variances and pairwise covariances.

    The covariance contribution is portfolio variance less the variance contribution. It is
    verified against the direct sum of all pairwise covariances.
    """
    rows = {}
    for n in portfolios:
        returns = stock_returns.iloc[:, :n] * 100
        average_variance, average_covariance = average_variance_covariance(returns)
        portfolio_variance = (portfolios[n] * 100).var()
        variances = returns.var().sum() / n**2
        covariances = portfolio_variance - variances
        np.testing.assert_allclose(covariances, (1 - 1 / n) * average_covariance)
        rows[n] = {
            "portfolio_variance_pct2": portfolio_variance,
            "average_variance_pct2": average_variance,
            "average_covariance_pct2": average_covariance,
            "variance_contribution_pct2": variances,
            "covariance_contribution_pct2": covariances,
            "variance_share_pct": variances / portfolio_variance * 100,
            "covariance_share_pct": covariances / portfolio_variance * 100,
        }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("n_stocks")


def composition_statistics(stock_returns, portfolios, market):
    """Statistics on portfolio composition cited in Sections 2 and 3 of the paper."""
    volatility = portfolios.std() * 100
    stock_variance = (stock_returns * 100).var()
    first_five = stock_returns.columns[:5]
    decomposition = variance_decomposition(stock_returns, portfolios)
    change = decomposition.loc[50] - decomposition.loc[25]
    floor = np.sqrt(decomposition.loc[50, "average_covariance_pct2"])
    first_half = average_variance_covariance(stock_returns.iloc[:, :25])
    second_half = average_variance_covariance(stock_returns.iloc[:, 25:])
    test_statistic, test_p_value = pitman_morgan(portfolios[50], portfolios[25])

    model = fit_market_model(portfolios[50], market)
    residuals = stock_returns.apply(lambda y: fit_market_model(y, market).resid)
    residual_variance, residual_covariance = average_variance_covariance(residuals)
    residual_covariance *= 1 - 1 / 50

    extreme = stock_returns[(stock_returns < -0.5) | (stock_returns > 2)].stack().dropna() * 100
    return pd.Series(
        {
            "months": len(stock_returns),
            "extreme_returns": len(extreme),
            "arwr_october_2014": extreme["2014-10-31", "ARWR"],
            "arwr_november_2016": extreme["2016-11-30", "ARWR"],
            "ccl_march_2020": extreme["2020-03-31", "CCL"],
            "volatility_decline_5_to_10": volatility[5] - volatility[10],
            "volatility_decline_10_to_25": volatility[10] - volatility[25],
            "volatility_increase_25_to_50": volatility[50] - volatility[25],
            "volatility_decline_5_to_25_share": 100 * (1 - volatility[25] / volatility[5]),
            "arwr_volatility": np.sqrt(stock_variance["ARWR"]),
            "arwr_has_highest_volatility": stock_variance.idxmax() == "ARWR",
            "arwr_share_of_first_five_variances": 100
            * stock_variance["ARWR"]
            / stock_variance[first_five].sum(),
            "first_five_without_arwr_volatility": 100
            * stock_returns[first_five.drop("ARWR")].mean(axis=1).std(),
            "market_volatility": market.std() * 100,
            "equal_variance_25_50_t": test_statistic,
            "equal_variance_25_50_p": test_p_value,
            "variance_term_decline_25_to_50": -change["variance_contribution_pct2"],
            "covariance_term_increase_25_to_50": change["covariance_contribution_pct2"],
            "second_25_have_lower_variance": second_half[0] < first_half[0],
            "second_25_have_higher_covariance": second_half[1] > first_half[1],
            "average_covariance_floor": floor,
            "distance_from_floor": volatility[50] - floor,
            "ew50_unexplained_share": 100 * (1 - model.rsquared),
            "residual_covariance_share_of_residual_variance": 100
            * residual_covariance
            / (residual_variance / 50 + residual_covariance),
        }
    )


# Value-weighted portfolios


def value_weighted_returns(stock_returns, market_caps, sizes=SIZES):
    """Return value-weighted portfolios and their average concentration.

    Weights use market capitalization at the end of the previous month. A month is included only
    if the lagged capitalization of all 50 stocks is available, so every size has the same sample.
    """
    lagged_caps = market_caps.set_axis(market_caps.index + 1)
    lagged_caps = lagged_caps.reindex(stock_returns.index.to_period("M"))
    lagged_caps = lagged_caps[stock_returns.columns].set_axis(stock_returns.index)
    complete = lagged_caps.notna().all(axis=1)
    returns, caps = stock_returns[complete], lagged_caps[complete]

    portfolios, concentration = {}, {}
    for n in sizes:
        weights = caps.iloc[:, :n].div(caps.iloc[:, :n].sum(axis=1), axis=0)
        hhi = (weights**2).sum(axis=1)
        portfolios[n] = (weights * returns.iloc[:, :n]).sum(axis=1)
        concentration[n] = {"vw_hhi": hhi.mean(), "vw_effective_stocks": (1 / hhi).mean()}
    concentration = pd.DataFrame.from_dict(concentration, orient="index").rename_axis("n_stocks")
    return pd.DataFrame(portfolios), concentration


def load_value_weighted(stock_returns):
    """Compute value-weighted portfolios from local CRSP data, or load saved intermediate files.

    Returns None when neither source is available.
    """
    if config.MARKET_CAPS_FILE.exists():
        caps = pd.read_csv(config.MARKET_CAPS_FILE, index_col="Month")
        caps.index = pd.PeriodIndex(caps.index, freq="M")
        portfolios, concentration = value_weighted_returns(stock_returns, caps)
        portfolios.to_csv(config.VW_RETURNS_FILE)
        concentration.to_csv(config.CONCENTRATION_FILE)
        print("Value-weighted portfolios computed from local CRSP capitalizations.")
        return portfolios, concentration
    if config.VW_RETURNS_FILE.exists() and config.CONCENTRATION_FILE.exists():
        portfolios = pd.read_csv(config.VW_RETURNS_FILE, index_col="MonthEnd", parse_dates=True)
        portfolios.columns = portfolios.columns.astype(int)
        print("Value-weighted returns and concentration loaded from saved intermediate files.")
        return portfolios, pd.read_csv(config.CONCENTRATION_FILE, index_col="n_stocks")
    print(
        "CRSP data not found in data/local. The value-weighted analysis is skipped.\n"
        "To include it, run: python src/data_acquisition.py --crsp"
    )
    return None


def weighting_comparison(equal_weighted, value_weighted, concentration):
    """Table 2, Panel A: volatility and concentration over the common sample."""
    ew, vw = equal_weighted.loc[value_weighted.index].std(), value_weighted.std()
    table = pd.DataFrame(
        {
            "ew_volatility_pct": ew * 100,
            "vw_volatility_pct": vw * 100,
            "volatility_difference_pp": (vw - ew) * 100,
            "variance_ratio": (vw / ew) ** 2,
            "ew_hhi": {n: 1 / n for n in value_weighted},
        }
    )
    return table.join(concentration).rename_axis("n_stocks")


def variance_components(equal_weighted, value_weighted, market):
    """Table 2, Panel B: market and residual variance, and tests of equal variance."""
    equal_weighted = equal_weighted.loc[value_weighted.index] * 100
    value_weighted = value_weighted * 100
    market = market.loc[value_weighted.index] * 100
    rows = {}
    for n in value_weighted:
        row = {}
        for label, portfolio in (("ew", equal_weighted[n]), ("vw", value_weighted[n])):
            beta = fit_market_model(portfolio, market).params["Market"]
            row[f"{label}_market_beta"] = beta
            row[f"{label}_market_component_pct2"] = beta**2 * market.var()
            row[f"{label}_residual_component_pct2"] = portfolio.var() - beta**2 * market.var()
        row["equal_variance_p_value"] = pitman_morgan(value_weighted[n], equal_weighted[n])[1]
        rows[n] = row
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("n_stocks")
    names = ["market_beta", "market_component_pct2", "residual_component_pct2"]
    order = [f"{label}_{name}" for name in names for label in ("ew", "vw")]
    return table[[*order, "equal_variance_p_value"]]


def weighting_statistics(value_weighted, comparison, components):
    """Statistics on value weighting cited in Sections 2 and 3 of the paper."""
    row = components.loc[50]
    market_gap = row["ew_market_component_pct2"] - row["vw_market_component_pct2"]
    residual_gap = row["ew_residual_component_pct2"] - row["vw_residual_component_pct2"]
    return pd.Series(
        {
            "vw_months": len(value_weighted),
            "vw_first_month": int(value_weighted.index[0].strftime("%Y%m")),
            "vw_last_month": int(value_weighted.index[-1].strftime("%Y%m")),
            "vw50_variance_reduction": 100 * (1 - comparison.loc[50, "variance_ratio"]),
            "market_share_of_variance_gap": 100 * market_gap / (market_gap + residual_gap),
        }
    )
