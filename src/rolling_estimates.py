"""Expanding and rolling estimates of volatility and market beta."""

import pandas as pd
from scipy import stats

import config
from market_model import fit_market_model

WINDOW = config.ROLLING_WINDOW


def volatility_estimates(stock, market):
    """Return expanding and 12-month rolling standard deviations in percent."""
    estimates = {}
    for name, returns in (("stock", stock), ("market", market)):
        estimates[f"{name}_expanding"] = returns.expanding(config.MIN_EXPANDING_VOLATILITY).std()
        estimates[f"{name}_rolling"] = returns.rolling(WINDOW).std()
    return pd.DataFrame(estimates) * 100


def estimate_beta(stock, market):
    """Return beta, its conventional standard error and the 95% confidence interval."""
    model = fit_market_model(stock, market)
    lower, upper = model.conf_int(alpha=0.05).loc["Market"]
    return {
        "beta": model.params["Market"],
        "se": model.bse["Market"],
        "lower": lower,
        "upper": upper,
    }


def beta_estimates(stock, market):
    """Return expanding estimates (24 months or more) and 12-month rolling estimates."""
    expanding, rolling = {}, {}
    for end in range(1, len(stock) + 1):
        date = stock.index[end - 1]
        if end >= config.MIN_EXPANDING_BETA:
            expanding[date] = estimate_beta(stock.iloc[:end], market.iloc[:end])
        if end >= WINDOW:
            rolling[date] = estimate_beta(
                stock.iloc[end - WINDOW : end], market.iloc[end - WINDOW : end]
            )
    frames = {
        "expanding": pd.DataFrame.from_dict(expanding, orient="index"),
        "rolling": pd.DataFrame.from_dict(rolling, orient="index"),
    }
    return pd.concat(frames, axis=1).reindex(stock.index)


def volatility_summary(volatility):
    """Table 6, Panel A."""
    table = volatility.agg(["mean", "std", "min", "max"]).T.add_suffix("_pct")
    table["latest_pct"] = volatility.iloc[-1]
    table["observations"] = volatility.count()
    return table.rename_axis("series")


def beta_summary(betas, stock, market):
    """Table 6, Panel B. The last row reports the single full-sample estimate."""
    rows = {}
    for method in ("expanding", "rolling"):
        estimates = betas[method]
        rows[method] = {
            **estimates["beta"].agg(["mean", "std", "min", "max"]),
            "latest": estimates["beta"].iloc[-1],
            "average_se": estimates["se"].mean(),
            "average_ci_width": (estimates["upper"] - estimates["lower"]).mean(),
            "observations": estimates["beta"].count(),
        }
    full = estimate_beta(stock, market)
    rows["full_sample"] = {
        "mean": full["beta"],
        "average_se": full["se"],
        "average_ci_width": full["upper"] - full["lower"],
        "observations": 1,
    }
    table = pd.DataFrame.from_dict(rows, orient="index").rename_axis("series")
    return table.astype({"observations": int})


def rolling_statistics(stock, market, volatility, betas):
    """Statistics on volatility and beta estimates cited in Section 6 of the paper."""
    full = estimate_beta(stock, market)
    robust = fit_market_model(stock, market, cov_type="HC1")
    expanding, rolling = betas["expanding"].dropna(), betas["rolling"].dropna()
    contains_full = rolling["lower"].le(full["beta"]) & rolling["upper"].ge(full["beta"])
    peak = volatility["stock_rolling"].idxmax()
    late_2022 = volatility.loc["2022-07":"2022-12", ["stock_rolling", "market_rolling"]].mean()
    average = volatility[["stock_rolling", "market_rolling"]].mean()

    def month(date, series):
        return series.loc[date].iloc[0]

    return pd.Series(
        {
            "volatility_dispersion_ratio": volatility["stock_rolling"].std()
            / volatility["stock_expanding"].std(),
            "wcc_november_2020": month("2020-11", stock) * 100,
            "wcc_march_2020": month("2020-03", stock) * 100,
            "market_march_2020": month("2020-03", market) * 100,
            "wcc_rolling_volatility_october_2021": month("2021-10", volatility["stock_rolling"]),
            "wcc_rolling_volatility_november_2021": month("2021-11", volatility["stock_rolling"]),
            "wcc_rolling_volatility_february_2020": month("2020-02", volatility["stock_rolling"]),
            "wcc_rolling_volatility_march_2020": month("2020-03", volatility["stock_rolling"]),
            "wcc_rolling_volatility_peak": volatility.at[peak, "stock_rolling"],
            "wcc_rolling_volatility_peak_month": int(peak.strftime("%Y%m")),
            "wcc_expanding_volatility_february_2020": month(
                "2020-02", volatility["stock_expanding"]
            ),
            "wcc_expanding_volatility_march_2020": month("2020-03", volatility["stock_expanding"]),
            "market_volatility_elevated_late_2022": late_2022["market_rolling"]
            > average["market_rolling"],
            "wcc_volatility_not_elevated_late_2022": late_2022["stock_rolling"]
            <= average["stock_rolling"],
            "t_critical_10": stats.t.ppf(0.975, WINDOW - 2),
            "full_sample_beta_lower": full["lower"],
            "full_sample_beta_upper": full["upper"],
            "full_sample_beta_robust_se": robust.bse["Market"],
            "expanding_beta_minimum_from_2013": expanding.loc["2013":, "beta"].min(),
            "expanding_beta_maximum_from_2013": expanding.loc["2013":, "beta"].max(),
            "expanding_intervals_exclude_one": (expanding["lower"] > 1).all(),
            "rolling_beta_minimum_month": int(rolling["beta"].idxmin().strftime("%Y%m")),
            "rolling_beta_maximum_month": int(rolling["beta"].idxmax().strftime("%Y%m")),
            "rolling_intervals_with_one": (rolling["lower"].le(1) & rolling["upper"].ge(1)).sum(),
            "october_2017_market_volatility": month("2017-10", volatility["market_rolling"]),
            "october_2017_beta_se": month("2017-10", rolling["se"]),
            "october_2017_beta_lower": month("2017-10", rolling["lower"]),
            "october_2017_beta_upper": month("2017-10", rolling["upper"]),
            "march_2020_beta": month("2020-03", rolling["beta"]),
            "march_2020_beta_se": month("2020-03", rolling["se"]),
            "rolling_intervals_with_full_sample_beta": contains_full.sum(),
            "rolling_intervals_with_full_sample_beta_share": contains_full.mean() * 100,
            "exceptions_april_2022_to_january_2023": (~contains_full["2022-04":"2023-01"]).sum(),
            "exceptions_october_2011_to_may_2012": (~contains_full["2011-10":"2012-05"]).sum(),
        }
    )
