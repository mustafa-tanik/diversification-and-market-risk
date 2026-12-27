"""Tests of mean returns, normality and equal variances."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

import config

MARCH_2020 = pd.Timestamp("2020-03-31")


def pitman_morgan(x, y):
    """Test equal variances of two correlated series. Return the t-statistic and p-value.

    Equal variances imply zero correlation between the sum and the difference of the series.
    """
    correlation = np.corrcoef(x + y, x - y)[0, 1]
    df = len(x) - 2
    t_statistic = correlation * np.sqrt(df / (1 - correlation**2))
    return t_statistic, 2 * stats.t.sf(abs(t_statistic), df)


def newey_west_t(returns, lags=config.NEWEY_WEST_LAGS):
    """Return the t-statistic of the mean with Newey-West standard errors."""
    model = sm.OLS(returns.to_numpy(), np.ones(len(returns)))
    options = {"maxlags": lags, "use_correction": True}
    return model.fit(cov_type="HAC", cov_kwds=options).tvalues[0]


def mean_return_tests(portfolios):
    """Table 3: two-sided tests of zero mean monthly return."""
    test = stats.ttest_1samp(portfolios, popmean=0)
    table = pd.DataFrame(
        {
            "mean_pct": portfolios.mean() * 100,
            "standard_error_pct": portfolios.sem() * 100,
            "t_statistic": test.statistic,
            "p_value": test.pvalue,
            "newey_west_t_statistic": portfolios.apply(newey_west_t),
        }
    )
    table["reject_5pct"] = table["p_value"] < config.SIGNIFICANCE
    return table.rename_axis("n_stocks")


def mean_return_statistics(portfolios, market):
    """Statistics on mean returns cited in Section 4.1 of the paper."""
    newey_west = portfolios.apply(newey_west_t)
    return pd.Series(
        {
            "t_critical_202": stats.t.ppf(0.975, len(portfolios) - 1),
            "ew50_autocorrelation": portfolios[50].autocorr(),
            "newey_west_errors_smaller": (newey_west > portfolios.mean() / portfolios.sem()).all(),
            "market_mean": market.mean() * 100,
            "market_mean_t": market.mean() / market.sem(),
        }
    )


def normality_tests(series):
    """Table 4: Jarque-Bera tests, with and without March 2020."""
    rows = []
    samples = {"Full sample": series, "Excluding March 2020": series.drop(index=MARCH_2020)}
    for sample, returns in samples.items():
        test = stats.jarque_bera(returns, axis=0)
        table = pd.DataFrame(
            {
                "sample": sample,
                "months": len(returns),
                "skewness": returns.apply(stats.skew),
                "excess_kurtosis": returns.apply(stats.kurtosis),
                "jarque_bera": test.statistic,
                "p_value": test.pvalue,
            }
        )
        rows.append(table.rename_axis("series").reset_index())
    table = pd.concat(rows).set_index(["sample", "series"])
    table["reject_5pct"] = table["p_value"] < config.SIGNIFICANCE
    return table


def distribution_statistics(stock_returns, portfolios):
    """Statistics on normality and tail risk cited in Section 4.2 of the paper."""
    ew50 = portfolios[50]
    z_score = (ew50[MARCH_2020] - ew50.mean()) / ew50.std()
    quantile = ew50.quantile(0.01)
    first_stock = stock_returns.iloc[:, 0]
    return pd.Series(
        {
            "chi2_critical_2": stats.chi2.ppf(0.95, 2),
            "acgl_minimum": first_stock.min() * 100,
            "acgl_maximum": first_stock.max() * 100,
            "ew5_normality_p": stats.jarque_bera(portfolios[5]).pvalue,
            "ew10_normality_p": stats.jarque_bera(portfolios[10]).pvalue,
            "median_stock_skewness": stock_returns.apply(stats.skew).median(),
            "ew50_march_2020": ew50[MARCH_2020] * 100,
            "ew50_march_2020_z": z_score,
            "ew50_march_2020_normal_probability_per_100000": stats.norm.cdf(z_score) * 1e5,
            "ew50_normal_quantile_1pct": stats.norm.ppf(0.01, ew50.mean(), ew50.std()) * 100,
            "ew50_empirical_quantile_1pct": quantile * 100,
            "ew50_months_below_empirical_quantile": (ew50 <= quantile).sum(),
        }
    )
