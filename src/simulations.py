"""Random portfolio selection and the constant-beta simulation.

Both procedures draw from one generator that is passed in by the caller. The published results
were produced by running them in the order of this module with a single generator.
"""

import numpy as np
import pandas as pd

import config
from market_model import fit_market_model


def random_portfolio_volatilities(
    stock_returns, rng, sizes=(5, 10, 25), draws=config.RANDOM_PORTFOLIO_DRAWS
):
    """Return the volatility of equal-weighted portfolios of N stocks drawn without replacement."""
    returns = stock_returns.to_numpy()
    volatilities = {
        n: [
            returns[:, rng.choice(returns.shape[1], n, replace=False)].mean(axis=1).std(ddof=1)
            for _ in range(draws)
        ]
        for n in sizes
    }
    return pd.DataFrame(volatilities)


def random_portfolio_summary(random_volatilities, portfolios):
    """Compare the alphabetical portfolios with the distribution of random portfolios."""
    observed = portfolios[random_volatilities.columns].std()
    table = pd.DataFrame(
        {
            "alphabetical_volatility_pct": observed * 100,
            "random_mean_volatility_pct": random_volatilities.mean() * 100,
            "random_p5_volatility_pct": random_volatilities.quantile(0.05) * 100,
            "random_p95_volatility_pct": random_volatilities.quantile(0.95) * 100,
            "percentile_of_alphabetical": (random_volatilities < observed).mean() * 100,
        }
    )
    return table.rename_axis("n_stocks")


def rolling_betas(simulated, market, window=config.ROLLING_WINDOW):
    """Return rolling OLS betas for each row of simulated stock returns."""
    x = np.lib.stride_tricks.sliding_window_view(market, window)
    x = x - x.mean(axis=1, keepdims=True)
    y = np.lib.stride_tricks.sliding_window_view(simulated, window, axis=1)
    return np.einsum("swt,wt->sw", y, x) / (x**2).sum(axis=1)


def constant_beta_simulation(stock, market, rng, simulations=config.BETA_SIMULATIONS):
    """Simulate rolling betas when the true beta equals its full-sample estimate.

    Observed market returns are retained and regression residuals are resampled with replacement.
    Each row describes the rolling betas of one simulated history.
    """
    model = fit_market_model(stock, market)
    residuals = model.resid.to_numpy()
    shocks = rng.choice(residuals, size=(simulations, len(stock)))
    betas = rolling_betas(model.fittedvalues.to_numpy() + shocks, market.to_numpy())
    return pd.DataFrame(
        {
            "standard_deviation": betas.std(axis=1, ddof=1),
            "minimum": betas.min(axis=1),
            "maximum": betas.max(axis=1),
        }
    )


def simulation_statistics(random_summary, simulated_betas, observed_dispersion):
    """Simulation results cited in Sections 3 and 6 of the paper."""
    dispersion = simulated_betas["standard_deviation"]
    percentile = random_summary["percentile_of_alphabetical"]
    return pd.Series(
        {
            "ew5_more_volatile_than": percentile[5],
            "ew25_less_volatile_than": 100 - percentile[25],
            "simulated_beta_sd_mean": dispersion.mean(),
            "simulated_beta_sd_p5": dispersion.quantile(0.05),
            "simulated_beta_sd_p95": dispersion.quantile(0.95),
            "observed_beta_sd": observed_dispersion,
            "simulated_histories_at_least_as_dispersed": (dispersion >= observed_dispersion).mean()
            * 100,
            "simulated_beta_minimum_median": simulated_betas["minimum"].median(),
            "simulated_beta_maximum_median": simulated_betas["maximum"].median(),
        }
    )
