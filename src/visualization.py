"""Figures of the paper.

The published figures in paper/figures were typeset with LaTeX. The functions below use the
Computer Modern fonts bundled with Matplotlib, so no LaTeX installation is required.
"""

import logging

import matplotlib.pyplot as plt

import config
from portfolio_analysis import random_selection_volatility

EQUAL, VALUE = "navy", "darkred"
EXPANDING, ROLLING = "navy", "darkred"
SMALL, WIDE = (3.15, 2.55), (6.5, 4.1)
MARKER = {"linewidth": 1.5, "markersize": 4.5}

STYLE = {
    "font.family": "cmr10",
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "figure.dpi": 130,
    "pdf.fonttype": 42,
}


def set_style():
    plt.rcParams.update(STYLE)
    # Font subsetting logs harmless warnings about timestamps in the bundled fonts.
    logging.getLogger("fontTools").setLevel(logging.ERROR)


def save_figure(figure, name, folder=config.RESULTS / "figures"):
    """Save a vector PDF and a PNG without software or date metadata."""
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {"Creator": None, "Producer": None, "CreationDate": None}
    figure.savefig(folder / f"{name}.pdf", metadata=metadata)
    figure.savefig(folder / f"{name}.png", dpi=300, metadata={"Software": None})


def _size_axes(ylabel, ylim):
    figure, ax = plt.subplots(figsize=SMALL, layout="constrained")
    ax.set(xlabel="Number of stocks", ylabel=ylabel, xticks=config.PORTFOLIO_SIZES, ylim=ylim)
    return figure, ax


def plot_portfolio_volatility(summary, stock_returns):
    """Figure 1, left panel."""
    figure, ax = _size_axes("Monthly volatility (%)", (4.5, 8.2))
    expected = random_selection_volatility(stock_returns, range(5, 51)) * 100
    ax.plot(expected, color="gray", linestyle="--", linewidth=1.1, label="Random selection")
    ax.plot(
        summary["volatility_pct"],
        color=EQUAL,
        marker="o",
        label="Alphabetical portfolios",
        **MARKER,
    )
    ax.legend()
    return figure


def plot_variance_share(decomposition):
    """Figure 1, right panel."""
    figure, ax = _size_axes("Individual-variance share (%)", (0, 70))
    ax.plot(decomposition["variance_share_pct"], color=EQUAL, marker="o", **MARKER)
    return figure


def plot_weighting_volatility(comparison):
    """Figure 2, left panel."""
    figure, ax = _size_axes("Monthly volatility (%)", (4.3, 8))
    ax.plot(
        comparison["ew_volatility_pct"], color=EQUAL, marker="o", label="Equal-weighted", **MARKER
    )
    ax.plot(
        comparison["vw_volatility_pct"], color=VALUE, marker="s", label="Value-weighted", **MARKER
    )
    ax.legend()
    return figure


def plot_effective_stocks(comparison):
    """Figure 2, right panel."""
    figure, ax = _size_axes("Effective number of stocks", (0, 53))
    ax.plot(1 / comparison["ew_hhi"], color=EQUAL, marker="o", label="Equal-weighted", **MARKER)
    ax.plot(
        comparison["vw_effective_stocks"], color=VALUE, marker="s", label="Value-weighted", **MARKER
    )
    ax.legend()
    return figure


def plot_volatility_estimates(volatility):
    """Figure 3."""
    figure, axes = plt.subplots(2, 1, figsize=WIDE, sharex=True, layout="constrained")
    titles = {"stock": "Panel A: WESCO International (WCC)", "market": "Panel B: S&P 500"}
    for ax, (series, title) in zip(axes, titles.items()):
        ax.plot(
            volatility[f"{series}_expanding"],
            color=EXPANDING,
            linewidth=1.5,
            label="Expanding window",
        )
        ax.plot(
            volatility[f"{series}_rolling"],
            color=ROLLING,
            linewidth=1.1,
            label="12-month rolling window",
        )
        ax.set_title(title, fontsize=10)
        ax.set_ylabel("Monthly volatility (%)")
        ax.set_ylim(0)
    axes[0].legend(loc="upper left")
    return figure


def plot_beta_estimates(betas):
    """Figure 4."""
    expanding, rolling = betas["expanding"], betas["rolling"]
    full_sample_beta = expanding["beta"].iloc[-1]
    figure, ax = plt.subplots(figsize=(6.5, 3.5), layout="constrained")
    bands = (
        ("Rolling 95% CI", rolling, ROLLING, 0.12),
        ("Expanding 95% CI", expanding, EXPANDING, 0.22),
    )
    for label, estimates, color, alpha in bands:
        ax.fill_between(
            betas.index,
            estimates["lower"],
            estimates["upper"],
            color=color,
            alpha=alpha,
            lw=0,
            label=label,
        )
    ax.plot(rolling["beta"], color=ROLLING, linewidth=1.1, label="12-month rolling beta")
    ax.plot(expanding["beta"], color=EXPANDING, linewidth=1.5, label="Expanding beta")
    ax.axhline(
        full_sample_beta,
        color="black",
        linestyle="--",
        linewidth=0.9,
        label=f"Full-sample beta ({full_sample_beta:.2f})",
    )
    ax.axhline(1, color="gray", linestyle=":", linewidth=0.9, label="Beta of one")
    ax.set(ylabel="Market beta", ylim=(-4, 14))
    ax.legend(ncol=3, loc="upper center")
    return figure
