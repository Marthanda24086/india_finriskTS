"""Exploratory Data Analysis (EDA) plotting routines."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns


def setup_style() -> None:
    plt.style.use(
        "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
    )
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["font.size"] = 10


def plot_price_and_returns(
    df: pd.DataFrame,
    date_col: str = "Date",
    close_col: str = "Close",
    ticker: str = "NIFTY 50",
    output_path: str | Path | None = None,
) -> None:
    """Plot price level and daily log returns side-by-side or stacked."""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    prices = df[close_col]
    returns = np.log(prices / prices.shift(1))

    ax1.plot(df.index, prices, color="#1f77b4", linewidth=1.2)
    ax1.set_title(f"{ticker} — Daily Closing Level")
    ax1.set_ylabel("Index Level")

    ax2.plot(df.index, returns, color="#d62728", linewidth=0.6, alpha=0.7)
    ax2.set_title(f"{ticker} — Daily Log Returns")
    ax2.set_ylabel("Log Return")
    ax2.set_xlabel("Date")

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    plt.close()


def plot_rolling_volatility(
    returns: pd.Series,
    window: int = 21,
    annualization_factor: float = np.sqrt(252),
    ticker: str = "NIFTY 50",
    output_path: str | Path | None = None,
) -> None:
    """Plot annualized rolling standard deviation."""
    setup_style()
    rolling_vol = returns.rolling(window).std() * annualization_factor * 100

    plt.figure(figsize=(12, 4))
    plt.plot(returns.index, rolling_vol, color="#2ca02c", linewidth=1.2)
    plt.title(f"{ticker} — {window}-Day Rolling Annualised Volatility (%)")
    plt.ylabel("Annualised Vol (%)")
    plt.xlabel("Date")

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    plt.close()


def plot_vix_vs_realised_vol(
    vix: pd.Series,
    returns: pd.Series,
    window: int = 22,
    output_path: str | Path | None = None,
) -> None:
    """Compare India VIX (implied) vs Trailing Realised Volatility."""
    setup_style()
    rv = returns.rolling(window).std() * np.sqrt(252) * 100

    aligned = pd.DataFrame({"India VIX": vix, "Realised Vol (22d)": rv}).dropna()

    plt.figure(figsize=(12, 4.5))
    plt.plot(
        aligned.index,
        aligned["India VIX"],
        label="India VIX (Implied)",
        color="#ff7f0e",
        linewidth=1.2,
    )
    plt.plot(
        aligned.index,
        aligned["Realised Vol (22d)"],
        label="22-Day Trailing Realised Vol",
        color="#1f77b4",
        linewidth=1.0,
        alpha=0.8,
    )
    plt.title("Implied Volatility (India VIX) vs Trailing Realised Volatility")
    plt.ylabel("Vol (%)")
    plt.legend()

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    plt.close()


def plot_return_distribution(
    returns: pd.Series,
    ticker: str = "NIFTY 50",
    output_path: str | Path | None = None,
) -> None:
    """Histogram with Gaussian overlay and Normal Q-Q plot to inspect heavy tails."""
    setup_style()
    clean_ret = returns.dropna()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    # Histogram & KDE
    sns.histplot(clean_ret, kde=True, stat="density", ax=ax1, color="#3470a3", alpha=0.5, bins=60)
    mu, std = stats.norm.fit(clean_ret)
    x = np.linspace(clean_ret.min(), clean_ret.max(), 200)
    ax1.plot(x, stats.norm.pdf(x, mu, std), "r--", linewidth=1.5, label="Normal Fit")
    kurt = stats.kurtosis(clean_ret)
    skew = stats.skew(clean_ret)
    ax1.set_title(f"Return Density (Kurtosis: {kurt:.2f}, Skew: {skew:.2f})")
    ax1.legend()

    # Q-Q Plot
    stats.probplot(clean_ret, dist="norm", plot=ax2)
    ax2.set_title(f"{ticker} Normal Q-Q Plot")

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    plt.close()


def plot_correlation_heatmap(
    df: pd.DataFrame,
    title: str = "Asset Return Correlation",
    output_path: str | Path | None = None,
) -> None:
    """Plot correlation heatmap."""
    setup_style()
    corr = df.corr()

    plt.figure(figsize=(7, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", cbar=True, vmin=-1, vmax=1)
    plt.title(title)

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    plt.close()


def plot_acf_pacf(
    returns: pd.Series,
    lags: int = 40,
    output_path: str | Path | None = None,
) -> None:
    """Plot ACF of raw returns, squared returns, and absolute returns to show stylised facts."""
    setup_style()
    import statsmodels.api as sm

    clean_ret = returns.dropna()
    sq_ret = clean_ret**2
    abs_ret = np.abs(clean_ret)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 7), sharex=True)

    sm.graphics.tsa.plot_acf(
        clean_ret,
        lags=lags,
        ax=ax1,
        alpha=0.05,
        title="ACF of Raw Log Returns (No Autocorrelation)",
    )
    sm.graphics.tsa.plot_acf(
        sq_ret,
        lags=lags,
        ax=ax2,
        alpha=0.05,
        title="ACF of Squared Returns (Volatility Clustering)",
    )
    sm.graphics.tsa.plot_acf(
        abs_ret,
        lags=lags,
        ax=ax3,
        alpha=0.05,
        title="ACF of Absolute Returns (Long-Memory Volatility)",
    )

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path)
    plt.close()
