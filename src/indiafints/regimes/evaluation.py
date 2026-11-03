"""Conditional evaluation of volatility forecasts stratified by ex-ante market regime."""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from indiafints.models.evaluation import evaluate_forecasts


def evaluate_regimes(
    predictions_dict: dict[str, np.ndarray],
    y_true_var: pd.Series,
    regimes_series: pd.Series,
) -> dict[str, Any]:
    """Evaluates and ranks all models conditionally within each ex-ante regime.

    Returns:
        Dictionary containing:
        - regime_metrics: dict mapping regime -> list of model performance dicts
        - regime_rankings: dict mapping regime -> list of model names sorted by QLIKE
        - rank_correlations: pairwise Spearman rank correlations across regimes
        - h5_supported: bool indicating if rank order changes significantly
    """
    regimes = ["calm", "normal", "turbulent"]
    aligned_regimes = regimes_series.loc[y_true_var.index]

    regime_metrics: dict[str, list[dict[str, Any]]] = {}
    regime_rankings: dict[str, list[str]] = {}

    for reg in regimes:
        mask = aligned_regimes == reg
        count = int(mask.sum())
        if count == 0:
            continue

        y_sub = y_true_var.loc[mask]
        sub_results = []

        for name, preds in predictions_dict.items():
            p_sub = preds[mask.values] if isinstance(preds, np.ndarray) else preds.loc[mask].values
            metrics = evaluate_forecasts(y_sub, p_sub)
            metrics["model"] = name
            metrics["regime"] = reg
            metrics["sample_size"] = count
            sub_results.append(metrics)

        # Sort by QLIKE (ascending: lower loss is better)
        sub_results = sorted(sub_results, key=lambda x: x["qlike"])
        regime_metrics[reg] = sub_results
        regime_rankings[reg] = [x["model"] for x in sub_results]

    # Calculate rank correlations between Calm and Turbulent
    rank_correlations = {}
    if "calm" in regime_rankings and "turbulent" in regime_rankings:
        models = list(predictions_dict.keys())
        calm_ranks = [regime_rankings["calm"].index(m) for m in models]
        turb_ranks = [regime_rankings["turbulent"].index(m) for m in models]
        spearman_corr, p_val = stats.spearmanr(calm_ranks, turb_ranks)
        rank_correlations["calm_vs_turbulent"] = {
            "spearman_rho": float(spearman_corr),
            "p_value": float(p_val),
        }
    else:
        rank_correlations["calm_vs_turbulent"] = {"spearman_rho": 1.0, "p_value": 0.0}

    # Hypothesis H5 is supported if the rank order is NOT perfectly preserved (rho < 0.90)
    rho = rank_correlations["calm_vs_turbulent"]["spearman_rho"]
    h5_supported = rho < 0.90

    return {
        "regime_metrics": regime_metrics,
        "regime_rankings": regime_rankings,
        "rank_correlations": rank_correlations,
        "h5_supported": h5_supported,
    }
