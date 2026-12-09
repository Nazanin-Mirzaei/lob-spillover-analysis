"""Autocorrelation diagnostics for limit order book time series."""

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf


def analyze_autocorrelation(
    series: pd.Series,
    lags: int = 20,
    ljung_box_lags: tuple[int, ...] = (5, 10, 20),
) -> dict:
    """Calculate ACF and Ljung-Box statistics for a time series."""

    x = pd.Series(series, dtype="float64").dropna()

    if len(x) <= max(lags, max(ljung_box_lags)):
        raise ValueError("Not enough observations for the requested lags.")

    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("The series contains non-finite values.")

    acf_values = acf(x, nlags=lags, fft=True)

    lb = acorr_ljungbox(
        x,
        lags=list(ljung_box_lags),
        return_df=True,
    )

    acf_table = pd.DataFrame({
        "lag": np.arange(len(acf_values)),
        "acf": acf_values,
    })

    return {
        "n_obs": len(x),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "acf": acf_table,
        "ljung_box": lb,
    }
