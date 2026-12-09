"""ARCH-LM diagnostics for limit order book time series."""

from numbers import Integral

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.ar_model import AutoReg


def fit_ar_and_test_arch(
    series: pd.Series,
    ar_lags: int | list[int] = 5,
    arch_lags: int = 10,
) -> dict:
    """Fit an AR mean model and test its residuals for ARCH effects."""

    x = pd.Series(series, dtype="float64").dropna()

    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("The series contains non-finite values.")

    if isinstance(ar_lags, Integral):
        if ar_lags < 1:
            raise ValueError("ar_lags must be a positive integer.")
        max_ar_lag = int(ar_lags)

    elif isinstance(ar_lags, list):
        if not ar_lags:
            raise ValueError("ar_lags cannot be an empty list.")
        if any(not isinstance(lag, Integral) or lag < 1 for lag in ar_lags):
            raise ValueError("All AR lags must be positive integers.")
        if len(set(ar_lags)) != len(ar_lags):
            raise ValueError("AR lags cannot contain duplicates.")
        max_ar_lag = max(ar_lags)

    else:
        raise TypeError("ar_lags must be an integer or a list of integers.")

    if not isinstance(arch_lags, Integral) or arch_lags < 1:
        raise ValueError("arch_lags must be a positive integer.")

    if len(x) <= max_ar_lag + arch_lags + 1:
        raise ValueError("Not enough observations for the requested lags.")

    model = AutoReg(
        x,
        lags=ar_lags,
        trend="c",
    )

    fitted = model.fit()
    residuals = fitted.resid

    lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(
        residuals,
        nlags=int(arch_lags),
        ddof=len(fitted.params),
    )

    return {
        "n_obs": len(x),
        "n_residuals": len(residuals),
        "ar_lags": ar_lags,
        "arch_lags": int(arch_lags),
        "residuals": residuals,
        "lm_statistic": float(lm_stat),
        "lm_pvalue": float(lm_pvalue),
        "f_statistic": float(f_stat),
        "f_pvalue": float(f_pvalue),
        "ar_model": fitted,
    }
