
"""AR-GARCH estimation and residual diagnostics for LOB time series."""

from numbers import Integral

import numpy as np
import pandas as pd
from arch import arch_model
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def fit_ar_garch(
    series,
    ar_lags,
    distribution="t",
    garch_p=1,
    garch_q=1,
    arch_lags=10,
    ljung_box_lags=(5, 10),
    scale=100.0,
):
    """Fit an AR-GARCH model and diagnose standardized residuals."""

    x = pd.Series(series, dtype="float64").dropna()

    if len(x) == 0:
        raise ValueError("The input series is empty.")

    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("The input series contains non-finite values.")

    if isinstance(ar_lags, Integral):
        ar_lags = [int(ar_lags)]
    else:
        ar_lags = list(ar_lags)

    if not ar_lags or any(
        not isinstance(lag, Integral) or lag < 1 for lag in ar_lags
    ):
        raise ValueError("ar_lags must contain positive integer lags.")

    if len(set(ar_lags)) != len(ar_lags):
        raise ValueError("ar_lags must not contain duplicates.")

    if distribution not in ("normal", "t"):
        raise ValueError("distribution must be 'normal' or 't'.")

    if not isinstance(arch_lags, Integral) or arch_lags < 1:
        raise ValueError("arch_lags must be a positive integer.")

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be positive and finite.")

    x_scaled = x * scale

    model = arch_model(
        x_scaled,
        mean="AR",
        lags=ar_lags,
        vol="GARCH",
        p=garch_p,
        q=garch_q,
        dist=distribution,
        rescale=False,
    )

    fitted = model.fit(disp="off", show_warning=False)

    standardized_residuals = pd.Series(
        fitted.std_resid,
        index=x.index,
        name="standardized_residuals",
    ).dropna()

    # Ljung-Box test on standardized residuals
    lb_resid = acorr_ljungbox(
        standardized_residuals,
        lags=list(ljung_box_lags),
        return_df=True,
    )

    # Ljung-Box test on squared standardized residuals
    lb_squared = acorr_ljungbox(
        standardized_residuals**2,
        lags=list(ljung_box_lags),
        return_df=True,
    )

    # ARCH-LM test on standardized residuals
    lm_stat, lm_pvalue, f_stat, f_pvalue = het_arch(
        standardized_residuals,
        nlags=int(arch_lags),
    )

    result = {
        "n_obs": len(x),
        "n_residuals": len(standardized_residuals),
        "ar_lags": ar_lags,
        "distribution": distribution,
        "scale": scale,
        "convergence_flag": fitted.convergence_flag,
        "convergence_message": fitted.optimization_result.message,
        "loglikelihood": fitted.loglikelihood,
        "aic": fitted.aic,
        "bic": fitted.bic,
        "parameters": fitted.params.to_dict(),
        "standardized_residuals": standardized_residuals,
        "ljung_box_residuals": lb_resid,
        "ljung_box_squared_residuals": lb_squared,
        "arch_lm_statistic": lm_stat,
        "arch_lm_pvalue": lm_pvalue,
        "arch_lm_f_statistic": f_stat,
        "arch_lm_f_pvalue": f_pvalue,
        "model": fitted,
    }

    return result
