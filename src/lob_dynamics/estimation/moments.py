
import numpy as np


def _validate_depth_data(data, max_lag):
    """Validate a two-asset positive depth series."""
    values = np.asarray(data, dtype=float)

    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("data must have exactly two columns.")

    if values.shape[0] <= max_lag:
        raise ValueError("Not enough observations for the requested lag.")

    if not np.isfinite(values).all():
        raise ValueError("data contains non-finite values.")

    if (values <= 0).any():
        raise ValueError("Depth values must be strictly positive.")

    if not isinstance(max_lag, int) or isinstance(max_lag, bool):
        raise TypeError("max_lag must be an integer.")

    if max_lag < 1:
        raise ValueError("max_lag must be at least 1.")

    return values


def _build_moment_vector(mean, raw_second, lagged_raw):
    """
    Build the moment vector:
    [mean, vech(Q), vec(P_1), ..., vec(P_L)].

    vech(Q) uses lower-triangular order.
    vec(P) uses column-major order.
    """
    components = [
        np.asarray(mean, dtype=float),
        np.array([
            raw_second[0, 0],
            raw_second[1, 0],
            raw_second[1, 1],
        ]),
    ]

    for lag in sorted(lagged_raw):
        components.append(
            np.asarray(lagged_raw[lag]).reshape(4, order="F")
        )

    return np.concatenate(components)


def compute_sample_moments(data, max_lag=1):
    """
    Compute empirical raw and centered moments for two depth series.

    Definitions:
        m   = E[V_t]
        Q   = E[V_t V_t']
        P_l = E[V_{t+l} V_t']
        S   = Q - m m'
        C_l = P_l - m m'
    """
    values = _validate_depth_data(data, max_lag)
    n_obs = values.shape[0]

    mean = values.mean(axis=0)
    raw_second = values.T @ values / n_obs
    covariance = raw_second - np.outer(mean, mean)

    lagged_raw = {}
    lagged_covariance = {}

    for lag in range(1, max_lag + 1):
        future = values[lag:]
        past = values[:-lag]

        p_lag = future.T @ past / (n_obs - lag)

        lagged_raw[lag] = p_lag
        lagged_covariance[lag] = (
            p_lag - np.outer(mean, mean)
        )

    moment_vector = _build_moment_vector(
        mean,
        raw_second,
        lagged_raw,
    )

    return {
        "n_obs": n_obs,
        "max_lag": max_lag,
        "mean": mean,
        "raw_second": raw_second,
        "covariance": covariance,
        "lagged_raw": lagged_raw,
        "lagged_covariance": lagged_covariance,
        "moment_vector": moment_vector,
    }


def compute_mr_theoretical_moments(
    v_bar,
    nu,
    sigma,
    rho,
    delta=1.0,
    max_lag=1,
):
    """
    Compute stationary theoretical moments for model M_R.

    M_R has no direct spillovers and no latent factor.
    Correlated Brownian shocks are retained.

    Parameter order:
        v_bar = [v_bar_1, v_bar_2]
        nu    = [nu_1, nu_2]
        sigma = [sigma_1, sigma_2]
        rho   = scalar Brownian correlation
    """
    v_bar = np.asarray(v_bar, dtype=float)
    nu = np.asarray(nu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    if v_bar.shape != (2,) or nu.shape != (2,) or sigma.shape != (2,):
        raise ValueError("v_bar, nu and sigma must each have length 2.")

    if not (
        np.isfinite(v_bar).all()
        and np.isfinite(nu).all()
        and np.isfinite(sigma).all()
        and np.isfinite(rho)
        and np.isfinite(delta)
    ):
        raise ValueError("All parameters must be finite.")

    if (v_bar <= 0).any():
        raise ValueError("v_bar must be strictly positive.")

    if (nu <= 0).any():
        raise ValueError("nu must be strictly positive.")

    if (sigma <= 0).any():
        raise ValueError("sigma must be strictly positive.")

    if abs(rho) >= 1:
        raise ValueError("rho must satisfy -1 < rho < 1.")

    if delta <= 0:
        raise ValueError("delta must be strictly positive.")

    if not isinstance(max_lag, int) or isinstance(max_lag, bool):
        raise TypeError("max_lag must be an integer.")

    if max_lag < 1:
        raise ValueError("max_lag must be at least 1.")

    # Finite second-moment conditions
    if (2.0 * nu - sigma**2 <= 0).any():
        raise ValueError(
            "Finite second moments require 2 * nu_i > sigma_i**2."
        )

    # Stationary mean
    mean = v_bar / nu

    # Stationary raw second moments
    raw_second = np.zeros((2, 2), dtype=float)

    raw_second[0, 0] = (
        2.0 * v_bar[0] * mean[0]
        / (2.0 * nu[0] - sigma[0]**2)
    )

    raw_second[1, 1] = (
        2.0 * v_bar[1] * mean[1]
        / (2.0 * nu[1] - sigma[1]**2)
    )

    cross_denominator = (
        nu[0] + nu[1] - rho * sigma[0] * sigma[1]
    )

    if cross_denominator <= 0:
        raise ValueError(
            "The cross second moment is not finite."
        )

    cross_moment = (
        v_bar[0] * mean[1]
        + v_bar[1] * mean[0]
    ) / cross_denominator

    raw_second[0, 1] = cross_moment
    raw_second[1, 0] = cross_moment

    # Stationary covariance
    covariance = raw_second - np.outer(mean, mean)

    # Lagged raw and centered moments
    lagged_raw = {}
    lagged_covariance = {}

    for lag in range(1, max_lag + 1):
        horizon = lag * delta

        transition = np.diag(np.exp(-nu * horizon))

        c_lag = transition @ covariance
        p_lag = c_lag + np.outer(mean, mean)

        lagged_covariance[lag] = c_lag
        lagged_raw[lag] = p_lag

    moment_vector = _build_moment_vector(
        mean,
        raw_second,
        lagged_raw,
    )

    return {
        "mean": mean,
        "raw_second": raw_second,
        "covariance": covariance,
        "lagged_raw": lagged_raw,
        "lagged_covariance": lagged_covariance,
        "moment_vector": moment_vector,
    }
