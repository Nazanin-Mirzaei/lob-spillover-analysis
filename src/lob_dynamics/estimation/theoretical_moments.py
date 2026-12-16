
import numpy as np


PARAMETER_NAMES = (
    "v_bar_1",
    "v_bar_2",
    "nu_1",
    "nu_2",
    "sigma_1",
    "sigma_2",
    "rho",
)


def parameter_vector_to_dict(theta):
    """
    Convert a seven-element parameter vector into a named dictionary.
    """
    theta = np.asarray(theta, dtype=float)

    if theta.shape != (7,):
        raise ValueError("theta must contain exactly seven parameters.")

    return dict(zip(PARAMETER_NAMES, theta))


def validate_parameters(params):
    """
    Validate the parameters of the two-asset M_R model.
    """
    missing = set(PARAMETER_NAMES) - set(params)

    if missing:
        raise ValueError(f"Missing parameters: {sorted(missing)}")

    values = np.array(
        [params[name] for name in PARAMETER_NAMES],
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError("All parameters must be finite.")

    v_bar_1, v_bar_2, nu_1, nu_2, sigma_1, sigma_2, rho = values

    if v_bar_1 <= 0 or v_bar_2 <= 0:
        raise ValueError("Baseline inputs must be positive.")

    if nu_1 <= 0 or nu_2 <= 0:
        raise ValueError("Mean-reversion rates must be positive.")

    if sigma_1 < 0 or sigma_2 < 0:
        raise ValueError("Volatility coefficients cannot be negative.")

    if not -1 <= rho <= 1:
        raise ValueError("rho must be between -1 and 1.")

    if 2 * nu_1 <= sigma_1**2:
        raise ValueError("MSFT variance is not finite: require 2*nu_1 > sigma_1**2.")

    if 2 * nu_2 <= sigma_2**2:
        raise ValueError("INTC variance is not finite: require 2*nu_2 > sigma_2**2.")

    denominator = nu_1 + nu_2 - rho * sigma_1 * sigma_2

    if denominator <= 0:
        raise ValueError("Cross-second-moment denominator must be positive.")


def compute_theoretical_moments(theta, lag=1, sampling_interval=1.0):
    """
    Compute the nine theoretical moments of the two-asset M_R model.

    Moment vector:
        [mu_1, mu_2,
         Q_11, Q_21, Q_22,
         P_11, P_21, P_12, P_22]

    P(h) = E[V_(t+h) V_t'].
    """
    params = (
        parameter_vector_to_dict(theta)
        if not isinstance(theta, dict)
        else theta
    )

    validate_parameters(params)

    if lag < 0:
        raise ValueError("lag cannot be negative.")

    if sampling_interval <= 0:
        raise ValueError("sampling_interval must be positive.")

    v_bar = np.array([
        params["v_bar_1"],
        params["v_bar_2"]
    ])

    nu = np.array([
        params["nu_1"],
        params["nu_2"]
    ])

    sigma = np.array([
        params["sigma_1"],
        params["sigma_2"]
    ])

    rho = float(params["rho"])

    # 1. Stationary mean vector
    mean = v_bar / nu

    # 2. Stationary covariance matrix
    variance_1 = (
        mean[0]**2 * sigma[0]**2
        / (2 * nu[0] - sigma[0]**2)
    )

    variance_2 = (
        mean[1]**2 * sigma[1]**2
        / (2 * nu[1] - sigma[1]**2)
    )

    cross_denominator = (
        nu[0] + nu[1] - rho * sigma[0] * sigma[1]
    )

    covariance_12 = (
        rho * sigma[0] * sigma[1] * mean[0] * mean[1]
        / cross_denominator
    )

    covariance = np.array([
        [variance_1, covariance_12],
        [covariance_12, variance_2]
    ])

    # 3. Raw second-moment matrix
    raw_second = covariance + np.outer(mean, mean)

    # 4. Lagged covariance matrix
    h = lag * sampling_interval

    transition = np.diag(np.exp(-nu * h))

    lagged_covariance = transition @ covariance

    # 5. Lagged raw-moment matrix
    lagged_raw = (
        lagged_covariance + np.outer(mean, mean)
    )

    # 6. Construct the nine-element moment vector
    moment_vector = np.concatenate([
        mean,
        np.array([
            raw_second[0, 0],
            raw_second[1, 0],
            raw_second[1, 1]
        ]),
        lagged_raw.flatten(order="F")
    ])

    return {
        "mean": mean,
        "covariance": covariance,
        "raw_second": raw_second,
        "lagged_covariance": lagged_covariance,
        "lagged_raw": lagged_raw,
        "moment_vector": moment_vector,
    }
