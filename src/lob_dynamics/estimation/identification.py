
import numpy as np

from lob_dynamics.estimation.moments import (
    compute_mr_theoretical_moments,
)

PARAMETER_NAMES = (
    "v_bar_1",
    "v_bar_2",
    "nu_1",
    "nu_2",
    "sigma_1",
    "sigma_2",
    "rho",
)


def _validate_theta(theta):
    theta = np.asarray(theta, dtype=float)

    if theta.shape != (7,):
        raise ValueError("theta must contain exactly 7 parameters.")

    if not np.isfinite(theta).all():
        raise ValueError("theta must contain only finite values.")

    return theta


def theoretical_moment_vector(theta, delta=1.0, max_lag=1):
    theta = _validate_theta(theta)

    result = compute_mr_theoretical_moments(
        v_bar=theta[:2],
        nu=theta[2:4],
        sigma=theta[4:6],
        rho=theta[6],
        delta=delta,
        max_lag=max_lag,
    )

    return np.asarray(result["moment_vector"], dtype=float)


def compute_numerical_jacobian(
    theta,
    relative_step=1e-5,
    delta=1.0,
    max_lag=1,
):
    theta = _validate_theta(theta)

    if not np.isfinite(relative_step) or relative_step <= 0:
        raise ValueError("relative_step must be positive and finite.")

    base = theoretical_moment_vector(
        theta,
        delta=delta,
        max_lag=max_lag,
    )

    jacobian = np.zeros((len(base), len(theta)))

    for j in range(len(theta)):
        step = relative_step * max(abs(theta[j]), 1e-6)

        theta_plus = theta.copy()
        theta_minus = theta.copy()

        theta_plus[j] += step
        theta_minus[j] -= step

        moments_plus = theoretical_moment_vector(
            theta_plus,
            delta=delta,
            max_lag=max_lag,
        )

        moments_minus = theoretical_moment_vector(
            theta_minus,
            delta=delta,
            max_lag=max_lag,
        )

        jacobian[:, j] = (
            moments_plus - moments_minus
        ) / (2.0 * step)

    return jacobian


def standardize_jacobian(jacobian, theta, moment_scales):
    jacobian = np.asarray(jacobian, dtype=float)
    theta = _validate_theta(theta)
    moment_scales = np.asarray(moment_scales, dtype=float)

    if jacobian.ndim != 2:
        raise ValueError("jacobian must be a two-dimensional array.")

    if jacobian.shape[1] != len(theta):
        raise ValueError("Jacobian column count must match theta.")

    if jacobian.shape[0] != len(moment_scales):
        raise ValueError("Moment scales must match Jacobian rows.")

    if not np.isfinite(jacobian).all():
        raise ValueError("jacobian must contain finite values.")

    if (
        not np.isfinite(moment_scales).all()
        or np.any(moment_scales <= 0)
    ):
        raise ValueError("moment_scales must be positive and finite.")

    parameter_scales = np.maximum(np.abs(theta), 1e-8)

    return (
        jacobian * parameter_scales[np.newaxis, :]
    ) / moment_scales[:, np.newaxis]


def analyze_local_identification(
    theta,
    omega,
    relative_step=1e-5,
    delta=1.0,
    max_lag=1,
):
    theta = _validate_theta(theta)
    omega = np.asarray(omega, dtype=float)

    n_moments = len(
        theoretical_moment_vector(
            theta,
            delta=delta,
            max_lag=max_lag,
        )
    )

    if omega.shape != (n_moments, n_moments):
        raise ValueError("omega has an incompatible shape.")

    if not np.isfinite(omega).all():
        raise ValueError("omega must contain finite values.")

    if not np.allclose(omega, omega.T, rtol=1e-10, atol=1e-10):
        raise ValueError("omega must be symmetric.")

    diagonal = np.diag(omega)

    if np.any(diagonal <= 0):
        raise ValueError("HAC diagonal must be positive.")

    jacobian = compute_numerical_jacobian(
        theta,
        relative_step=relative_step,
        delta=delta,
        max_lag=max_lag,
    )

    moment_scales = np.sqrt(diagonal)

    standardized_jacobian = standardize_jacobian(
        jacobian,
        theta,
        moment_scales,
    )

    singular_values = np.linalg.svd(
        standardized_jacobian,
        compute_uv=False,
    )

    tolerance = (
        max(standardized_jacobian.shape)
        * np.finfo(float).eps
        * singular_values[0]
    )

    rank = int(np.sum(singular_values > tolerance))

    condition_number = (
        singular_values[0] / singular_values[-1]
        if singular_values[-1] > 0
        else np.inf
    )

    return {
        "theta": theta.copy(),
        "jacobian": jacobian,
        "standardized_jacobian": standardized_jacobian,
        "singular_values": singular_values,
        "rank": rank,
        "n_parameters": len(theta),
        "n_moments": n_moments,
        "tolerance": tolerance,
        "condition_number": condition_number,
        "full_column_rank": rank == len(theta),
    }


def identification_step_sensitivity(
    theta,
    omega,
    step_sizes=(1e-4, 1e-5, 1e-6),
    delta=1.0,
    max_lag=1,
):
    results = []

    for step_size in step_sizes:
        result = analyze_local_identification(
            theta=theta,
            omega=omega,
            relative_step=step_size,
            delta=delta,
            max_lag=max_lag,
        )

        results.append({
            "step_size": step_size,
            "rank": result["rank"],
            "smallest_singular_value": result["singular_values"][-1],
            "largest_singular_value": result["singular_values"][0],
            "condition_number": result["condition_number"],
        })

    return results
