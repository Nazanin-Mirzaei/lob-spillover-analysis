
import numpy as np

from lob_dynamics.estimation.identification import (
    compute_numerical_jacobian,
)


def _validate_inputs(theta, omega, n_obs):
    theta = np.asarray(theta, dtype=float)
    omega = np.asarray(omega, dtype=float)

    if theta.shape != (7,):
        raise ValueError("theta must have shape (7,).")

    if omega.shape != (9, 9):
        raise ValueError("omega must have shape (9, 9).")

    if not np.isfinite(theta).all():
        raise ValueError("theta contains non-finite values.")

    if not np.isfinite(omega).all():
        raise ValueError("omega contains non-finite values.")

    if not np.allclose(omega, omega.T, rtol=1e-8, atol=1e-10):
        raise ValueError("omega must be symmetric.")

    if np.any(np.diag(omega) <= 0):
        raise ValueError("omega must have a positive diagonal.")

    if not isinstance(n_obs, (int, np.integer)) or n_obs <= 0:
        raise ValueError("n_obs must be a positive integer.")

    return theta, omega


def build_gmm_weight_matrix(
    omega,
    weight_type="diagonal",
    regularized_correlation=None,
):
    omega = np.asarray(omega, dtype=float)

    if omega.shape != (9, 9):
        raise ValueError("omega must have shape (9, 9).")

    if weight_type == "diagonal":
        return np.diag(1.0 / np.diag(omega))

    if weight_type == "regularized_full":
        if regularized_correlation is None:
            raise ValueError(
                "regularized_correlation is required "
                "for regularized_full weighting."
            )

        correlation = np.asarray(
            regularized_correlation,
            dtype=float,
        )

        if correlation.shape != (9, 9):
            raise ValueError(
                "regularized_correlation must have shape (9, 9)."
            )

        if not np.isfinite(correlation).all():
            raise ValueError(
                "regularized_correlation contains non-finite values."
            )

        if not np.allclose(
            correlation,
            correlation.T,
            rtol=1e-8,
            atol=1e-10,
        ):
            raise ValueError(
                "regularized_correlation must be symmetric."
            )

        scales = np.sqrt(np.diag(omega))
        inverse_scales = 1.0 / scales

        # W = D^(-1) R_reg^(-1) D^(-1)
        inverse_correlation_scaled = np.linalg.solve(
            correlation,
            np.diag(inverse_scales),
        )

        weight = (
            np.diag(inverse_scales)
            @ inverse_correlation_scaled
        )

        return 0.5 * (weight + weight.T)

    raise ValueError(
        "weight_type must be 'diagonal' or 'regularized_full'."
    )


def compute_sandwich_covariance(
    theta,
    omega,
    n_obs,
    weight_type="diagonal",
    regularized_correlation=None,
    relative_step=1e-5,
):
    theta, omega = _validate_inputs(theta, omega, n_obs)

    weight = build_gmm_weight_matrix(
        omega=omega,
        weight_type=weight_type,
        regularized_correlation=regularized_correlation,
    )

    jacobian = compute_numerical_jacobian(
        theta,
        relative_step=relative_step,
    )

    # Scale parameter coordinates to improve numerical conditioning.
    parameter_scales = np.maximum(np.abs(theta), 1e-8)
    scaled_jacobian = jacobian * parameter_scales[None, :]

    bread = scaled_jacobian.T @ weight @ scaled_jacobian
    meat = (
        scaled_jacobian.T
        @ weight
        @ omega
        @ weight
        @ scaled_jacobian
    )

    bread = 0.5 * (bread + bread.T)
    meat = 0.5 * (meat + meat.T)

    identity = np.eye(bread.shape[0])
    bread_inverse = np.linalg.solve(bread, identity)

    scaled_covariance = (
        bread_inverse
        @ meat
        @ bread_inverse.T
    ) / n_obs

    scaled_covariance = (
        scaled_covariance + scaled_covariance.T
    ) / 2.0

    scale_matrix = np.diag(parameter_scales)

    covariance = (
        scale_matrix
        @ scaled_covariance
        @ scale_matrix
    )

    covariance = 0.5 * (covariance + covariance.T)

    eigenvalues = np.linalg.eigvalsh(covariance)

    standard_errors = np.sqrt(
        np.maximum(np.diag(covariance), 0.0)
    )

    relative_standard_errors = (
        standard_errors / np.abs(theta)
    ) * 100.0

    return {
        "parameters": theta,
        "jacobian": jacobian,
        "weight_matrix": weight,
        "covariance": covariance,
        "standard_errors": standard_errors,
        "relative_standard_errors": relative_standard_errors,
        "minimum_eigenvalue": float(eigenvalues.min()),
        "maximum_eigenvalue": float(eigenvalues.max()),
        "covariance_condition_number": float(
            np.linalg.cond(covariance)
        ),
        "bread_condition_number": float(
            np.linalg.cond(bread)
        ),
        "n_obs": n_obs,
        "weight_type": weight_type,
    }
