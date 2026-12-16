import numpy as np
from scipy.optimize import minimize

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


def _validate_gmm_inputs(data, initial_theta, omega):
    values = np.asarray(data, dtype=float)
    theta = np.asarray(initial_theta, dtype=float)
    hac = np.asarray(omega, dtype=float)

    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Data must have exactly two columns.")

    if values.shape[0] < 3 or not np.isfinite(values).all():
        raise ValueError("Data must contain at least three finite rows.")

    if (values <= 0).any():
        raise ValueError("Depth observations must be positive.")

    if theta.shape != (7,) or not np.isfinite(theta).all():
        raise ValueError("initial_theta must contain seven finite parameters.")

    if (theta <= 0).any():
        raise ValueError(
            "All initial parameters must be positive under this scaling."
        )

    if theta[6] >= 0.99:
        raise ValueError("Initial rho must be smaller than 0.99.")

    if hac.shape != (9, 9) or not np.isfinite(hac).all():
        raise ValueError("omega must be a finite 9 x 9 matrix.")

    if not np.allclose(hac, hac.T, rtol=1e-8, atol=1e-8):
        raise ValueError("omega must be symmetric.")

    if (np.diag(hac) <= 0).any():
        raise ValueError("HAC diagonal must be positive.")

    return values, theta, hac


def _common_window_moment_vector(values):
    """
    Compute the nine M_R moments over the common N-1 window.

    Moment order:
    [mean_1, mean_2, Q_11, Q_21, Q_22,
     P_11, P_21, P_12, P_22]
    """
    past = values[:-1]
    future = values[1:]

    mean = past.mean(axis=0)
    raw_second = past.T @ past / len(past)
    lagged_raw = future.T @ past / len(past)

    return np.concatenate([
        mean,
        np.array([
            raw_second[0, 0],
            raw_second[1, 0],
            raw_second[1, 1],
        ]),
        lagged_raw.reshape(4, order="F"),
    ])


def _theoretical_vector(theta):
    result = compute_mr_theoretical_moments(
        v_bar=theta[:2],
        nu=theta[2:4],
        sigma=theta[4:6],
        rho=theta[6],
        delta=1.0,
        max_lag=1,
    )

    return np.asarray(result["moment_vector"], dtype=float)


def _parameter_bounds(initial_theta):
    return [
        (0.01, 100.0),
        (0.01, 100.0),
        (0.01, 100.0),
        (0.01, 100.0),
        (0.01, 100.0),
        (0.01, 100.0),
        (-0.99 / initial_theta[6], 0.99 / initial_theta[6]),
    ]


def _finite_second_moment_constraint(scaled_theta, initial_theta):
    theta = scaled_theta * initial_theta
    nu = theta[2:4]
    sigma = theta[4:6]

    return 2.0 * nu - sigma**2 - 1e-10


def regularize_hac_correlation(omega, target_condition_number):
    """
    Regularize the HAC correlation matrix by eigenvalue flooring,
    then restore a unit diagonal.
    """
    hac = np.asarray(omega, dtype=float)

    if hac.ndim != 2 or hac.shape[0] != hac.shape[1]:
        raise ValueError("omega must be a square matrix.")

    if not np.isfinite(hac).all():
        raise ValueError("omega must contain only finite values.")

    if not np.allclose(hac, hac.T, rtol=1e-8, atol=1e-8):
        raise ValueError("omega must be symmetric.")

    if (
        not np.isscalar(target_condition_number)
        or not np.isfinite(target_condition_number)
        or target_condition_number <= 1
    ):
        raise ValueError("target_condition_number must be greater than 1.")

    diagonal = np.diag(hac)

    if (diagonal <= 0).any():
        raise ValueError("HAC diagonal must be positive.")

    scale = np.sqrt(diagonal)
    correlation_matrix = hac / np.outer(scale, scale)
    correlation_matrix = (
        correlation_matrix + correlation_matrix.T
    ) / 2.0

    eigenvalues, eigenvectors = np.linalg.eigh(correlation_matrix)

    if eigenvalues.max() <= 0:
        raise ValueError("Invalid HAC eigenvalues.")

    eigenvalue_floor = (
        eigenvalues.max() / target_condition_number
    )

    regularized_eigenvalues = np.maximum(
        eigenvalues,
        eigenvalue_floor,
    )

    regularized_matrix = (
        eigenvectors
        @ np.diag(regularized_eigenvalues)
        @ eigenvectors.T
    )

    regularized_scale = np.sqrt(np.diag(regularized_matrix))

    regularized_matrix = (
        regularized_matrix
        / np.outer(regularized_scale, regularized_scale)
    )

    regularized_matrix = (
        regularized_matrix + regularized_matrix.T
    ) / 2.0

    final_eigenvalues = np.linalg.eigvalsh(regularized_matrix)

    actual_condition_number = (
        final_eigenvalues.max() / final_eigenvalues.min()
    )

    return regularized_matrix, float(actual_condition_number)


def run_diagonal_gmm(data, initial_theta, omega):
    """
    Estimate the M_R model using diagonal HAC weighting.
    """
    values, initial_theta, hac = _validate_gmm_inputs(
        data, initial_theta, omega
    )

    sample_vector = _common_window_moment_vector(values)
    moment_scale = np.sqrt(np.diag(hac))

    def objective(scaled_theta):
        theta = scaled_theta * initial_theta

        try:
            model_vector = _theoretical_vector(theta)

            standardized_residual = (
                sample_vector - model_vector
            ) / moment_scale

            value = standardized_residual @ standardized_residual

            if not np.isfinite(value):
                return 1e100

            return float(value)

        except (ValueError, FloatingPointError):
            return 1e100

    result = minimize(
        objective,
        np.ones(7),
        method="SLSQP",
        bounds=_parameter_bounds(initial_theta),
        constraints=[{
            "type": "ineq",
            "fun": lambda scaled_theta: (
                _finite_second_moment_constraint(
                    scaled_theta, initial_theta
                )
            ),
        }],
        options={
            "maxiter": 3000,
            "ftol": 1e-12,
            "disp": False,
        },
    )

    estimated_theta = result.x * initial_theta
    fitted_vector = _theoretical_vector(estimated_theta)
    residuals = sample_vector - fitted_vector

    return {
        "optimizer_result": result,
        "parameters": estimated_theta,
        "sample_moments": sample_vector,
        "fitted_moments": fitted_vector,
        "residuals": residuals,
        "objective": float(result.fun),
    }


def run_regularized_full_hac_gmm(
    data,
    initial_theta,
    omega,
    target_condition_number=1000,
):
    """
    Estimate the M_R model using a regularized full HAC weighting matrix.
    """
    values, initial_theta, hac = _validate_gmm_inputs(
        data, initial_theta, omega
    )

    sample_vector = _common_window_moment_vector(values)
    moment_scale = np.sqrt(np.diag(hac))

    regularized_matrix, actual_condition_number = (
        regularize_hac_correlation(
            hac,
            target_condition_number,
        )
    )

    def objective(scaled_theta):
        theta = scaled_theta * initial_theta

        try:
            model_vector = _theoretical_vector(theta)

            standardized_residual = (
                sample_vector - model_vector
            ) / moment_scale

            weighted_residual = np.linalg.solve(
                regularized_matrix,
                standardized_residual,
            )

            value = standardized_residual @ weighted_residual

            if not np.isfinite(value):
                return 1e100

            return float(value)

        except (
            ValueError,
            FloatingPointError,
            np.linalg.LinAlgError,
        ):
            return 1e100

    optimizer_result = minimize(
        objective,
        np.ones(7),
        method="SLSQP",
        bounds=_parameter_bounds(initial_theta),
        constraints=[{
            "type": "ineq",
            "fun": lambda scaled_theta: (
                _finite_second_moment_constraint(
                    scaled_theta, initial_theta
                )
            ),
        }],
        options={
            "maxiter": 3000,
            "ftol": 1e-12,
            "disp": False,
        },
    )

    estimated_theta = optimizer_result.x * initial_theta
    fitted_vector = _theoretical_vector(estimated_theta)
    residuals = sample_vector - fitted_vector
    relative_errors = residuals / np.abs(sample_vector)
    standardized_residuals = residuals / moment_scale

    regularized_objective = (
        standardized_residuals
        @ np.linalg.solve(
            regularized_matrix,
            standardized_residuals,
        )
    )

    return {
        "optimizer_result": optimizer_result,
        "parameters": estimated_theta,
        "sample_moments": sample_vector,
        "fitted_moments": fitted_vector,
        "residuals": residuals,
        "relative_errors": relative_errors,
        "objective": float(regularized_objective),
        "target_condition_number": target_condition_number,
        "actual_condition_number": actual_condition_number,
        "regularized_matrix": regularized_matrix,
    }
