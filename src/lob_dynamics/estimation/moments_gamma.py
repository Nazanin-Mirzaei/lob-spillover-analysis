
import numpy as np
from scipy.linalg import expm


PARAMETER_NAMES_GAMMA = (
    "v_bar_1",
    "v_bar_2",
    "nu_1",
    "nu_2",
    "sigma_1",
    "sigma_2",
    "rho",
    "gamma_12",
    "gamma_21",
)


def _validate_gamma_parameters(theta):
    theta = np.asarray(theta, dtype=float)

    if theta.shape != (9,):
        raise ValueError("theta must contain exactly 9 parameters.")

    if not np.isfinite(theta).all():
        raise ValueError("All parameters must be finite.")

    v_bar = theta[:2]
    nu = theta[2:4]
    sigma = theta[4:6]
    rho = theta[6]
    gamma = theta[7:9]

    if np.any(v_bar <= 0):
        raise ValueError("Baseline inputs must be positive.")

    if np.any(nu <= 0):
        raise ValueError("Mean-reversion parameters must be positive.")

    if np.any(sigma <= 0):
        raise ValueError("Volatility parameters must be positive.")

    if not (-1.0 < rho < 1.0):
        raise ValueError("rho must lie strictly between -1 and 1.")

    if np.any(gamma < 0):
        raise ValueError("Spillover coefficients must be nonnegative.")

    return theta


def _is_nonsingular_m_matrix(matrix, tolerance=1e-10):
    """
    Numerical check for a nonsingular M-matrix.

    A nonsingular M-matrix must be a Z-matrix
    with a nonnegative inverse.
    """
    matrix = np.asarray(matrix, dtype=float)

    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0.0)

    if np.any(off_diagonal > tolerance):
        return False

    try:
        inverse = np.linalg.solve(
            matrix,
            np.eye(matrix.shape[0])
        )
    except np.linalg.LinAlgError:
        return False

    scale = max(1.0, np.max(np.abs(inverse)))

    return bool(np.all(inverse >= -tolerance * scale))


def compute_gamma_theoretical_moments(
    theta,
    delta=1.0,
    max_lag=1,
):
    """
    Compute stationary and lagged theoretical moments
    for the no-factor spillover model M_gamma.

    Parameter order:
    [v_bar_1, v_bar_2, nu_1, nu_2,
     sigma_1, sigma_2, rho, gamma_12, gamma_21]

    Moment-vector order:
    [mean_1, mean_2,
     Q_11, Q_21, Q_22,
     P_1(11), P_1(21), P_1(12), P_1(22), ...]

    where P_h = E[V_(t+h) V_t'].
    """

    theta = _validate_gamma_parameters(theta)

    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("delta must be positive and finite.")

    if (
        not isinstance(max_lag, int)
        or isinstance(max_lag, bool)
        or max_lag < 1
    ):
        raise ValueError("max_lag must be a positive integer.")

    v_bar = theta[:2]
    nu = theta[2:4]
    sigma = theta[4:6]
    rho = theta[6]
    gamma_12, gamma_21 = theta[7:9]

    # Drift matrix
    A = np.array([
        [nu[0], -gamma_12],
        [-gamma_21, nu[1]],
    ])

    # First-moment stability condition
    if nu[0] * nu[1] <= gamma_12 * gamma_21:
        raise ValueError(
            "Drift matrix A is not a nonsingular M-matrix."
        )

    if not _is_nonsingular_m_matrix(A):
        raise ValueError(
            "Drift matrix A failed the M-matrix check."
        )

    # Stationary mean
    mean = np.linalg.solve(A, v_bar)

    if np.any(mean <= 0):
        raise ValueError(
            "Stationary mean must be strictly positive."
        )

    # Second-moment operator K2
    K2 = np.array([
        [
            2.0 * nu[0] - sigma[0] ** 2,
            -2.0 * gamma_12,
            0.0,
        ],
        [
            -gamma_21,
            nu[0] + nu[1] - rho * sigma[0] * sigma[1],
            -gamma_12,
        ],
        [
            0.0,
            -2.0 * gamma_21,
            2.0 * nu[1] - sigma[1] ** 2,
        ],
    ])

    # Second-moment stability condition
    if not _is_nonsingular_m_matrix(K2):
        raise ValueError(
            "Second-moment operator K2 is not a "
            "nonsingular M-matrix."
        )

    # Right-hand side of the second-moment system
    rhs = np.array([
        2.0 * v_bar[0] * mean[0],
        v_bar[0] * mean[1] + v_bar[1] * mean[0],
        2.0 * v_bar[1] * mean[1],
    ])

    # Solve for Q11, Q12, Q22
    q_values = np.linalg.solve(K2, rhs)

    Q = np.array([
        [q_values[0], q_values[1]],
        [q_values[1], q_values[2]],
    ])

    # Stationary covariance
    covariance = Q - np.outer(mean, mean)
    covariance = 0.5 * (covariance + covariance.T)

    covariance_eigenvalues = np.linalg.eigvalsh(covariance)

    covariance_scale = max(
        1.0,
        np.max(np.abs(covariance))
    )

    if covariance_eigenvalues.min() < -1e-9 * covariance_scale:
        raise ValueError(
            "Computed stationary covariance is not positive semidefinite."
        )

    # Lagged raw and centered moments
    lagged_covariance = {}
    lagged_raw = {}

    for lag in range(1, max_lag + 1):
        tau = lag * delta

        transition = expm(-A * tau)

        C_lag = transition @ covariance
        P_lag = C_lag + np.outer(mean, mean)

        lagged_covariance[lag] = C_lag
        lagged_raw[lag] = P_lag

    # Construct moment vector
    components = [
        mean,
        np.array([
            Q[0, 0],
            Q[1, 0],
            Q[1, 1],
        ]),
    ]

    for lag in sorted(lagged_raw):
        components.append(
            lagged_raw[lag].reshape(4, order="F")
        )

    moment_vector = np.concatenate(components)

    return {
        "parameters": theta,
        "A": A,
        "mean": mean,
        "K2": K2,
        "second_moment_rhs": rhs,
        "raw_second": Q,
        "covariance": covariance,
        "lagged_covariance": lagged_covariance,
        "lagged_raw": lagged_raw,
        "moment_vector": moment_vector,
        "max_lag": max_lag,
        "delta": delta,
        "covariance_eigenvalues": covariance_eigenvalues,
    }
