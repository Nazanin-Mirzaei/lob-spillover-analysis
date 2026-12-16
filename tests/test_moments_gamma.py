
import numpy as np
import pytest
from scipy.linalg import expm

from lob_dynamics.estimation.moments_gamma import (
    compute_gamma_theoretical_moments,
)
from lob_dynamics.estimation.moments import (
    compute_mr_theoretical_moments,
)


THETA_MR = np.array([
    929.215484,
    544.582735,
    0.0843265644,
    0.0356968343,
    0.229961548,
    0.166963491,
    0.567665434,
])

THETA_GAMMA = np.concatenate([THETA_MR, [0.010, 0.005]])


def test_gamma_zero_matches_mr():
    theta_gamma = np.concatenate([THETA_MR, [0.0, 0.0]])

    mr = compute_mr_theoretical_moments(
        v_bar=THETA_MR[:2],
        nu=THETA_MR[2:4],
        sigma=THETA_MR[4:6],
        rho=THETA_MR[6],
        delta=1.0,
        max_lag=1,
    )

    gamma = compute_gamma_theoretical_moments(
        theta=theta_gamma,
        delta=1.0,
        max_lag=1,
    )

    np.testing.assert_allclose(
        gamma["moment_vector"],
        mr["moment_vector"],
        rtol=1e-10,
        atol=1e-8,
    )


def test_first_moment_equation():
    result = compute_gamma_theoretical_moments(
        THETA_GAMMA,
        delta=1.0,
        max_lag=1,
    )

    v_bar = THETA_GAMMA[:2]

    np.testing.assert_allclose(
        result["A"] @ result["mean"],
        v_bar,
        rtol=1e-10,
        atol=1e-8,
    )


def test_second_moment_equation():
    result = compute_gamma_theoretical_moments(
        THETA_GAMMA,
        delta=1.0,
        max_lag=1,
    )

    Q = result["raw_second"]

    q = np.array([
        Q[0, 0],
        Q[0, 1],
        Q[1, 1],
    ])

    np.testing.assert_allclose(
        result["K2"] @ q,
        result["second_moment_rhs"],
        rtol=1e-10,
        atol=1e-6,
    )


def test_stationary_covariance_is_positive_semidefinite():
    result = compute_gamma_theoretical_moments(
        THETA_GAMMA,
        delta=1.0,
        max_lag=1,
    )

    eigenvalues = np.linalg.eigvalsh(result["covariance"])

    assert eigenvalues.min() >= -1e-7


def test_lagged_covariance_equation():
    result = compute_gamma_theoretical_moments(
        THETA_GAMMA,
        delta=1.0,
        max_lag=2,
    )

    for lag in [1, 2]:
        expected = (
            expm(-result["A"] * lag)
            @ result["covariance"]
        )

        np.testing.assert_allclose(
            result["lagged_covariance"][lag],
            expected,
            rtol=1e-10,
            atol=1e-7,
        )


def test_moment_vector_dimension_and_finiteness():
    result = compute_gamma_theoretical_moments(
        THETA_GAMMA,
        delta=1.0,
        max_lag=2,
    )

    assert result["moment_vector"].shape == (13,)
    assert np.all(np.isfinite(result["moment_vector"]))


def test_unstable_drift_matrix_is_rejected():
    theta = THETA_GAMMA.copy()
    theta[7] = 0.10
    theta[8] = 0.10

    with pytest.raises(ValueError):
        compute_gamma_theoretical_moments(theta)


def test_invalid_second_moment_stability_is_rejected():
    theta = THETA_GAMMA.copy()
    theta[4] = 1.0

    with pytest.raises(ValueError):
        compute_gamma_theoretical_moments(theta)


def test_invalid_correlation_is_rejected():
    theta = THETA_GAMMA.copy()
    theta[6] = 1.0

    with pytest.raises(ValueError):
        compute_gamma_theoretical_moments(theta)
