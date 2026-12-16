
import numpy as np
import pytest

from lob_dynamics.estimation.theoretical_moments import (
    compute_theoretical_moments,
)


THETA = np.array([
    1000.0,  # v_bar_1
    1200.0,  # v_bar_2
    0.5,     # nu_1
    0.4,     # nu_2
    0.3,     # sigma_1
    0.25,    # sigma_2
    0.4,     # rho
])


def test_moment_vector_has_nine_elements():
    result = compute_theoretical_moments(THETA)

    assert result["moment_vector"].shape == (9,)


def test_mean_formula():
    result = compute_theoretical_moments(THETA)

    expected = np.array([
        1000.0 / 0.5,
        1200.0 / 0.4
    ])

    np.testing.assert_allclose(result["mean"], expected)


def test_raw_second_moment_is_symmetric():
    result = compute_theoretical_moments(THETA)

    np.testing.assert_allclose(
        result["raw_second"],
        result["raw_second"].T
    )


def test_lag_zero_raw_moment_equals_Q():
    result = compute_theoretical_moments(THETA, lag=0)

    np.testing.assert_allclose(
        result["lagged_raw"],
        result["raw_second"]
    )


def test_lagged_covariance_formula():
    result = compute_theoretical_moments(THETA, lag=2)

    nu = np.array([0.5, 0.4])
    transition = np.diag(np.exp(-nu * 2))

    expected = transition @ result["covariance"]

    np.testing.assert_allclose(
        result["lagged_covariance"],
        expected
    )


def test_moment_vector_order():
    result = compute_theoretical_moments(THETA)

    expected = np.concatenate([
        result["mean"],
        np.array([
            result["raw_second"][0, 0],
            result["raw_second"][1, 0],
            result["raw_second"][1, 1]
        ]),
        result["lagged_raw"].flatten(order="F")
    ])

    np.testing.assert_allclose(
        result["moment_vector"],
        expected
    )


def test_invalid_rho_is_rejected():
    invalid_theta = THETA.copy()
    invalid_theta[6] = 1.5

    with pytest.raises(ValueError):
        compute_theoretical_moments(invalid_theta)
