
import numpy as np
import pytest

from lob_dynamics.estimation.moments import (
    compute_sample_moments,
    compute_mr_theoretical_moments,
)


def test_sample_moments_basic():
    data = np.array([
        [2.0, 3.0],
        [4.0, 5.0],
        [6.0, 7.0],
    ])

    result = compute_sample_moments(data, max_lag=1)

    np.testing.assert_allclose(
        result["mean"],
        [4.0, 5.0],
    )

    np.testing.assert_allclose(
        result["raw_second"],
        [[56.0 / 3.0, 68.0 / 3.0],
         [68.0 / 3.0, 83.0 / 3.0]],
    )

    assert result["moment_vector"].shape == (9,)


def test_sample_lagged_raw_moment():
    data = np.array([
        [2.0, 3.0],
        [4.0, 5.0],
        [6.0, 7.0],
    ])

    result = compute_sample_moments(data, max_lag=1)

    expected = (
        data[1:].T @ data[:-1] / 2
    )

    np.testing.assert_allclose(
        result["lagged_raw"][1],
        expected,
    )


def test_theoretical_moment_vector_dimension():
    result = compute_mr_theoretical_moments(
        v_bar=[100.0, 200.0],
        nu=[1.0, 1.5],
        sigma=[0.5, 0.7],
        rho=0.3,
        delta=1.0,
        max_lag=1,
    )

    assert result["moment_vector"].shape == (9,)


def test_theoretical_mean():
    result = compute_mr_theoretical_moments(
        v_bar=[100.0, 200.0],
        nu=[1.0, 2.0],
        sigma=[0.5, 0.6],
        rho=0.2,
    )

    np.testing.assert_allclose(
        result["mean"],
        [100.0, 100.0],
    )


def test_theoretical_lagged_covariance():
    nu = np.array([1.0, 1.5])

    result = compute_mr_theoretical_moments(
        v_bar=[100.0, 200.0],
        nu=nu,
        sigma=[0.5, 0.7],
        rho=0.3,
        delta=1.0,
        max_lag=2,
    )

    expected = (
        np.diag(np.exp(-nu))
        @ result["covariance"]
    )

    np.testing.assert_allclose(
        result["lagged_covariance"][1],
        expected,
    )

    assert result["moment_vector"].shape == (13,)


def test_invalid_second_moment_condition():
    with pytest.raises(ValueError):
        compute_mr_theoretical_moments(
            v_bar=[100.0, 200.0],
            nu=[0.1, 1.5],
            sigma=[1.0, 0.7],
            rho=0.3,
        )


def test_invalid_correlation():
    with pytest.raises(ValueError):
        compute_mr_theoretical_moments(
            v_bar=[100.0, 200.0],
            nu=[1.0, 1.5],
            sigma=[0.5, 0.7],
            rho=1.0,
        )
