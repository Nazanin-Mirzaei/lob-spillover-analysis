import numpy as np
import pytest

from lob_dynamics.estimation.hac import (
    compute_newey_west_hac,
    newey_west_bandwidth,
)


def test_hac_bandwidth_zero_equals_sample_covariance():
    Z = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 4.0],
        [4.0, 3.0],
    ])

    centered = Z - Z.mean(axis=0)
    expected = centered.T @ centered / len(Z)

    actual = compute_newey_west_hac(Z, bandwidth=0)

    np.testing.assert_allclose(actual, expected)


def test_hac_matches_manual_bartlett_calculation():
    Z = np.array([
        [1.0, 2.0],
        [2.0, 1.0],
        [3.0, 4.0],
        [4.0, 3.0],
        [5.0, 2.0],
    ])

    n_obs = len(Z)
    bandwidth = 2
    centered = Z - Z.mean(axis=0)

    expected = centered.T @ centered / n_obs

    for lag in range(1, bandwidth + 1):
        gamma = centered[lag:].T @ centered[:-lag] / n_obs
        weight = 1.0 - lag / (bandwidth + 1)
        expected += weight * (gamma + gamma.T)

    expected = (expected + expected.T) / 2.0

    actual = compute_newey_west_hac(Z, bandwidth)

    np.testing.assert_allclose(actual, expected)


def test_hac_output_is_symmetric():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(100, 4))

    omega = compute_newey_west_hac(Z, bandwidth=5)

    np.testing.assert_allclose(omega, omega.T, atol=1e-12)


def test_hac_output_has_correct_shape():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(100, 9))

    omega = compute_newey_west_hac(Z, bandwidth=5)

    assert omega.shape == (9, 9)


def test_hac_rejects_non_2d_input():
    with pytest.raises(ValueError):
        compute_newey_west_hac(np.array([1.0, 2.0, 3.0]), 1)


def test_hac_rejects_non_finite_values():
    Z = np.array([[1.0, 2.0], [np.nan, 3.0], [4.0, 5.0]])

    with pytest.raises(ValueError):
        compute_newey_west_hac(Z, 1)


def test_hac_rejects_invalid_bandwidth_type():
    Z = np.ones((10, 2))

    with pytest.raises(TypeError):
        compute_newey_west_hac(Z, 1.5)


def test_hac_rejects_out_of_range_bandwidth():
    Z = np.ones((10, 2))

    with pytest.raises(ValueError):
        compute_newey_west_hac(Z, 10)


def test_bandwidth_rule_of_thumb():
    assert newey_west_bandwidth(23398) == int(
        np.floor(4 * (23398 / 100) ** (2 / 9))
    )


def test_bandwidth_rejects_invalid_sample_size():
    with pytest.raises(ValueError):
        newey_west_bandwidth(1)

    with pytest.raises(TypeError):
        newey_west_bandwidth(100.5)
