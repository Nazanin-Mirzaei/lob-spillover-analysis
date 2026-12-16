import numpy as np
import pytest

from lob_dynamics.estimation.gmm import (
    regularize_hac_correlation,
    run_diagonal_gmm,
    run_regularized_full_hac_gmm,
)


def make_test_data(n_obs=300):
    rng = np.random.default_rng(123)

    innovations = rng.normal(size=(n_obs, 2))
    values = np.empty((n_obs, 2))

    values[0] = [11000.0, 15000.0]

    for t in range(1, n_obs):
        values[t] = (
            np.array([11000.0, 15000.0])
            + 0.8 * (values[t - 1] - np.array([11000.0, 15000.0]))
            + innovations[t] * np.array([500.0, 700.0])
        )

    return np.maximum(values, 100.0)


def make_initial_theta():
    return np.array([
        1173.20165224,
        538.96567071,
        0.106458,
        0.03532931,
        0.2593454,
        0.16610299,
        0.5824599523577827,
    ])


def make_hac():
    return np.diag(np.linspace(1.0, 9.0, 9))


def test_regularize_hac_returns_symmetric_unit_diagonal_matrix():
    rng = np.random.default_rng(42)
    A = rng.normal(size=(9, 9))
    omega = A @ A.T + np.eye(9)

    regularized, condition = regularize_hac_correlation(
        omega, target_condition_number=100
    )

    np.testing.assert_allclose(regularized, regularized.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(regularized), 1.0, atol=1e-12)

    assert np.linalg.eigvalsh(regularized).min() > 0
    assert np.isfinite(condition)
    assert condition > 1


def test_regularize_hac_rejects_non_square_matrix():
    with pytest.raises(ValueError):
        regularize_hac_correlation(np.ones((3, 2)), 100)


def test_regularize_hac_rejects_non_symmetric_matrix():
    omega = np.eye(3)
    omega[0, 1] = 0.5

    with pytest.raises(ValueError):
        regularize_hac_correlation(omega, 100)


def test_regularize_hac_rejects_invalid_target_condition_number():
    with pytest.raises(ValueError):
        regularize_hac_correlation(np.eye(3), 1)


def test_diagonal_gmm_returns_expected_result_structure():
    result = run_diagonal_gmm(
        data=make_test_data(),
        initial_theta=make_initial_theta(),
        omega=make_hac(),
    )

    expected_keys = {
        "optimizer_result",
        "parameters",
        "sample_moments",
        "fitted_moments",
        "residuals",
        "objective",
    }

    assert set(result) == expected_keys
    assert result["parameters"].shape == (7,)
    assert result["sample_moments"].shape == (9,)
    assert result["fitted_moments"].shape == (9,)
    assert result["residuals"].shape == (9,)
    assert np.isfinite(result["parameters"]).all()
    assert np.isfinite(result["objective"])


def test_regularized_gmm_returns_expected_result_structure():
    result = run_regularized_full_hac_gmm(
        data=make_test_data(),
        initial_theta=make_initial_theta(),
        omega=make_hac(),
        target_condition_number=100,
    )

    expected_keys = {
        "optimizer_result",
        "parameters",
        "sample_moments",
        "fitted_moments",
        "residuals",
        "relative_errors",
        "objective",
        "target_condition_number",
        "actual_condition_number",
        "regularized_matrix",
    }

    assert set(result) == expected_keys
    assert result["parameters"].shape == (7,)
    assert result["sample_moments"].shape == (9,)
    assert result["fitted_moments"].shape == (9,)
    assert result["regularized_matrix"].shape == (9, 9)
    assert np.isfinite(result["parameters"]).all()
    assert np.isfinite(result["objective"])
    assert np.linalg.eigvalsh(result["regularized_matrix"]).min() > 0


def test_gmm_rejects_invalid_parameter_vector():
    theta = make_initial_theta()
    theta[0] = -1.0

    with pytest.raises(ValueError):
        run_diagonal_gmm(
            data=make_test_data(),
            initial_theta=theta,
            omega=make_hac(),
        )


def test_gmm_rejects_invalid_hac_shape():
    with pytest.raises(ValueError):
        run_diagonal_gmm(
            data=make_test_data(),
            initial_theta=make_initial_theta(),
            omega=np.eye(8),
        )
