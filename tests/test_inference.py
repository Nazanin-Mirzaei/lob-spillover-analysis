
import numpy as np
import pytest

from lob_dynamics.estimation.inference import (
    build_gmm_weight_matrix,
    compute_sandwich_covariance,
)


@pytest.fixture
def valid_theta():
    return np.array([
        929.215484,
        544.582735,
        0.0843265644,
        0.0356968343,
        0.229961548,
        0.166963491,
        0.567665434,
    ])


@pytest.fixture
def valid_omega():
    return np.diag(np.arange(1.0, 10.0))


@pytest.fixture
def valid_correlation():
    return np.eye(9)


def test_diagonal_weight_matrix(valid_omega):
    weight = build_gmm_weight_matrix(
        valid_omega,
        weight_type="diagonal",
    )

    expected = np.diag(1.0 / np.diag(valid_omega))

    assert np.allclose(weight, expected)


def test_regularized_full_weight_matrix(
    valid_omega,
    valid_correlation,
):
    weight = build_gmm_weight_matrix(
        valid_omega,
        weight_type="regularized_full",
        regularized_correlation=valid_correlation,
    )

    scales = np.sqrt(np.diag(valid_omega))
    expected = np.diag(1.0 / scales**2)

    assert np.allclose(weight, expected)


def test_invalid_weight_type(valid_omega):
    with pytest.raises(ValueError):
        build_gmm_weight_matrix(
            valid_omega,
            weight_type="unknown",
        )


def test_regularized_weight_requires_correlation(valid_omega):
    with pytest.raises(ValueError):
        build_gmm_weight_matrix(
            valid_omega,
            weight_type="regularized_full",
        )


def test_sandwich_covariance_shape_and_finiteness(
    valid_theta,
    valid_omega,
):
    result = compute_sandwich_covariance(
        theta=valid_theta,
        omega=valid_omega,
        n_obs=1000,
        weight_type="diagonal",
    )

    assert result["covariance"].shape == (7, 7)
    assert result["standard_errors"].shape == (7,)
    assert np.isfinite(result["covariance"]).all()
    assert np.isfinite(result["standard_errors"]).all()


def test_sandwich_covariance_is_symmetric(
    valid_theta,
    valid_omega,
):
    result = compute_sandwich_covariance(
        theta=valid_theta,
        omega=valid_omega,
        n_obs=1000,
    )

    assert np.allclose(
        result["covariance"],
        result["covariance"].T,
        atol=1e-12,
    )


def test_sandwich_covariance_is_positive_semidefinite(
    valid_theta,
    valid_omega,
):
    result = compute_sandwich_covariance(
        theta=valid_theta,
        omega=valid_omega,
        n_obs=1000,
    )

    eigenvalues = np.linalg.eigvalsh(result["covariance"])

    assert eigenvalues.min() >= -1e-12


def test_regularized_full_sandwich(
    valid_theta,
    valid_omega,
    valid_correlation,
):
    result = compute_sandwich_covariance(
        theta=valid_theta,
        omega=valid_omega,
        n_obs=1000,
        weight_type="regularized_full",
        regularized_correlation=valid_correlation,
    )

    assert result["covariance"].shape == (7, 7)
    assert np.isfinite(result["standard_errors"]).all()


def test_reject_invalid_sample_size(valid_theta, valid_omega):
    with pytest.raises(ValueError):
        compute_sandwich_covariance(
            theta=valid_theta,
            omega=valid_omega,
            n_obs=0,
        )


def test_reject_invalid_omega_shape(valid_theta):
    with pytest.raises(ValueError):
        compute_sandwich_covariance(
            theta=valid_theta,
            omega=np.eye(8),
            n_obs=1000,
        )
