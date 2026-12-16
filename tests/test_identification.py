
import numpy as np
import pytest

from lob_dynamics.estimation.identification import (
    theoretical_moment_vector,
    compute_numerical_jacobian,
    standardize_jacobian,
    analyze_local_identification,
    identification_step_sensitivity,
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


def test_theoretical_moment_vector_shape(valid_theta):
    moments = theoretical_moment_vector(valid_theta)

    assert moments.shape == (9,)
    assert np.isfinite(moments).all()


def test_numerical_jacobian_shape(valid_theta):
    jacobian = compute_numerical_jacobian(valid_theta)

    assert jacobian.shape == (9, 7)
    assert np.isfinite(jacobian).all()


def test_numerical_jacobian_step_stability(valid_theta):
    jacobians = [
        compute_numerical_jacobian(
            valid_theta,
            relative_step=step,
        )
        for step in [1e-4, 1e-5, 1e-6]
    ]

    assert np.allclose(
        jacobians[0],
        jacobians[1],
        rtol=1e-5,
        atol=1e-7,
    )

    assert np.allclose(
        jacobians[1],
        jacobians[2],
        rtol=1e-5,
        atol=1e-7,
    )


def test_standardize_jacobian(valid_theta, valid_omega):
    jacobian = compute_numerical_jacobian(valid_theta)

    standardized = standardize_jacobian(
        jacobian,
        valid_theta,
        np.sqrt(np.diag(valid_omega)),
    )

    assert standardized.shape == (9, 7)
    assert np.isfinite(standardized).all()


def test_standardize_jacobian_rejects_invalid_scales(valid_theta):
    jacobian = compute_numerical_jacobian(valid_theta)

    with pytest.raises(ValueError):
        standardize_jacobian(
            jacobian,
            valid_theta,
            np.zeros(9),
        )


def test_local_identification_full_column_rank(
    valid_theta,
    valid_omega,
):
    result = analyze_local_identification(
        valid_theta,
        valid_omega,
    )

    assert result["jacobian"].shape == (9, 7)
    assert result["rank"] == 7
    assert result["n_parameters"] == 7
    assert result["n_moments"] == 9
    assert result["full_column_rank"] is True
    assert np.isfinite(result["condition_number"])


def test_local_identification_rejects_wrong_omega_shape(valid_theta):
    with pytest.raises(ValueError):
        analyze_local_identification(
            valid_theta,
            np.eye(7),
        )


def test_local_identification_rejects_nonsymmetric_omega(valid_theta):
    omega = np.eye(9)
    omega[0, 1] = 0.5

    with pytest.raises(ValueError):
        analyze_local_identification(valid_theta, omega)


def test_step_sensitivity_returns_all_requested_steps(
    valid_theta,
    valid_omega,
):
    steps = [1e-4, 1e-5, 1e-6]

    results = identification_step_sensitivity(
        valid_theta,
        valid_omega,
        step_sizes=steps,
    )

    assert len(results) == len(steps)
    assert [item["step_size"] for item in results] == steps
    assert all(item["rank"] == 7 for item in results)
