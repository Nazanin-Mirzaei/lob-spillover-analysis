import numpy as np


def newey_west_bandwidth(n_obs):
    """
    Compute the project's Newey-West bandwidth rule of thumb.

    L = floor(4 * (n_obs / 100) ** (2 / 9))
    """
    if not isinstance(n_obs, (int, np.integer)) or isinstance(n_obs, bool):
        raise TypeError("n_obs must be an integer.")

    if n_obs <= 1:
        raise ValueError("n_obs must be greater than 1.")

    return int(np.floor(4 * (n_obs / 100.0) ** (2.0 / 9.0)))


def compute_newey_west_hac(contributions, bandwidth):
    """
    Compute the Newey-West HAC covariance matrix using the Bartlett kernel.

    Contributions are centered by their sample means. All autocovariance
    terms use n_obs as the denominator, matching the project's original
    notebook implementation.

    Parameters
    ----------
    contributions : array-like, shape (n_obs, n_moments)
        Observation-level moment contributions.
    bandwidth : int
        Maximum lag included in the HAC estimator.

    Returns
    -------
    numpy.ndarray
        Symmetric HAC covariance matrix of shape (n_moments, n_moments).
    """
    Z = np.asarray(contributions, dtype=float)

    if Z.ndim != 2:
        raise ValueError("Contributions must be a 2D array.")

    n_obs, n_moments = Z.shape

    if n_moments < 1:
        raise ValueError("Contributions must contain at least one moment.")

    if n_obs <= 1 or not np.isfinite(Z).all():
        raise ValueError(
            "Contributions must be finite and contain multiple rows."
        )

    if not isinstance(bandwidth, (int, np.integer)) or isinstance(
        bandwidth, bool
    ):
        raise TypeError("Bandwidth must be an integer.")

    if bandwidth < 0 or bandwidth >= n_obs:
        raise ValueError("Bandwidth must be between 0 and n_obs - 1.")

    centered = Z - Z.mean(axis=0)

    # Contemporaneous covariance
    omega = centered.T @ centered / n_obs

    # Add Bartlett-weighted autocovariances
    for lag in range(1, bandwidth + 1):
        gamma_lag = (
            centered[lag:].T @ centered[:-lag]
        ) / n_obs

        weight = 1.0 - lag / (bandwidth + 1)

        omega += weight * (gamma_lag + gamma_lag.T)

    # Remove negligible numerical asymmetry
    omega = (omega + omega.T) / 2.0

    return omega
