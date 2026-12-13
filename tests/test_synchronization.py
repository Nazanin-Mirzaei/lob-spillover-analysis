
import pandas as pd

from lob_dynamics.data.synchronization import synchronize_series


def test_synchronization_uses_last_available_observation():
    data = {
        "TEST": pd.DataFrame({
            "time": [34200.5, 34201.5, 34201.5, 34202.5],
            "bid_depth_1": [10, 20, 25, 30],
        })
    }

    result = synchronize_series(
        dataframes=data,
        start="1970-01-01 09:30:01",
        end="1970-01-01 09:30:03",
        frequency="1s",
    )

    assert result.shape == (3, 1)
    assert result.iloc[0, 0] == 10
    assert result.iloc[1, 0] == 25
    assert result.iloc[2, 0] == 30


def test_synchronization_does_not_use_future_observations():
    data = {
        "TEST": pd.DataFrame({
            "time": [34201.5, 34202.5],
            "bid_depth_1": [20, 30],
        })
    }

    result = synchronize_series(
        dataframes=data,
        start="1970-01-01 09:30:01",
        end="1970-01-01 09:30:02",
        frequency="1s",
    )

    assert pd.isna(result.iloc[0, 0])
    assert result.iloc[1, 0] == 20
