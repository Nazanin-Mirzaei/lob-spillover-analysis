from lob_dynamics.data.validation import validate_model_inputs

import pandas as pd


def test_valid_model_inputs():
    index = pd.date_range("2026-01-01", periods=3, freq="1s")

    model_inputs = {
        "Bid": {
            1: pd.DataFrame(
                {"V_1": [10, 11, 12], "V_2": [20, 21, 22]},
                index=index,
            )
        }
    }

    result = validate_model_inputs(
        model_inputs,
        reference_index=index,
    )

    assert result.loc[0, "missing_values"] == 0
    assert result.loc[0, "duplicate_timestamps"] == 0
    assert result.loc[0, "all_finite"]
    assert result.loc[0, "all_positive"]
    assert result.loc[0, "same_index_as_reference"]


def test_missing_values_are_detected():
    index = pd.date_range("2026-01-01", periods=3, freq="1s")

    model_inputs = {
        "Bid": {
            1: pd.DataFrame(
                {"V_1": [10, None, 12], "V_2": [20, 21, 22]},
                index=index,
            )
        }
    }

    result = validate_model_inputs(model_inputs)

    assert result.loc[0, "missing_values"] == 1
    assert not result.loc[0, "all_finite"]


def test_non_positive_values_are_detected():
    index = pd.date_range("2026-01-01", periods=3, freq="1s")

    model_inputs = {
        "Ask": {
            1: pd.DataFrame(
                {"V_1": [10, 0, 12], "V_2": [20, 21, 22]},
                index=index,
            )
        }
    }

    result = validate_model_inputs(model_inputs)

    assert not result.loc[0, "all_positive"]


def test_empty_dataframe_fails_finite_and_positive_checks():
    model_inputs = {
        "Bid": {
            1: pd.DataFrame(columns=["V_1", "V_2"])
        }
    }

    result = validate_model_inputs(model_inputs)

    assert not result.loc[0, "all_finite"]
    assert not result.loc[0, "all_positive"]


def test_non_numeric_values_are_detected():
    index = pd.date_range("2026-01-01", periods=2, freq="1s")

    model_inputs = {
        "Ask": {
            1: pd.DataFrame(
                {"V_1": [10, "invalid"], "V_2": [20, 21]},
                index=index,
            )
        }
    }

    result = validate_model_inputs(model_inputs)

    assert not result.loc[0, "all_finite"]
    assert not result.loc[0, "all_positive"]
