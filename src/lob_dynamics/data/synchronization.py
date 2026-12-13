from collections.abc import Mapping

import pandas as pd


def synchronize_series(
    dataframes: Mapping[str, pd.DataFrame],
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    frequency: str = "1s",
    time_col: str = "time",
    session_date: str = "1970-01-01",
) -> pd.DataFrame:
    """
    Synchronize multiple asset time series on a common time grid.

    For repeated timestamps, the last recorded order book state
    is retained before backward as-of matching.
    """

    if not dataframes:
        raise ValueError("dataframes cannot be empty.")

    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    session_date = pd.Timestamp(session_date).normalize()

    if start > end:
        raise ValueError("start must not be later than end.")

    common_grid = pd.DataFrame({
        "datetime": pd.date_range(
            start=start,
            end=end,
            freq=frequency,
        )
    })

    result = common_grid

    for ticker, dataframe in dataframes.items():

        if dataframe.empty:
            raise ValueError(f"{ticker} contains no observations.")

        if time_col not in dataframe.columns:
            raise ValueError(
                f"{time_col!r} is missing from {ticker}."
            )

        value_columns = [
            column for column in dataframe.columns
            if column != time_col
        ]

        if not value_columns:
            raise ValueError(
                f"{ticker} has no data columns."
            )

        source = dataframe[[time_col] + value_columns].copy()

        if source[time_col].isna().any():
            raise ValueError(
                f"{ticker} contains missing timestamps."
            )

        source["_original_order"] = range(len(source))

        source["datetime"] = (
            session_date
            + pd.to_timedelta(source[time_col], unit="s")
        )

        source = source.sort_values(
            ["datetime", "_original_order"],
            kind="mergesort",
        )

        source = source.drop_duplicates(
            subset="datetime",
            keep="last",
        )

        source = source.drop(
            columns=[time_col, "_original_order"]
        )

        source = source.rename(
            columns={
                column: f"{ticker}_{column}"
                for column in value_columns
            }
        )

        result = pd.merge_asof(
            result.sort_values("datetime"),
            source,
            on="datetime",
            direction="backward",
        )

    return result.set_index("datetime")
