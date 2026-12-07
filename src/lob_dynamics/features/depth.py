
import pandas as pd


def calculate_depth(
    orderbook: pd.DataFrame,
    depth_levels: tuple[int, ...] = (1, 5, 10),
) -> pd.DataFrame:
    """
    Calculate cumulative bid and ask depth.

    Parameters
    ----------
    orderbook : pd.DataFrame
        Prepared LOBSTER order book containing size columns.
    depth_levels : tuple[int, ...]
        Cumulative depth levels to calculate.

    Returns
    -------
    pd.DataFrame
        DataFrame containing time and cumulative bid/ask depth.
    """

    if not depth_levels:
        raise ValueError("depth_levels cannot be empty.")

    if any(not isinstance(level, int) or level <= 0
           for level in depth_levels):
        raise ValueError("All depth levels must be positive integers.")

    if len(set(depth_levels)) != len(depth_levels):
        raise ValueError("depth_levels cannot contain duplicates.")

    max_level = max(depth_levels)

    bid_columns = [
        f"bid_size_{level}"
        for level in range(1, max_level + 1)
    ]

    ask_columns = [
        f"ask_size_{level}"
        for level in range(1, max_level + 1)
    ]

    required_columns = bid_columns + ask_columns

    missing_columns = [
        column for column in required_columns
        if column not in orderbook.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing order book columns: {missing_columns}"
        )

    result = pd.DataFrame(index=orderbook.index)

    if "time" in orderbook.columns:
        result["time"] = orderbook["time"]

    for level in depth_levels:
        result[f"bid_depth_{level}"] = (
            orderbook[bid_columns[:level]].sum(axis=1)
        )

        result[f"ask_depth_{level}"] = (
            orderbook[ask_columns[:level]].sum(axis=1)
        )

    return result.reset_index(drop=True)
