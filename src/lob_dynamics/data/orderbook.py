
import pandas as pd


def prepare_orderbook(
    orderbook: pd.DataFrame,
    levels: int,
    price_scale: int = 10_000,
) -> pd.DataFrame:
    """
    Prepare a LOBSTER order book DataFrame.

    Converts price columns from LOBSTER integer units
    to actual prices while preserving time and size columns.

    Parameters
    ----------
    orderbook : pd.DataFrame
        Order book DataFrame returned by load_lobster_data.
    levels : int
        Number of order book levels (1, 5, or 10).
    price_scale : int
        Price conversion factor. LOBSTER prices are divided
        by 10,000 to obtain actual prices.

    Returns
    -------
    pd.DataFrame
        A copy of the order book with converted prices.
    """

    if levels <= 0:
        raise ValueError("levels must be a positive integer.")

    if price_scale <= 0:
        raise ValueError("price_scale must be positive.")

    expected_columns = ["time"]

    for level in range(1, levels + 1):
        expected_columns.extend(
            [
                f"ask_price_{level}",
                f"ask_size_{level}",
                f"bid_price_{level}",
                f"bid_size_{level}",
            ]
        )

    missing_columns = [
        col for col in expected_columns
        if col not in orderbook.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing order book columns: {missing_columns}"
        )

    prepared = orderbook.copy()

    price_columns = [
        col for col in expected_columns
        if "price" in col
    ]

    prepared[price_columns] = (
        prepared[price_columns] / price_scale
    )

    return prepared
