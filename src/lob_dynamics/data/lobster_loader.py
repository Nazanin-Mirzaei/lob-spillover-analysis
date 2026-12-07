
from pathlib import Path

import pandas as pd


MESSAGE_COLUMNS = [
    "time",
    "event_type",
    "order_id",
    "size",
    "price",
    "direction",
]


def _get_orderbook_columns(levels: int) -> list[str]:
    """Generate LOBSTER order book column names."""
    columns = []

    for level in range(1, levels + 1):
        columns.extend(
            [
                f"ask_price_{level}",
                f"ask_size_{level}",
                f"bid_price_{level}",
                f"bid_size_{level}",
            ]
        )

    return columns


def load_lobster_data(
    data_root: str | Path,
    ticker: str,
    date: str,
    start_time: int,
    end_time: int,
    levels: tuple[int, ...] = (1, 5, 10),
) -> dict[int, dict[str, pd.DataFrame]]:
    """
    Load LOBSTER message and order book files.

    Parameters
    ----------
    data_root : str or Path
        Root directory containing ticker folders.
        Example: /content/drive/MyDrive/lobster

    ticker : str
        Stock ticker, e.g. MSFT or INTC.

    date : str
        Trading date in YYYY-MM-DD format.

    start_time : int
        Start time in milliseconds after midnight.

    end_time : int
        End time in milliseconds after midnight.

    levels : tuple[int, ...]
        Order book levels to load.

    Returns
    -------
    dict
        Dictionary indexed by order book level.
        Each level contains:
        - "message": message DataFrame
        - "orderbook": order book DataFrame with time column

    Notes
    -----
    Prices remain in their original LOBSTER integer units.
    Price conversion and feature construction are handled
    in subsequent preprocessing modules.
    """

    ticker = ticker.upper()
    ticker_dir = Path(data_root) / ticker

    if not ticker_dir.is_dir():
        raise FileNotFoundError(
            f"Ticker directory not found: {ticker_dir}"
        )

    if not levels or any(level <= 0 for level in levels):
        raise ValueError("Levels must contain positive integers.")

    data = {}

    for level in levels:
        message_file = (
            ticker_dir
            / f"{ticker}_{date}_{start_time}_{end_time}_message_{level}.csv"
        )

        orderbook_file = (
            ticker_dir
            / f"{ticker}_{date}_{start_time}_{end_time}_orderbook_{level}.csv"
        )

        if not message_file.is_file():
            raise FileNotFoundError(
                f"Message file not found: {message_file}"
            )

        if not orderbook_file.is_file():
            raise FileNotFoundError(
                f"Order book file not found: {orderbook_file}"
            )

        message = pd.read_csv(
            message_file,
            header=None,
            names=MESSAGE_COLUMNS,
        )

        orderbook_columns = _get_orderbook_columns(level)

        orderbook = pd.read_csv(
            orderbook_file,
            header=None,
            names=orderbook_columns,
        )

        if len(message) != len(orderbook):
            raise ValueError(
                f"Row count mismatch for {ticker}, level {level}: "
                f"message={len(message)}, "
                f"orderbook={len(orderbook)}"
            )

        orderbook.insert(
            0,
            "time",
            message["time"].to_numpy(),
        )

        data[level] = {
            "message": message,
            "orderbook": orderbook,
        }

    return data
