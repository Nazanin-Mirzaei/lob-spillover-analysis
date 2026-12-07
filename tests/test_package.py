
import pandas as pd
import pytest

from lob_dynamics.data.lobster_loader import load_lobster_data
from lob_dynamics.data.orderbook import prepare_orderbook
from lob_dynamics.features.depth import calculate_depth
from lob_dynamics.features.imbalance import calculate_imbalance


def test_package_imports():
    import lob_dynamics

    assert lob_dynamics is not None


def test_prepare_orderbook_converts_prices():
    orderbook = pd.DataFrame({
        "time": [34200.0],
        "ask_price_1": [305000],
        "ask_size_1": [100],
        "bid_price_1": [304900],
        "bid_size_1": [200],
    })

    result = prepare_orderbook(orderbook, levels=1)

    assert result.loc[0, "ask_price_1"] == 30.5
    assert result.loc[0, "bid_price_1"] == 30.49
    assert result.loc[0, "ask_size_1"] == 100
    assert result.loc[0, "time"] == 34200.0


def test_calculate_depth():
    orderbook = pd.DataFrame({
        "time": [34200.0],
        "bid_size_1": [100],
        "bid_size_2": [200],
        "ask_size_1": [150],
        "ask_size_2": [250],
    })

    result = calculate_depth(
        orderbook,
        depth_levels=(1, 2),
    )

    assert result.loc[0, "bid_depth_1"] == 100
    assert result.loc[0, "ask_depth_1"] == 150
    assert result.loc[0, "bid_depth_2"] == 300
    assert result.loc[0, "ask_depth_2"] == 400


def test_calculate_imbalance():
    depth = pd.DataFrame({
        "time": [34200.0],
        "bid_depth_1": [300],
        "ask_depth_1": [100],
    })

    result = calculate_imbalance(
        depth,
        depth_levels=(1,),
    )

    assert result.loc[0, "imbalance_1"] == pytest.approx(0.5)


def test_calculate_imbalance_handles_zero_total_depth():
    depth = pd.DataFrame({
        "bid_depth_1": [0],
        "ask_depth_1": [0],
    })

    result = calculate_imbalance(
        depth,
        depth_levels=(1,),
    )

    assert pd.isna(result.loc[0, "imbalance_1"])


def test_load_lobster_data(tmp_path):
    ticker_dir = tmp_path / "MSFT"
    ticker_dir.mkdir()

    date = "2012-06-21"
    start_time = 34200000
    end_time = 57600000

    message_file = (
        ticker_dir
        / f"MSFT_{date}_{start_time}_{end_time}_message_1.csv"
    )

    orderbook_file = (
        ticker_dir
        / f"MSFT_{date}_{start_time}_{end_time}_orderbook_1.csv"
    )

    message_file.write_text(
        "34200.0,1,1001,100,305000,1\n"
        "34200.1,2,1002,200,304900,-1\n"
    )

    orderbook_file.write_text(
        "305000,100,304900,200\n"
        "305100,150,304800,250\n"
    )

    result = load_lobster_data(
        data_root=tmp_path,
        ticker="MSFT",
        date=date,
        start_time=start_time,
        end_time=end_time,
        levels=(1,),
    )

    assert 1 in result
    assert len(result[1]["message"]) == 2
    assert len(result[1]["orderbook"]) == 2
    assert "time" in result[1]["orderbook"].columns


def test_load_lobster_data_detects_row_mismatch(tmp_path):
    ticker_dir = tmp_path / "MSFT"
    ticker_dir.mkdir()

    date = "2012-06-21"
    start_time = 34200000
    end_time = 57600000

    message_file = (
        ticker_dir
        / f"MSFT_{date}_{start_time}_{end_time}_message_1.csv"
    )

    orderbook_file = (
        ticker_dir
        / f"MSFT_{date}_{start_time}_{end_time}_orderbook_1.csv"
    )

    message_file.write_text(
        "34200.0,1,1001,100,305000,1\n"
        "34200.1,2,1002,200,304900,-1\n"
    )

    orderbook_file.write_text(
        "305000,100,304900,200\n"
    )

    with pytest.raises(ValueError, match="Row count mismatch"):
        load_lobster_data(
            data_root=tmp_path,
            ticker="MSFT",
            date=date,
            start_time=start_time,
            end_time=end_time,
            levels=(1,),
        )


def test_load_lobster_data_rejects_missing_ticker_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="Ticker directory not found"):
        load_lobster_data(
            data_root=tmp_path,
            ticker="MSFT",
            date="2012-06-21",
            start_time=34200000,
            end_time=57600000,
            levels=(1,),
        )


def test_load_lobster_data_rejects_invalid_levels(tmp_path):
    ticker_dir = tmp_path / "MSFT"
    ticker_dir.mkdir()

    with pytest.raises(ValueError, match="positive integers"):
        load_lobster_data(
            data_root=tmp_path,
            ticker="MSFT",
            date="2012-06-21",
            start_time=34200000,
            end_time=57600000,
            levels=(0,),
        )


def test_prepare_orderbook_rejects_invalid_price_scale():
    orderbook = pd.DataFrame({
        "time": [34200.0],
        "ask_price_1": [305000],
        "ask_size_1": [100],
        "bid_price_1": [304900],
        "bid_size_1": [200],
    })

    with pytest.raises(ValueError, match="price_scale must be positive"):
        prepare_orderbook(
            orderbook,
            levels=1,
            price_scale=0,
        )


def test_prepare_orderbook_detects_missing_columns():
    orderbook = pd.DataFrame({
        "time": [34200.0],
        "ask_price_1": [305000],
        "ask_size_1": [100],
    })

    with pytest.raises(ValueError, match="Missing order book columns"):
        prepare_orderbook(orderbook, levels=1)

