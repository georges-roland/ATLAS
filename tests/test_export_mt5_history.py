from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from atlas.data import load_candles
from scripts.export_mt5_history import HISTORY_START_UTC, export_history


class FakeMT5:
    TIMEFRAME_H1 = 16385

    def __init__(self, rates):
        self.rates = rates
        self.initialized = False
        self.shutdown_called = False
        self.request = None

    def initialize(self):
        self.initialized = True
        return True

    def account_info(self):
        return SimpleNamespace(server="Exness-MT5Trial9")

    def symbol_info(self, symbol):
        return SimpleNamespace(name=symbol) if symbol == "XAUUSDm" else None

    def copy_rates_range(self, symbol, timeframe, date_from, date_to):
        self.request = (symbol, timeframe, date_from, date_to)
        return self.rates

    def last_error(self):
        return (0, "no error")

    def shutdown(self):
        self.shutdown_called = True


def make_rate(open_time, close, tick_volume):
    return {
        "time": int(open_time.timestamp()),
        "open": close - 1.0,
        "high": close + 1.0,
        "low": close - 2.0,
        "close": close,
        "tick_volume": tick_volume,
        "spread": 20,
        "real_volume": 0,
    }


def test_export_uses_maximum_utc_range_drops_open_bar_and_writes_loader_csv(tmp_path):
    now = datetime(2026, 11, 28, 10, 30, tzinfo=timezone.utc)
    starts = pd.date_range("2026-11-28 08:00", periods=3, freq="h", tz="UTC")
    mt5 = FakeMT5(
        [
            make_rate(starts[0], 2700.0, 100),
            make_rate(starts[1], 2701.0, 110),
            make_rate(starts[2], 2702.0, 120),  # 10:00-11:00, still open at 10:30
        ]
    )
    output = tmp_path / "XAUUSDm_H1_exness.csv"

    result = export_history(mt5, output, now_utc=now)

    assert mt5.initialized
    assert mt5.shutdown_called
    assert mt5.request[0:3] == ("XAUUSDm", mt5.TIMEFRAME_H1, HISTORY_START_UTC)
    assert mt5.request[3] == now
    assert result.rows == 2
    assert result.first_time_utc == starts[0]
    assert result.last_time_utc == starts[1]

    candles = load_candles(output)
    assert len(candles) == 2
    assert candles.index.tz is not None
    assert candles["volume"].tolist() == [100, 110]
    assert candles["close"].tolist() == [2700.0, 2701.0]


def test_export_rejects_non_exness_terminal_without_writing(tmp_path):
    mt5 = FakeMT5([])
    mt5.account_info = lambda: SimpleNamespace(server="MetaQuotes-Demo")
    output = tmp_path / "must_not_exist.csv"

    with pytest.raises(RuntimeError, match="pas un serveur Exness"):
        export_history(
            mt5,
            output,
            now_utc=datetime(2026, 11, 28, 10, 30, tzinfo=timezone.utc),
        )

    assert mt5.shutdown_called
    assert not output.exists()
