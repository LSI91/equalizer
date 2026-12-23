"""Keep the suite in live mode and undo stored-mode process changes after each test."""

import os
import sys

# Also at import time: class-level setup runs before function fixtures, and on a Community Cloud-like
# host (/mount/src) the default mode would otherwise be stored.
os.environ.update(EQUALIZER_DATA_MODE="live", EQUALIZER_RECORD_SNAPSHOTS="0", EQUALIZER_CLOUD="0")

import pytest

from helpers import PortfolioHelpers as ph
from helpers.put_spread_overlay import bloomberg as overlay_bbg

_MISSING = object()


@pytest.fixture(autouse=True)
def _isolate_data_mode(monkeypatch):
    monkeypatch.setenv("EQUALIZER_DATA_MODE", "live")
    monkeypatch.setenv("EQUALIZER_RECORD_SNAPSHOTS", "0")
    monkeypatch.setenv("EQUALIZER_CLOUD", "0")
    monkeypatch.delenv("EQUALIZER_DATASET_URL", raising=False)
    saved = ph.blpapi, overlay_bbg.blpapi, sys.modules.get("yfinance", _MISSING)
    yield
    ph.blpapi, overlay_bbg.blpapi = saved[0], saved[1]
    if saved[2] is _MISSING:
        sys.modules.pop("yfinance", None)
    else:
        sys.modules["yfinance"] = saved[2]
