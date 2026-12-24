"""Runtime data mode: live Bloomberg or a stored, read-only dataset.

``live`` (default on a desk machine) keeps the original behaviour: Bloomberg is
queried, results are cached in ``db/portviz.db`` and user files live in the
repository folders (``config/``, ``uploads/``, ``db/``).

``stored`` (default on Streamlit Community Cloud) never contacts Bloomberg,
Yahoo or any other external source. Market data is read from a versioned dataset
(``manifest.json`` + ``market.db`` [+ ``overlay_market_data.db``]) opened
read-only and shared by every session. Anything a user can change (portfolios,
parameters, overlay book, decision log, dashboard captures, named overlay
configs) lives in a per-session workspace seeded from the dataset's ``seed/``
folder, so concurrent users never see each other's data.

Environment / Streamlit secrets (root-level secrets are exported as env vars):
    EQUALIZER_DATA_MODE      live | stored
    EQUALIZER_DATASET_DIR    dataset folder (default: <repo>/datasets/demo)
    EQUALIZER_DATASET_URL    optional zip download of a dataset (stored mode)
    EQUALIZER_DATASET_SHA256 required checksum of that zip
    EQUALIZER_WORKSPACE_ROOT parent folder of the per-session workspaces
    EQUALIZER_CLOUD          force cloud limits (auto-detected on Community Cloud)
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as dt
import os
import re
import shutil
import sys
import tempfile
import threading
import time

import pandas as pd

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE, STORED = "live", "stored"
DEFAULT_DATASET_DIR = os.path.join(REPO_DIR, "datasets", "demo")
WORKSPACE_MAX_AGE_S = 24 * 3600

# Workspace-relative locations of user-mutable data in stored mode.
USER_PATHS = {
    "params": ("config", "equalizer_params.json"),
    "overlays": ("config", "overlays.json"),
    "decision_log": ("db", "equalizer.db"),
    "session_db": ("db", "session.db"),
    "portfolios": ("uploads", "portfolios"),
    "etf": ("uploads", "etf"),
    "overlay_configs": ("db", "put_spread_overlay_configs"),
    "overlay_cache": ("db", "overlay_market_data.db"),
}


class OfflineDataError(RuntimeError):
    """Raised when stored mode would need data that is not in the dataset."""


class BusyError(RuntimeError):
    """Raised when the cloud concurrency limit for expensive runs is reached."""


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def is_cloud() -> bool:
    """Streamlit Community Cloud (repo mounted under /mount/src) or forced via EQUALIZER_CLOUD."""
    if os.environ.get("EQUALIZER_CLOUD", "").strip():
        return _env_flag("EQUALIZER_CLOUD")
    return os.path.isdir("/mount/src")


def mode() -> str:
    value = os.environ.get("EQUALIZER_DATA_MODE", "").strip().lower()
    if value in (LIVE, STORED):
        return value
    if value:
        raise ValueError(f"EQUALIZER_DATA_MODE must be 'live' or 'stored', got {value!r}")
    return STORED if is_cloud() else LIVE


def is_stored() -> bool:
    stored = mode() == STORED
    if stored:
        enforce_offline()
    return stored


def enforce_offline() -> None:
    """Disable every external data client for this process (idempotent)."""
    from . import PortfolioHelpers as ph
    from .put_spread_overlay import bloomberg as overlay_bbg

    ph.blpapi = None
    overlay_bbg.blpapi = None
    # A ``None`` entry makes ``import yfinance`` raise ImportError, so no fallback can fetch.
    sys.modules["yfinance"] = None


def recording_enabled() -> bool:
    """Live mode stores reference snapshots so a dataset can be exported later."""
    return os.environ.get("EQUALIZER_RECORD_SNAPSHOTS", "1").strip() != "0" and mode() == LIVE


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

def dataset_dir() -> str:
    url = os.environ.get("EQUALIZER_DATASET_URL", "").strip()
    if url:
        from . import dataset as ds

        return ds.ensure_downloaded(url, os.environ.get("EQUALIZER_DATASET_SHA256", ""))
    configured = os.environ.get("EQUALIZER_DATASET_DIR", "").strip()
    if configured:
        return os.path.abspath(configured)
    # The synthetic demo is generated locally (never committed) when missing, and regenerated when an older
    # generator built it. Datasets from EQUALIZER_DATASET_DIR/URL or with another dataset_id are never touched.
    if os.environ.get("EQUALIZER_DEMO_AUTOBUILD", "1").strip().lower() not in ("0", "false", "no"):
        from . import demo_dataset

        if not os.path.isfile(os.path.join(DEFAULT_DATASET_DIR, "manifest.json")) or \
                demo_dataset.is_outdated(DEFAULT_DATASET_DIR):
            demo_dataset.ensure_built(DEFAULT_DATASET_DIR,
                                      os.environ.get("EQUALIZER_DEMO_AS_OF", "").strip() or None)
    return DEFAULT_DATASET_DIR


def dataset():
    """Validated manifest of the active dataset (stored mode); raises DatasetError if invalid."""
    from . import dataset as ds

    return ds.load(dataset_dir())


def as_of() -> pd.Timestamp:
    return pd.Timestamp(dataset().as_of).normalize()


def today(normalize: bool = True) -> pd.Timestamp:
    """Pinned to the dataset as-of date in stored mode, the calendar date otherwise."""
    if is_stored():
        return as_of()
    now_ = pd.Timestamp.today()
    return now_.normalize() if normalize else now_


def now() -> dt.datetime:
    if is_stored():
        return dt.datetime.combine(as_of().date(), dt.datetime.now().time())
    return dt.datetime.now()


def market_db_path(live_default: str) -> str:
    return dataset().path("market_db") if is_stored() else live_default


def overlay_db_path(live_default: str) -> str:
    if not is_stored():
        return live_default
    path = dataset().path("overlay_db", required=False)
    # Without an overlay dataset the cache is an empty per-session file: backtests report "no data".
    return path or user_path("overlay_cache", live_default)


# ---------------------------------------------------------------------------
# Per-session workspaces
# ---------------------------------------------------------------------------

_override: contextvars.ContextVar[str | None] = contextvars.ContextVar("equalizer_workspace", default=None)
_lock = threading.Lock()
_ready: dict[str, float] = {}


@contextlib.contextmanager
def use_workspace(path: str):
    """Bind the workspace explicitly (tests, scripts, worker threads)."""
    token = _override.set(os.path.abspath(path))
    try:
        yield
    finally:
        _override.reset(token)


def session_id() -> str:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        ctx = get_script_run_ctx(suppress_warning=True)
    except Exception:
        ctx = None
    return getattr(ctx, "session_id", None) or "local"


def workspace_root() -> str:
    return os.path.abspath(os.environ.get("EQUALIZER_WORKSPACE_ROOT", "").strip()
                           or os.path.join(tempfile.gettempdir(), "equalizer-sessions"))


def workspace() -> str:
    """Folder holding this session's mutable data, created and seeded on first use."""
    path = _override.get() or os.path.join(workspace_root(), re.sub(r"[^A-Za-z0-9_.-]", "_", session_id()))
    with _lock:
        last = _ready.get(path)
        if last is None or not os.path.isdir(path):
            _create_workspace(path)
        elif time.time() - last > 600:
            os.utime(path)  # keep active sessions out of the age-based sweep
            _ready[path] = time.time()
    return path


def _create_workspace(path: str) -> None:
    os.makedirs(path, exist_ok=True)
    marker = os.path.join(path, ".seeded")
    if not os.path.exists(marker):
        seed = dataset().seed_dir() if is_stored() else None
        if seed and os.path.isdir(seed):
            shutil.copytree(seed, path, dirs_exist_ok=True)
        for parts in USER_PATHS.values():
            os.makedirs(os.path.join(path, parts[0]), exist_ok=True)
        os.makedirs(os.path.join(path, "uploads", "portfolios"), exist_ok=True)
        with open(marker, "w", encoding="utf-8") as fh:
            fh.write(dt.datetime.now().isoformat(timespec="seconds"))
    _ready[path] = time.time()
    if not _override.get():
        _sweep(os.path.dirname(path), keep=path)


def _sweep(root: str, keep: str) -> None:
    """Delete abandoned session workspaces (no activity for WORKSPACE_MAX_AGE_S)."""
    cutoff = time.time() - WORKSPACE_MAX_AGE_S
    try:
        entries = list(os.scandir(root))
    except OSError:
        return
    for entry in entries:
        try:
            if entry.is_dir() and entry.path != keep and entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry.path, ignore_errors=True)
                _ready.pop(entry.path, None)
        except OSError:
            continue


def reset_workspace() -> None:
    """Discard this session's changes and reseed from the dataset."""
    path = workspace()
    with _lock:
        shutil.rmtree(path, ignore_errors=True)
        _ready.pop(path, None)
    workspace()


def user_path(kind: str, live_default: str) -> str:
    """Location of user-mutable data: the repo path in live mode, the session workspace in stored mode."""
    if not is_stored():
        return live_default
    return os.path.join(workspace(), *USER_PATHS[kind])


# ---------------------------------------------------------------------------
# Cloud resource limits
# ---------------------------------------------------------------------------

def limits() -> dict:
    """Caps for expensive runs. Community Cloud gives ~1 GB RAM and a few shared vCPUs."""
    cloud = is_cloud()
    # One 5-year overlay backtest takes ~30 s on a desktop core (tools/profile_memory.py), so the
    # cloud grid cap keeps a research run to a few minutes on shared vCPUs.
    return {
        "max_grid_combinations": int(os.environ.get("EQUALIZER_MAX_GRID", 8 if cloud else 500)),
        "max_concurrent_runs": int(os.environ.get("EQUALIZER_MAX_CONCURRENT_RUNS", 1 if cloud else 8)),
        "max_backtest_years": float(os.environ.get("EQUALIZER_MAX_BACKTEST_YEARS", 12 if cloud else 100)),
    }


_heavy: threading.BoundedSemaphore | None = None
_heavy_size = 0


@contextlib.contextmanager
def heavy_run(timeout: float = 90.0):
    """Serialise expensive optimisation/backtest runs across sessions in cloud mode."""
    global _heavy, _heavy_size
    size = max(1, limits()["max_concurrent_runs"])
    with _lock:
        if _heavy is None or _heavy_size != size:
            _heavy, _heavy_size = threading.BoundedSemaphore(size), size
        sem = _heavy
    if not sem.acquire(timeout=timeout):
        raise BusyError("Another user's optimisation is running. Please retry in a minute.")
    try:
        yield
    finally:
        sem.release()
