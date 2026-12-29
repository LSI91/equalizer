"""Stored-data mode: offline enforcement, dataset manifests, live/stored parity and session isolation."""

import datetime as dt
import json
import os
import shutil
import socket
import sqlite3
import threading
from contextlib import closing

import pandas as pd
import pytest

from helpers import PortfolioHelpers as ph
from helpers import data_cache, demo_dataset, peers, price_store, refdata, runtime, ui, user_data
from helpers import dataset as ds
from helpers import equalizer_context as ec
from helpers import market_data as md_mod
from helpers import overlays as ov
from helpers import params as P

from tests.stored_fixtures import AS_OF

pytest_plugins = ("tests.stored_fixtures",)


@pytest.fixture
def cleanup_large_datasets(tmp_path):
    yield
    for name in ("datasets", "configured", "legacy"):
        path = tmp_path / name
        if path.exists():
            shutil.rmtree(path)
    live_db = tmp_path / "live.db"
    if live_db.exists():
        live_db.unlink()


@pytest.fixture
def stored(monkeypatch, tmp_path, demo_root):
    monkeypatch.setenv("EQUALIZER_DATA_MODE", "stored")
    monkeypatch.setenv("EQUALIZER_DATASET_DIR", demo_root)
    monkeypatch.setenv("EQUALIZER_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    return demo_root


def _seed_portfolios(root):
    return os.path.join(root, "seed", "uploads", "portfolios")


def _run_pipeline(positions, values):
    today = pd.Timestamp(AS_OF)
    md = ec.load_market(positions, values, today=today)
    ctx = ec.analyse(md, positions, values, today=today)
    return md, ctx, ec.recommend(ctx)


# ---------------------------------------------------------------------------
# Offline enforcement
# ---------------------------------------------------------------------------

def test_stored_mode_runs_the_full_pipeline_without_network(stored, tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("stored mode attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    with runtime.use_workspace(str(tmp_path / "ws")):
        assert runtime.is_stored()
        assert runtime.today() == pd.Timestamp(AS_OF)
        assert ph.blpapi is None
        with pytest.raises(ImportError):
            import yfinance  # noqa: F401
        with pytest.raises(runtime.OfflineDataError):
            ph.fetch_data_from_yahoo(["ZNVL US Equity"], "2025-01-01", AS_OF)
        assert ui.bloomberg_reachable() is False
        assert data_cache.bloomberg_session() is None

        positions = ph.concatenate_portfolio_csvs()
        assert set(positions["Portfolio"].str.split(", ").explode()) == {"DEMO01", "DEMO02"}
        md, ctx, eng = _run_pipeline(positions, P.defaults())
    assert md.as_of == AS_OF
    assert md.history["PX_LAST"].index.max() == pd.Timestamp(AS_OF)
    assert ctx["signals"]["Rating status"].eq("Rated").sum() >= 10
    assert set(ctx["signals"].index[ctx["signals"]["Score"].isna()]) == {"ZTEC US Equity", "ZWLD SW Equity"}
    assert ctx["signals"]["Analyst rating"].notna().sum() >= 10
    assert ctx["signals"]["Peer signals available"].gt(0).any()
    assert not eng["trades"].empty


def test_stored_mode_never_writes_to_the_shared_dataset(stored, tmp_path):
    before = {name: os.path.getmtime(os.path.join(stored, name)) for name in ("market.db", "overlay_market_data.db")}
    with runtime.use_workspace(str(tmp_path / "ws")):
        with pytest.raises(sqlite3.OperationalError):
            refdata.record_values({"ZNVL US Equity": {"PX_LAST": 1.0}})
        out = price_store.get_history_panel(["ZNVL US Equity", "UNKNOWN Equity"], "2025-06-01", AS_OF,
                                            fetch_fn=lambda *a: pytest.fail("stored mode fetched"))
    assert list(out.columns) == ["ZNVL US Equity"]
    assert before == {name: os.path.getmtime(os.path.join(stored, name)) for name in before}
    assert ds.validate(stored) == []


# ---------------------------------------------------------------------------
# Dataset manifest
# ---------------------------------------------------------------------------

def _tiny_dataset(root, as_of="2025-06-30", last_obs="2025-06-30", provenance=None):
    os.makedirs(root, exist_ok=True)
    with closing(price_store.connect(os.path.join(root, "market.db"))) as conn, conn:
        conn.execute("INSERT INTO price_history VALUES ('X Index', 'X Index', 'PX_LAST', ?, 1.0, 'now')", (last_obs,))
    prov = provenance or {"source": "synthetic", "license": "CC0-1.0", "redistribution": "unrestricted"}
    ds.write_manifest(root, dataset_id="t", version="1", as_of=as_of, provenance=prov,
                      files={"market_db": "market.db"}, seed=None)
    return root


def test_manifest_records_coverage_and_validates(tmp_path, demo_root):
    root = _tiny_dataset(str(tmp_path / "ok"))
    assert ds.validate(root) == []
    m = json.load(open(os.path.join(demo_root, ds.MANIFEST), encoding="utf-8"))
    assert m["as_of"] == AS_OF and m["provenance"]["source"] == "synthetic"
    assert m["coverage"]["price_history"]["PX_LAST"]["last"] == AS_OF
    assert m["coverage"]["identifier_map"] > 0 and m["coverage"]["overlay"]["series"] > 100


def test_first_cloud_boot_auto_builds_the_demo_without_deadlocking(tmp_path, monkeypatch, cleanup_large_datasets):
    # Community Cloud first start: stored mode, no dataset configured or present yet.
    monkeypatch.setenv("EQUALIZER_DATA_MODE", "stored")
    monkeypatch.delenv("EQUALIZER_DATASET_DIR", raising=False)
    monkeypatch.setenv("EQUALIZER_DEMO_AS_OF", AS_OF)
    monkeypatch.setattr(runtime, "DEFAULT_DATASET_DIR", str(tmp_path / "datasets" / "demo"))
    result = {}

    def boot():
        try:
            result["as_of"] = runtime.as_of()
        except BaseException as exc:  # surfaced below
            result["error"] = exc

    worker = threading.Thread(target=boot, daemon=True)
    worker.start()
    worker.join(timeout=300)
    assert not worker.is_alive(), "demo auto-build deadlocked"
    assert "error" not in result, result.get("error")
    assert result["as_of"] == pd.Timestamp(AS_OF)
    assert ds.validate(runtime.DEFAULT_DATASET_DIR) == []
    with pytest.raises(RuntimeError, match="re-entered"):
        demo_dataset._building.active = True
        try:
            demo_dataset.ensure_built(str(tmp_path / "other"))
        finally:
            demo_dataset._building.active = False


def _set_manifest(root, **changes):
    path = os.path.join(root, ds.MANIFEST)
    with open(path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest.update(changes)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh)


def test_outdated_synthetic_demo_is_rebuilt_but_other_datasets_are_never_touched(
        tmp_path, monkeypatch, demo_root, cleanup_large_datasets):
    monkeypatch.setenv("EQUALIZER_DATA_MODE", "stored")
    monkeypatch.delenv("EQUALIZER_DATASET_DIR", raising=False)
    monkeypatch.delenv("EQUALIZER_DATASET_URL", raising=False)
    monkeypatch.delenv("EQUALIZER_DEMO_AS_OF", raising=False)
    default = str(tmp_path / "datasets" / "demo")
    monkeypatch.setattr(runtime, "DEFAULT_DATASET_DIR", default)

    # A demo built by the previous generator (no analyst data) is regenerated for its own as-of date.
    shutil.copytree(demo_root, default)
    _set_manifest(default, version="1+20250630")
    assert demo_dataset.is_outdated(default)
    assert runtime.dataset_dir() == default
    manifest = json.load(open(os.path.join(default, ds.MANIFEST), encoding="utf-8"))
    assert manifest["version"] == f"{demo_dataset.VERSION}+20250630" and manifest["as_of"] == AS_OF
    assert ds.validate(default) == []

    def no_build(*args, **kwargs):
        pytest.fail("a dataset that is not an outdated synthetic demo was rebuilt")

    monkeypatch.setattr(demo_dataset, "build", no_build)
    assert runtime.dataset_dir() == default  # current demo: no rebuild
    # Externally supplied data placed at the default location: another id, or non-synthetic provenance.
    for changes in ({"dataset_id": "desk-export"},
                    {"provenance": {"source": "bloomberg", "license": "internal", "redistribution": "internal"}}):
        shutil.rmtree(default)
        shutil.copytree(demo_root, default)
        _set_manifest(default, version="1+20250630", **changes)
        assert not demo_dataset.is_outdated(default)
        assert runtime.dataset_dir() == default
    shutil.rmtree(default)
    # A configured dataset directory is never rebuilt, even when it is an outdated demo.
    configured = str(tmp_path / "configured")
    shutil.copytree(demo_root, configured)
    _set_manifest(configured, version="1+20250630")
    monkeypatch.setenv("EQUALIZER_DATASET_DIR", configured)
    assert runtime.dataset_dir() == os.path.abspath(configured)
    assert json.load(open(os.path.join(configured, ds.MANIFEST), encoding="utf-8"))["version"] == "1+20250630"


def test_previously_deployed_dataset_without_analyst_data_still_rates_stocks(
        tmp_path, monkeypatch, demo_root, cleanup_large_datasets):
    legacy = str(tmp_path / "legacy")
    shutil.copytree(demo_root, legacy)
    with closing(sqlite3.connect(os.path.join(legacy, "market.db"))) as conn, conn:
        conn.execute("DELETE FROM price_history WHERE field LIKE 'BEST_ANALYST%'")
        conn.execute("DELETE FROM reference_snapshot WHERE field LIKE 'BEST_ANALYST%'")
    manifest = json.load(open(os.path.join(legacy, ds.MANIFEST), encoding="utf-8"))
    files = {kind: entry["path"] for kind, entry in manifest["files"].items()}
    ds.write_manifest(legacy, dataset_id="desk-legacy", version="1", as_of=AS_OF,
                      provenance=manifest["provenance"], files=files, seed=manifest["seed"])
    monkeypatch.setenv("EQUALIZER_DATA_MODE", "stored")
    monkeypatch.setenv("EQUALIZER_DATASET_DIR", legacy)
    monkeypatch.setenv("EQUALIZER_WORKSPACE_ROOT", str(tmp_path / "workspaces"))
    with runtime.use_workspace(str(tmp_path / "ws")):
        positions = ph.concatenate_portfolio_csvs()
        _, ctx, eng = _run_pipeline(positions, P.defaults())
    signals = ctx["signals"]
    assert signals["Analyst rating"].isna().all()
    assert signals["Rating status"].eq("Rated").sum() >= 10
    assert signals.loc[signals["Rating status"].eq("Rated"), "Coverage"].le(80.0 + 1e-9).all()
    assert not eng["trades"].empty


def test_manifest_rejects_tampering_missing_tables_and_lookahead(tmp_path):
    tampered = _tiny_dataset(str(tmp_path / "tampered"))
    with sqlite3.connect(os.path.join(tampered, "market.db")) as conn:
        conn.execute("UPDATE price_history SET value = 2.0")
    assert any("sha256" in e for e in ds.validate(tampered))

    missing = _tiny_dataset(str(tmp_path / "missing"))
    with sqlite3.connect(os.path.join(missing, "market.db")) as conn:
        conn.execute("DROP TABLE identifier_map")
    assert any("identifier_map" in e for e in ds.validate(missing, verify_checksums=False))

    ahead = _tiny_dataset(str(tmp_path / "ahead"), as_of="2025-06-27", last_obs="2025-06-30")
    assert any("after as_of" in e for e in ds.validate(ahead))
    with pytest.raises(ds.DatasetError):
        ds.load(ahead)


def test_cloud_refuses_bloomberg_data_without_redistribution_approval(tmp_path):
    bbg = {"source": "bloomberg", "license": "Bloomberg terminal", "redistribution": "internal-only"}
    root = _tiny_dataset(str(tmp_path / "bbg"), provenance=bbg)
    assert ds.validate(root, cloud=False) == []
    assert any("redistribution" in e for e in ds.validate(root, cloud=True))


def _dated_dataset(root, late_table=None, as_of="2025-06-30", late="2025-07-01"):
    """Market + overlay DBs with one row in every dated table; ``late_table`` gets a row after as_of."""
    from helpers import daily_dashboard
    from helpers.put_spread_overlay import market_data as omd

    day = lambda t: late if t == late_table else as_of  # noqa: E731
    os.makedirs(root, exist_ok=True)
    with closing(price_store.connect(os.path.join(root, "market.db"))) as conn, conn:
        conn.execute("INSERT INTO price_history VALUES ('X Index', 'X Index', 'PX_LAST', ?, 1.0, 'now')",
                     (day("price_history"),))
        conn.execute("INSERT INTO reference_snapshot VALUES ('X Index', 'NAME', '\"X\"', ?, 'now')",
                     (day("reference_snapshot"),))
        conn.execute(daily_dashboard._SNAPSHOT_SCHEMA)
        conn.execute("INSERT INTO daily_signal_snapshots VALUES ('all', ?, 'now', '{}')",
                     (day("daily_signal_snapshots"),))
    omd.MarketDataCache(os.path.join(root, "overlay.db"))
    with closing(sqlite3.connect(os.path.join(root, "overlay.db"))) as conn, conn:
        conn.execute("INSERT INTO obs VALUES ('VIX', ?, 15.0, 'now')", (day("obs"),))
    ds.write_manifest(root, dataset_id="t", version="1", as_of=as_of,
                      provenance={"source": "synthetic", "license": "CC0-1.0", "redistribution": "unrestricted"},
                      files={"market_db": "market.db", "overlay_db": "overlay.db"}, seed=None)
    return root


@pytest.mark.parametrize("table", ["price_history", "reference_snapshot", "daily_signal_snapshots", "obs"])
def test_manifest_rejects_rows_after_as_of_in_every_dated_table(tmp_path, table):
    assert ds.validate(_dated_dataset(str(tmp_path / "ok")), cloud=False) == []
    errors = ds.validate(_dated_dataset(str(tmp_path / table), late_table=table), cloud=False)
    assert len(errors) == 1 and f"{table} has rows after as_of" in errors[0]


def test_export_turns_a_live_cache_into_a_point_in_time_internal_dataset(tmp_path, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "export_dataset", os.path.join(runtime.REPO_DIR, "tools", "export_dataset.py"))
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    live = str(tmp_path / "portviz.db")  # an older live cache: price_history only, no snapshot tables yet
    with closing(sqlite3.connect(live)) as conn, conn:
        conn.execute("CREATE TABLE price_history (identifier TEXT, bbg_ticker TEXT, field TEXT, date TEXT, "
                     "value REAL, fetched_at TEXT, PRIMARY KEY (identifier, field, date))")
        conn.executemany("INSERT INTO price_history VALUES ('X Index', 'X Index', 'PX_LAST', ?, 1.0, 'now')",
                         [("2019-01-02",), ("2025-06-30",), ("2025-07-01",)])
    out = str(tmp_path / "desk")
    m = exporter.export(out, market_db=live, overlay_db=None, as_of="2025-06-30", history_years=5,
                        dataset_id="desk", version=None, source="bloomberg", redistribution="internal-only",
                        license_text="internal")

    assert "reference_snapshot is empty" in capsys.readouterr().out
    assert m["seed"] is None and m["coverage"]["price_history"]["PX_LAST"] == {
        "identifiers": 1, "first": "2025-06-30", "last": "2025-06-30", "observations": 1}
    assert ds.validate(out, cloud=False) == []
    assert any("redistribution" in e for e in ds.validate(out, cloud=True))
    with closing(sqlite3.connect(live)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM price_history").fetchone()[0] == 3  # source untouched

    # A cache used live after the cutoff: late snapshots, signal captures and overlay observations are cut.
    src = _dated_dataset(str(tmp_path / "late_src"), late_table=None, as_of="2025-07-01")
    m = exporter.export(str(tmp_path / "cut"), market_db=os.path.join(src, "market.db"),
                        overlay_db=os.path.join(src, "overlay.db"), as_of="2025-06-30", history_years=None,
                        dataset_id="desk", version=None, source="bloomberg", redistribution="internal-only",
                        license_text="internal")
    assert ds.validate(str(tmp_path / "cut"), cloud=False) == []
    cov = m["coverage"]
    assert "PX_LAST" not in cov["price_history"] and cov["reference_snapshot"]["identifiers"] == 0
    assert cov["daily_signal_snapshots"] == 0 and cov["overlay"]["series"] == 0


# ---------------------------------------------------------------------------
# Live mode is unaffected by the offline machinery
# ---------------------------------------------------------------------------

def _forbidden(*args, **kwargs):
    raise AssertionError("live mode consulted the stored dataset")


def test_live_mode_keeps_bloomberg_paths_and_never_touches_the_dataset(tmp_path, monkeypatch):
    import sys
    import types

    from helpers.put_spread_overlay import market_data as omd

    blp, yf = object(), types.ModuleType("yfinance")
    monkeypatch.setattr(ph, "blpapi", blp)
    monkeypatch.setitem(sys.modules, "yfinance", yf)
    monkeypatch.setattr(runtime, "dataset", _forbidden)
    monkeypatch.setattr(runtime, "dataset_dir", _forbidden)
    monkeypatch.setattr(demo_dataset, "ensure_built", _forbidden)
    live_db = str(tmp_path / "portviz.db")
    monkeypatch.setattr(price_store, "DB_PATH", live_db)
    monkeypatch.setenv("EQUALIZER_RECORD_SNAPSHOTS", "1")

    calls = []

    def bbg_px_last(tickers):
        calls.append(tickers)
        return pd.DataFrame({"A US Equity": [10.0]})

    px_last = refdata.route("get_px_last", bbg_px_last)
    assert px_last(["A US Equity"]).iloc[0, 0] == 10.0 and calls == [["A US Equity"]]
    assert refdata.read_reference(["A US Equity"], ["PX_LAST"], live_db) == {("a us equity", "PX_LAST"): 10.0}

    def broken(*args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(refdata, "record_values", broken)
    assert px_last(["A US Equity"]).iloc[0, 0] == 10.0 and len(calls) == 2  # recording failure is swallowed

    with closing(price_store.connect()) as conn, conn:  # writable live cache, not the read-only dataset
        conn.execute("INSERT INTO price_history VALUES ('A', 'A', 'PX_LAST', '2025-01-02', 1.0, 'now')")
    assert runtime.mode() == runtime.LIVE and not runtime.is_cloud()
    assert runtime.today() == pd.Timestamp.today().normalize()
    assert runtime.user_path("params", "live.json") == "live.json"
    assert runtime.overlay_db_path("overlay.db") == "overlay.db"
    assert runtime.limits()["max_grid_combinations"] == 500
    assert omd.last_completed_session() < dt.date.today()  # calendar-based, no dataset lookup
    assert ph.blpapi is blp and sys.modules["yfinance"] is yf


def test_data_mode_resolution(monkeypatch):
    monkeypatch.delenv("EQUALIZER_DATA_MODE")
    monkeypatch.setenv("EQUALIZER_CLOUD", "0")
    assert runtime.mode() == runtime.LIVE  # desk default, even if a dataset folder exists
    monkeypatch.setenv("EQUALIZER_CLOUD", "1")
    assert runtime.mode() == runtime.STORED  # Community Cloud default
    monkeypatch.setenv("EQUALIZER_DATA_MODE", "LIVE ")
    assert runtime.mode() == runtime.LIVE  # explicit choice wins over cloud detection
    monkeypatch.setenv("EQUALIZER_DATA_MODE", "offline")
    with pytest.raises(ValueError, match="must be 'live' or 'stored'"):
        runtime.mode()  # a typo fails loudly instead of silently picking a mode


# ---------------------------------------------------------------------------
# Live / stored parity
# ---------------------------------------------------------------------------

def test_live_and_stored_modes_produce_identical_analytics(demo_root, tmp_path, monkeypatch, cleanup_large_datasets):
    """Live mode over a store holding the dataset's data must match stored mode exactly."""
    portfolios = _seed_portfolios(demo_root)
    values = P.defaults()
    live_db = str(tmp_path / "live.db")
    shutil.copy(os.path.join(demo_root, "market.db"), live_db)

    with monkeypatch.context() as m:
        # Bloomberg "answers" with what was recorded; history fetches return nothing new.
        m.setattr(price_store, "DB_PATH", live_db)
        m.setattr(ph, "blpapi", None)
        m.setattr(ph, "default_etf_dir", lambda: str(tmp_path / "etf"))
        for name in refdata.ROUTED:
            m.setattr(ph, name, refdata.SERVE[name])
        m.setattr(md_mod, "fetch_bbg_history", lambda *a, **k: {})
        m.setattr(peers, "fetch_bbg_peers", lambda *a, **k: {})
        live_positions = ph.concatenate_portfolio_csvs(path=portfolios)
        live = _run_pipeline(live_positions, values)

    monkeypatch.setenv("EQUALIZER_DATA_MODE", "stored")
    monkeypatch.setenv("EQUALIZER_DATASET_DIR", demo_root)
    with runtime.use_workspace(str(tmp_path / "ws")):
        stored_positions = ph.concatenate_portfolio_csvs()
        stored = _run_pipeline(stored_positions, values)

    pd.testing.assert_frame_equal(live_positions, stored_positions)
    for field, panel in live[0].history.items():
        pd.testing.assert_frame_equal(panel, stored[0].history[field], obj=field)
    assert live[0].peer_groups == stored[0].peer_groups
    for key in ("holdings", "signals", "vol", "cov", "factor_betas"):
        pd.testing.assert_frame_equal(live[1][key], stored[1][key], obj=key)
    pd.testing.assert_frame_equal(live[2]["trades"], stored[2]["trades"])


def test_recorded_bloomberg_responses_are_served_back_in_stored_mode(tmp_path, monkeypatch):
    root = str(tmp_path / "recorded")
    os.makedirs(root)
    db = os.path.join(root, "market.db")
    live = pd.DataFrame({"Ticker": ["AAPL US Equity"], "PE_RATIO": [31.5], "CRNCY": ["USD"],
                         "EXPECTED_REPORT_DT": [dt.date(2025, 7, 31)]})
    monkeypatch.setenv("EQUALIZER_RECORD_SNAPSHOTS", "1")
    monkeypatch.setattr(price_store, "DB_PATH", db)
    monkeypatch.setattr(ph, "blpapi", object())  # recording requires a Bloomberg client
    wrapped = refdata.route("get_bbg_reference_fields", lambda tickers, fields: live)
    assert wrapped(["AAPL US Equity"], ["PE_RATIO", "CRNCY", "EXPECTED_REPORT_DT"]) is live
    refdata.route("get_full_bbg_tickers_from_isins", lambda ids: ["AAPL US Equity"])(["US0378331005"])
    recorded_on = dt.date.today().isoformat()  # live recording stamps snapshots with the capture date
    with closing(price_store.connect(db)) as conn, conn:
        conn.execute("INSERT INTO price_history VALUES ('AAPL US Equity', 'AAPL US Equity', 'PX_LAST', ?, 200.0, 'n')",
                     (recorded_on,))
    ds.write_manifest(root, dataset_id="rec", version="1", as_of=recorded_on, files={"market_db": "market.db"},
                      seed=None,
                      provenance={"source": "bloomberg", "license": "internal", "redistribution": "internal-only"})

    monkeypatch.setenv("EQUALIZER_DATA_MODE", "stored")
    monkeypatch.setenv("EQUALIZER_DATASET_DIR", root)
    served = ph.get_bbg_reference_fields(["AAPL US Equity"], ["PE_RATIO", "CRNCY", "EXPECTED_REPORT_DT", "PX_LAST"])
    assert served.iloc[0].to_dict() == {"Ticker": "AAPL US Equity", "PE_RATIO": 31.5, "CRNCY": "USD",
                                        "EXPECTED_REPORT_DT": "2025-07-31", "PX_LAST": 200.0}
    assert ph.get_full_bbg_tickers_from_isins(["US0378331005", "XS0000000000"]) == ["AAPL US Equity", "XS0000000000"]


def test_unavailable_fund_type_lookup_keeps_saved_etf_list(tmp_path, monkeypatch, demo_root):
    etf_dir = tmp_path / "etf"
    etf_dir.mkdir()
    (etf_dir / "etf_tickers.csv").write_text("Ticker;FUND_TYP\nZTEC US Equity;ETF\n", encoding="utf-8")
    monkeypatch.setattr(ph, "default_etf_dir", lambda: str(etf_dir))
    monkeypatch.setattr(ph, "get_full_bbg_tickers_from_isins", lambda ids: list(ids))
    monkeypatch.setattr(ph, "get_fund_type", lambda tickers, fields=None: pd.DataFrame(
        {"Ticker": tickers, "FUND_TYP": [pd.NA] * len(tickers)}))
    assert not ph.concatenate_portfolio_csvs(path=_seed_portfolios(demo_root)).empty
    assert (etf_dir / "etf_tickers.csv").read_text(encoding="utf-8") == "Ticker;FUND_TYP\nZTEC US Equity;ETF\n"


# ---------------------------------------------------------------------------
# Per-session workspaces and user data
# ---------------------------------------------------------------------------

def test_concurrent_sessions_have_isolated_user_data(stored, tmp_path):
    barrier = threading.Barrier(2)
    results, errors = {}, []

    def session(name, weeks, drop):
        try:
            with runtime.use_workspace(str(tmp_path / name)):
                files = ph.list_portfolio_files()
                barrier.wait()
                values = P.defaults()
                values["risk.lookback_weeks"] = weeks
                P.save(values)
                if drop:
                    user_data.delete_portfolio(next(f for f in files if f.startswith("DEMO02")))
                ov.save(ov.from_records([{"Underlying": f"{name} US Equity"}]))
                barrier.wait()
                positions = data_cache.load_positions()
                results[name] = (P.load()["risk.lookback_weeks"], ph.list_portfolio_files(),
                                 sorted(positions["Portfolio"].unique()), list(ov.load()["Underlying"]))
        except Exception as exc:  # surfaced below
            errors.append(exc)
            barrier.abort()

    threads = [threading.Thread(target=session, args=("alice", 52, True)),
               threading.Thread(target=session, args=("bob", 78, False))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors
    assert results["alice"][0] == 52 and results["bob"][0] == 78
    assert [f[:6] for f in results["alice"][1]] == ["DEMO01"]
    assert [f[:6] for f in results["bob"][1]] == ["DEMO01", "DEMO02"]
    assert "DEMO02" not in " ".join(results["alice"][2]) and "DEMO02" in " ".join(results["bob"][2])
    assert results["alice"][3] == ["alice US Equity"] and results["bob"][3] == ["bob US Equity"]


def test_portfolio_upload_validation(stored, tmp_path):
    seed = _seed_portfolios(stored)
    data = open(os.path.join(seed, os.listdir(seed)[0]), "rb").read()
    with runtime.use_workspace(str(tmp_path / "ws")):
        name, rows = user_data.save_portfolio_upload("123456_01.07.2025.xlsx", data)
        assert rows > 0 and name in ph.list_portfolio_files()
        with pytest.raises(ValueError, match="Cannot read"):
            user_data.save_portfolio_upload("broken.xlsx", b"not a workbook")
        with pytest.raises(ValueError, match="file name"):
            user_data.save_portfolio_upload("bad;name.xlsx", data)
        assert "broken.xlsx" not in ph.list_portfolio_files()
        assert not [f for f in os.listdir(ph.default_portfolios_dir()) if f.endswith(".part")]


def test_configuration_bundle_round_trip(stored, tmp_path):
    from helpers.put_spread_overlay import config as overlay_config

    with runtime.use_workspace(str(tmp_path / "ws")):
        values = P.defaults()
        values["risk.lookback_weeks"] = 60
        P.save(values)
        ov.save(ov.from_records([{"Underlying": "ZNVL US Equity", "Quantity": 3}]))
        overlay_config.save_named_config(overlay_config.StrategyConfig(), "mine")
        bundle = user_data.export_bundle()
        runtime.reset_workspace()
        assert P.load()["risk.lookback_weeks"] != 60 and ov.load().empty
        written = user_data.apply_bundle(user_data.parse_bundle(bundle))
        assert len(written) == 3
        assert P.load()["risk.lookback_weeks"] == 60
        assert list(ov.load()["Underlying"]) == ["ZNVL US Equity"]
        assert overlay_config.list_named_configs() == ["mine"]
        # A bundle exported before params were versioned: old scoring weights are dropped, the rest is kept.
        legacy = json.loads(bundle)
        legacy["params"] = {"signals.w_momentum": 5.0, "signals.w_trend": 1.0, "risk.lookback_weeks": 70}
        parsed = user_data.parse_bundle(json.dumps(legacy))
        assert parsed["params_reset"] == ["signals.w_momentum", "signals.w_trend"]
        user_data.apply_bundle(parsed)
        assert P.load()["risk.lookback_weeks"] == 70
        assert P.load()["signals.w_momentum"] == P.SPECS_BY_KEY["signals.w_momentum"].default
        assert json.loads(user_data.export_bundle())["params"][P.VERSION_KEY] == P.PARAMS_VERSION
    with pytest.raises(ValueError, match="format"):
        user_data.parse_bundle(b'{"format": "other"}')


# ---------------------------------------------------------------------------
# App smoke test (every page, stored mode)
# ---------------------------------------------------------------------------

def test_every_page_renders_in_stored_mode(stored, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from streamlit.util import calc_hash
    from unittest.mock import Mock

    network_attempts = []
    market_load = Mock(wraps=ec.load_market)
    monkeypatch.setattr(ec, "load_market", market_load)

    def no_network(*args, **kwargs):
        network_attempts.append((args, kwargs))
        raise AssertionError("stored mode attempted a network connection")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    app = AppTest.from_file("streamlit_app.py", default_timeout=180).run()
    assert not app.exception
    assert any("Stored data as of" in str(m.value) for m in app.markdown)
    market_load.assert_not_called()
    app.button(key="daily_refresh").click().run()
    assert not app.exception
    market_load.assert_called_once()
    ticker = app.selectbox(key="daily_focus").value
    app.button(key="daily_open_rec").click().run()
    assert not app.exception
    assert any(f"Focused review · {ticker}" in h.value for h in app.subheader)
    assert not any(b.label == "Refresh peer lists" for b in app.button)
    app.toggle(key="daily_full_package").set_value(True).run()
    assert not app.exception
    assert any(h.value == "Full recommendation package" for h in app.header)
    assert any(h.value == "Trade sheet (shares)" for h in app.subheader)
    assert not any(b.label == "Refresh peer lists" for b in app.button)
    app._page_hash = calc_hash("analytics")
    app.run()
    assert not app.exception
    for section in ("Risk & signals", "Vol dashboard", "Portfolio analysis", "Attribution",
                    "Scenario analysis", "Put spread overlay", "Overlay book"):
        app.selectbox(key="analytics_section").set_value(section).run()
        assert not app.exception, (section, app.exception)
        if section == "Risk & signals":
            assert app.button(key="eq_peers_risk").disabled
        load = [b for b in app.button if str(b.key).startswith("eq_load_")
                or b.key in ("portfolio_analysis_load_button", "attribution_load_button")]
        for button in load:
            if not button.disabled:
                button.click().run()
                assert not app.exception, (section, app.exception)
    for path in ("trading", "decisions", "data", "parameters"):
        app._page_hash = calc_hash(path)
        app.run()
        assert not app.exception, (path, app.exception)
        if path == "trading":
            assert any(header.value == "Trading" for header in app.header)
            assert len([b for b in app.button if b.key == "pre_trade_retrieve_button"]) == 1
        elif path == "decisions":
            assert any(header.value == "Decision log" for header in app.header)
    assert not network_attempts
