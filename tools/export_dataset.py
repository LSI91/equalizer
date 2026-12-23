"""Export the live Bloomberg cache into a stored-mode dataset folder.

Run on the Bloomberg machine after the app has been used in live mode (which records the
reference snapshot and ISIN map into ``db/portviz.db``)::

    python tools/export_dataset.py --out datasets/desk --as-of 2026-12-22
    python -m helpers.dataset validate datasets/desk

The copy is made with SQLite's backup API (safe while the app is running), rows dated after
``--as-of`` are removed from every dated table (price history, reference snapshots, signal
captures, overlay observations; see ``helpers.dataset.AS_OF_COLUMNS``) and the result is
validated against the manifest schema. Provenance
defaults to ``bloomberg`` / ``internal-only``, which the validator refuses on a shared cloud
deployment until redistribution is approved (``--redistribution approved``).

Nothing is seeded by default: portfolios and parameters are user data and must be added
explicitly (``--seed-portfolios``, ``--seed-config``, ``--seed-etf``) after anonymisation.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import shutil
import sqlite3
import sys
import tempfile
from contextlib import closing

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_DIR)

from helpers import dataset as ds  # noqa: E402
from helpers import price_store  # noqa: E402


def _backup(src: str, dst: str) -> None:
    with closing(sqlite3.connect(f"file:{os.path.abspath(src)}?mode=ro", uri=True)) as s, \
            closing(sqlite3.connect(dst)) as d:
        s.backup(d)


def _trim(path: str, kind: str, as_of: str, start: str | None, schema=None) -> dict[str, int]:
    """Drop rows dated after ``as_of`` from every dated table (and history before ``start``)."""
    removed: dict[str, int] = {}
    with closing(sqlite3.connect(path)) as conn:
        if schema:
            schema(conn)
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table, col in ds.AS_OF_COLUMNS[kind].items():
            if table not in tables:
                continue
            n = conn.execute(f'DELETE FROM "{table}" WHERE substr("{col}", 1, 10) > ?', (as_of,)).rowcount
            if start and table in ("price_history", "obs"):
                n += conn.execute(f'DELETE FROM "{table}" WHERE "{col}" < ?', (start,)).rowcount
            removed[table] = n
        conn.commit()
        conn.execute("VACUUM")
    return removed


def _counts(path: str) -> dict[str, int]:
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {n: conn.execute(f'SELECT COUNT(*) FROM "{n}"').fetchone()[0] for n in names}


def _copy_files(pattern_dir: str, patterns: tuple[str, ...], dst: str) -> int:
    n = 0
    for pat in patterns:
        for f in glob.glob(os.path.join(pattern_dir, pat)):
            if os.path.isfile(f):
                os.makedirs(dst, exist_ok=True)
                shutil.copy2(f, dst)
                n += 1
    return n


def export(out: str, *, market_db: str, overlay_db: str | None, as_of: str, history_years: float | None,
           dataset_id: str, version: str | None, source: str, redistribution: str, license_text: str,
           seed_portfolios: str | None = None, seed_config: str | None = None, seed_etf: str | None = None,
           force: bool = False) -> dict:
    out = os.path.abspath(out)
    if os.path.exists(out) and not force:
        raise SystemExit(f"{out} exists; pass --force to replace it")
    start = None
    if history_years:
        start = (dt.date.fromisoformat(as_of) - dt.timedelta(days=int(365.25 * history_years))).isoformat()
    parent = os.path.dirname(out)
    os.makedirs(parent, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix=".exporting-", dir=parent)
    try:
        files = {"market_db": "market.db"}
        mdb = os.path.join(tmp, "market.db")
        _backup(market_db, mdb)
        dropped = _trim(mdb, "market_db", as_of, start, price_store._init_schema)
        print(f"market.db: removed outside [{start or 'start'}, {as_of}]: {dropped}")
        if overlay_db:
            odb = os.path.join(tmp, "overlay_market_data.db")
            _backup(overlay_db, odb)
            print(f"overlay_market_data.db: removed {_trim(odb, 'overlay_db', as_of, start)}")
            files["overlay_db"] = "overlay_market_data.db"

        counts = _counts(mdb)
        for table in ("reference_snapshot", "identifier_map", "bloomberg_peer_lists"):
            if not counts.get(table):
                print(f"WARNING: {table} is empty - run the app in live mode (EQUALIZER_RECORD_SNAPSHOTS on) "
                      "and load portfolios / market data / peers before exporting, or stored mode will "
                      "report missing data for those features.")

        seed = os.path.join(tmp, "seed")
        n = 0
        if seed_portfolios:
            n += _copy_files(seed_portfolios, ("*.xlsx", "*.xls", "*.csv"), os.path.join(seed, "uploads", "portfolios"))
        if seed_config:
            n += _copy_files(seed_config, ("equalizer_params.json", "overlays.json"), os.path.join(seed, "config"))
        if seed_etf:
            n += _copy_files(seed_etf, ("*.csv", "*.xlsx", "*.xlsm"), os.path.join(seed, "uploads", "etf"))
        if n:
            print(f"seed: {n} file(s)")

        manifest = ds.write_manifest(
            tmp, dataset_id=dataset_id, version=version or f"1+{as_of.replace('-', '')}", as_of=as_of,
            provenance={"source": source, "redistribution": redistribution, "license": license_text},
            files=files, seed="seed", description=f"Export of the live Equalizer cache as of {as_of}.")
        problems = ds.validate(tmp, cloud=False)
        if problems:
            raise ds.DatasetError(tmp, problems)
        if os.path.isdir(out):
            old = tempfile.mkdtemp(prefix=".replaced-", dir=parent)
            os.replace(out, os.path.join(old, "dataset"))
            shutil.rmtree(old, ignore_errors=True)
        os.replace(tmp, out)
        return manifest
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Export the live Bloomberg cache into a stored-mode dataset.")
    p.add_argument("--out", required=True, help="dataset folder to create (keep it out of Git)")
    p.add_argument("--market-db", default=price_store.DB_PATH)
    p.add_argument("--overlay-db", default=os.path.join(REPO_DIR, "db", "overlay_market_data.db"))
    p.add_argument("--no-overlay", action="store_true")
    p.add_argument("--as-of", default=None,
                   help="ISO date (default: today, the date live mode stamps on recorded snapshots); "
                        "rows dated later are dropped")
    p.add_argument("--history-years", type=float, default=None, help="drop history older than this")
    p.add_argument("--dataset-id", default="equalizer-desk")
    p.add_argument("--version", default=None)
    p.add_argument("--source", default="bloomberg", choices=ds.SOURCES)
    p.add_argument("--redistribution", default="internal-only", choices=ds.REDISTRIBUTION)
    p.add_argument("--license", default="Bloomberg Terminal data - internal use only")
    p.add_argument("--seed-portfolios", default=None, help="folder of (anonymised) portfolio files")
    p.add_argument("--seed-config", default=None, help="folder holding equalizer_params.json / overlays.json")
    p.add_argument("--seed-etf", default=None, help="folder holding ETF member files")
    p.add_argument("--force", action="store_true", help="replace an existing --out folder")
    a = p.parse_args(argv)
    as_of = a.as_of or dt.date.today().isoformat()
    dt.date.fromisoformat(as_of)
    overlay = None if a.no_overlay or not os.path.isfile(a.overlay_db) else a.overlay_db
    m = export(a.out, market_db=a.market_db, overlay_db=overlay, as_of=as_of, history_years=a.history_years,
               dataset_id=a.dataset_id, version=a.version, source=a.source, redistribution=a.redistribution,
               license_text=a.license, seed_portfolios=a.seed_portfolios, seed_config=a.seed_config,
               seed_etf=a.seed_etf, force=a.force)
    sizes = ", ".join(f"{k} {v['bytes'] / 1e6:.1f} MB" for k, v in m["files"].items())
    print(f"Exported {m['dataset_id']} {m['version']} as of {m['as_of']} to {a.out} ({sizes}); "
          f"provenance {m['provenance']['source']}/{m['provenance']['redistribution']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
