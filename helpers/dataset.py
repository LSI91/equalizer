"""Versioned, independently replaceable market datasets for stored mode.

Layout of a dataset folder::

    manifest.json                 schema_version, id/version, as_of, provenance, files, coverage
    market.db                     price_store schema (histories, reference snapshot, ISIN map, peers)
    overlay_market_data.db        optional put spread overlay cache (MarketDataCache schema)
    seed/                         optional initial per-session files (same layout as the repo:
                                  config/*.json, uploads/portfolios/*.xlsx, uploads/etf/*)

Datasets are never committed to Git (``/datasets/`` is ignored). Build one with
``tools/build_demo_dataset.py`` (synthetic) or ``tools/export_dataset.py``
(from a live Bloomberg store, internal use only), then validate it with
``python -m helpers.dataset validate <folder>``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import threading
import urllib.request
import zipfile
from contextlib import closing
from dataclasses import dataclass, field

SCHEMA_VERSION = 1
MANIFEST = "manifest.json"
SOURCES = ("synthetic", "public", "bloomberg")
REDISTRIBUTION = ("unrestricted", "approved", "internal-only")
FILE_KINDS = {"market_db": True, "overlay_db": False}  # kind -> required

# Dated tables that must not hold anything after the manifest as-of date (point-in-time datasets).
# Only tables present in the file are checked; dates are compared on their ISO day prefix.
AS_OF_COLUMNS = {
    "market_db": {"price_history": "date", "reference_snapshot": "as_of", "daily_signal_snapshots": "day"},
    "overlay_db": {"obs": "date"},
}

REQUIRED_SCHEMA = {
    "market_db": {
        "price_history": {"identifier", "bbg_ticker", "field", "date", "value", "fetched_at"},
        "fetch_coverage": {"identifier", "field", "start"},
        "reference_snapshot": {"identifier", "field", "value", "as_of", "fetched_at"},
        "identifier_map": {"identifier", "ticker", "updated_at"},
        "bloomberg_peer_lists": {"ticker", "peers_json", "fetched_at"},
    },
    "overlay_db": {
        "series_meta": {"series_key", "security", "field", "overrides_json"},
        "obs": {"series_key", "date", "value"},
        "coverage": {"series_key", "start", "end"},
        "fetch_log": {"series_key", "status"},
    },
}


class DatasetError(ValueError):
    def __init__(self, root: str, errors: list[str]):
        self.root, self.errors = root, errors
        super().__init__(f"Invalid dataset at {root}:\n- " + "\n- ".join(errors))


@dataclass(frozen=True)
class Dataset:
    root: str
    manifest: dict = field(repr=False)

    @property
    def as_of(self) -> str:
        return self.manifest["as_of"]

    @property
    def label(self) -> str:
        m = self.manifest
        return f"{m['dataset_id']} {m['version']}"

    @property
    def provenance(self) -> dict:
        return self.manifest["provenance"]

    def path(self, kind: str, required: bool = True) -> str | None:
        entry = self.manifest["files"].get(kind)
        if entry is None:
            if required:
                raise DatasetError(self.root, [f"dataset has no '{kind}' file"])
            return None
        return os.path.join(self.root, entry["path"])

    def seed_dir(self) -> str | None:
        rel = self.manifest.get("seed")
        return os.path.join(self.root, rel) if rel else None


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _connect_ro(path: str):
    return closing(sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True))


def _tables(path: str) -> dict[str, set[str]]:
    with _connect_ro(path) as conn:
        names = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {n: {r[1] for r in conn.execute(f'PRAGMA table_info("{n}")')} for n in names}


def _safe_rel(root: str, rel: str) -> str | None:
    if not isinstance(rel, str) or not rel or os.path.isabs(rel):
        return None
    full = os.path.abspath(os.path.join(root, rel))
    return full if os.path.commonpath([full, os.path.abspath(root)]) == os.path.abspath(root) else None


def validate(root: str, *, verify_checksums: bool = True, cloud: bool | None = None) -> list[str]:
    """Return a list of problems (empty when the dataset is usable)."""
    errors: list[str] = []
    mpath = os.path.join(root, MANIFEST)
    try:
        with open(mpath, encoding="utf-8") as fh:
            m = json.load(fh)
    except FileNotFoundError:
        return [f"{MANIFEST} not found in {root}"]
    except (OSError, ValueError) as exc:
        return [f"{MANIFEST} unreadable: {exc}"]
    if not isinstance(m, dict):
        return [f"{MANIFEST} must be a JSON object"]

    if m.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version {m.get('schema_version')!r} unsupported (expected {SCHEMA_VERSION})")
    for key in ("dataset_id", "version", "as_of", "provenance", "files"):
        if not m.get(key):
            errors.append(f"missing '{key}'")
    if errors:
        return errors

    try:
        as_of = dt.date.fromisoformat(str(m["as_of"]))
    except ValueError:
        return errors + [f"as_of {m['as_of']!r} is not an ISO date"]

    prov = m["provenance"]
    if not isinstance(prov, dict):
        return errors + ["provenance must be an object"]
    source, redistribution = prov.get("source"), prov.get("redistribution")
    if source not in SOURCES:
        errors.append(f"provenance.source must be one of {SOURCES}")
    if redistribution not in REDISTRIBUTION:
        errors.append(f"provenance.redistribution must be one of {REDISTRIBUTION}")
    if not prov.get("license"):
        errors.append("provenance.license is required")
    if cloud is None:
        from . import runtime

        cloud = runtime.is_cloud()
    if cloud and (redistribution == "internal-only" or (source == "bloomberg" and redistribution != "approved")):
        errors.append("dataset is not cleared for redistribution: Bloomberg-sourced or internal-only data "
                      "cannot be served from a shared cloud deployment (provenance.redistribution)")

    files = m["files"]
    if not isinstance(files, dict):
        return errors + ["files must be an object"]
    for kind in files:
        if kind not in FILE_KINDS:
            errors.append(f"unknown file kind '{kind}'")
    for kind, required in FILE_KINDS.items():
        entry = files.get(kind)
        if entry is None:
            if required:
                errors.append(f"files.{kind} is required")
            continue
        full = _safe_rel(root, entry.get("path") if isinstance(entry, dict) else None)
        if full is None:
            errors.append(f"files.{kind}.path must be a relative path inside the dataset")
            continue
        if not os.path.isfile(full):
            errors.append(f"files.{kind}: {entry['path']} not found")
            continue
        if entry.get("bytes") is not None and os.path.getsize(full) != entry["bytes"]:
            errors.append(f"files.{kind}: size {os.path.getsize(full)} != manifest {entry['bytes']}")
            continue
        if verify_checksums and entry.get("sha256") != sha256_file(full):
            errors.append(f"files.{kind}: sha256 mismatch (file replaced without updating the manifest)")
            continue
        try:
            tables = _tables(full)
        except sqlite3.Error as exc:
            errors.append(f"files.{kind}: not a readable SQLite database ({exc})")
            continue
        for table, cols in REQUIRED_SCHEMA[kind].items():
            if table not in tables:
                errors.append(f"files.{kind}: table '{table}' missing")
            elif not cols <= tables[table]:
                errors.append(f"files.{kind}: table '{table}' lacks columns {sorted(cols - tables[table])}")
        cutoff = {t: c for t, c in AS_OF_COLUMNS[kind].items() if t in tables and c in tables[t]}
        if cutoff:
            with _connect_ro(full) as conn:
                for table, col in cutoff.items():
                    last = conn.execute(f'SELECT MAX(substr("{col}", 1, 10)) FROM "{table}"').fetchone()[0]
                    if last and last > as_of.isoformat():
                        errors.append(f"files.{kind}: {table} has rows after as_of ({table}.{col} {last} > {as_of})")

    seed = m.get("seed")
    if seed and (_safe_rel(root, seed) is None or not os.path.isdir(os.path.join(root, seed))):
        errors.append(f"seed folder {seed!r} not found")
    return errors


_cache: dict[tuple, Dataset] = {}
_cache_lock = threading.Lock()


def _fingerprint(root: str) -> tuple:
    out = [root]
    for name in sorted(os.listdir(root)) if os.path.isdir(root) else []:
        full = os.path.join(root, name)
        if os.path.isfile(full):
            s = os.stat(full)
            out.append((name, s.st_size, s.st_mtime_ns))
    return tuple(out)


def load(root: str) -> Dataset:
    """Validated dataset; validation (incl. checksums) runs once per file-set fingerprint."""
    root = os.path.abspath(root)
    key = _fingerprint(root)
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            return hit
        errors = validate(root)
        if errors:
            raise DatasetError(root, errors)
        with open(os.path.join(root, MANIFEST), encoding="utf-8") as fh:
            ds = Dataset(root, json.load(fh))
        _cache.clear()
        _cache[key] = ds
        return ds


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def coverage(market_db: str, overlay_db: str | None = None) -> dict:
    out: dict = {}
    with _connect_ro(market_db) as conn:
        out["price_history"] = {
            f: {"identifiers": n, "first": a, "last": b, "observations": k}
            for f, n, a, b, k in conn.execute(
                "SELECT field, COUNT(DISTINCT identifier), MIN(date), MAX(date), COUNT(*) "
                "FROM price_history GROUP BY field ORDER BY field")
        }
        n_ids, n_fields = conn.execute(
            "SELECT COUNT(DISTINCT identifier), COUNT(DISTINCT field) FROM reference_snapshot").fetchone()
        out["reference_snapshot"] = {"identifiers": n_ids, "fields": n_fields}
        out["identifier_map"] = conn.execute("SELECT COUNT(*) FROM identifier_map").fetchone()[0]
        out["peer_lists"] = conn.execute("SELECT COUNT(*) FROM bloomberg_peer_lists").fetchone()[0]
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "daily_signal_snapshots" in tables:
            out["daily_signal_snapshots"] = conn.execute("SELECT COUNT(*) FROM daily_signal_snapshots").fetchone()[0]
    if overlay_db:
        with _connect_ro(overlay_db) as conn:
            n, a, b = conn.execute("SELECT COUNT(DISTINCT series_key), MIN(date), MAX(date) FROM obs").fetchone()
            out["overlay"] = {"series": n, "first": a, "last": b}
    return out


def write_manifest(root: str, *, dataset_id: str, version: str, as_of: str, provenance: dict,
                   files: dict[str, str], seed: str | None = "seed", description: str = "") -> dict:
    """Hash the files, compute coverage and write ``manifest.json``; returns the manifest."""
    entries = {}
    for kind, rel in files.items():
        full = os.path.join(root, rel)
        entries[kind] = {"path": rel, "sha256": sha256_file(full), "bytes": os.path.getsize(full)}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": dataset_id,
        "version": version,
        "as_of": as_of,
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "description": description,
        "provenance": provenance,
        "files": entries,
        "seed": seed if seed and os.path.isdir(os.path.join(root, seed)) else None,
        "coverage": coverage(os.path.join(root, files["market_db"]),
                             os.path.join(root, files["overlay_db"]) if "overlay_db" in files else None),
    }
    with open(os.path.join(root, MANIFEST), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    return manifest


# ---------------------------------------------------------------------------
# Optional remote provisioning (explicitly configured; never a data fallback)
# ---------------------------------------------------------------------------

_download_lock = threading.Lock()


def ensure_downloaded(url: str, sha256: str, cache_root: str | None = None) -> str:
    """Download and unpack a dataset zip once per checksum; returns the dataset folder."""
    sha256 = (sha256 or "").strip().lower()
    if len(sha256) != 64:
        raise DatasetError(url, ["EQUALIZER_DATASET_SHA256 (64 hex chars) is required with EQUALIZER_DATASET_URL"])
    cache_root = cache_root or os.path.join(tempfile.gettempdir(), "equalizer-datasets")
    target = os.path.join(cache_root, sha256[:16])
    if os.path.isfile(os.path.join(target, MANIFEST)):
        return target
    with _download_lock:
        if os.path.isfile(os.path.join(target, MANIFEST)):
            return target
        os.makedirs(cache_root, exist_ok=True)
        fd, tmp_zip = tempfile.mkstemp(suffix=".zip", dir=cache_root)
        os.close(fd)
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp_zip, "wb") as out:
                shutil.copyfileobj(resp, out)
            if sha256_file(tmp_zip) != sha256:
                raise DatasetError(url, ["downloaded dataset checksum does not match EQUALIZER_DATASET_SHA256"])
            staging = tempfile.mkdtemp(dir=cache_root)
            with zipfile.ZipFile(tmp_zip) as zf:
                for name in zf.namelist():
                    if _safe_rel(staging, name) is None:
                        raise DatasetError(url, [f"unsafe path in archive: {name}"])
                zf.extractall(staging)
            inner = staging
            if not os.path.isfile(os.path.join(inner, MANIFEST)):
                subdirs = [d for d in os.listdir(staging) if os.path.isdir(os.path.join(staging, d))]
                if len(subdirs) == 1:
                    inner = os.path.join(staging, subdirs[0])
            shutil.rmtree(target, ignore_errors=True)
            shutil.move(inner, target)
            shutil.rmtree(staging, ignore_errors=True)
        finally:
            if os.path.exists(tmp_zip):
                os.remove(tmp_zip)
    return target


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Validate or describe an Equalizer dataset.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="check manifest, checksums and schema")
    v.add_argument("root")
    v.add_argument("--cloud", action="store_true",
                   help="apply the cloud redistribution rule (default: auto-detected / EQUALIZER_CLOUD)")
    d = sub.add_parser("describe", help="print manifest and coverage")
    d.add_argument("root")
    args = parser.parse_args(argv)
    if args.cmd == "validate":
        errors = validate(args.root, cloud=True if args.cloud else None)
        print("OK" if not errors else "\n".join(f"ERROR: {e}" for e in errors))
        return 1 if errors else 0
    with open(os.path.join(args.root, MANIFEST), encoding="utf-8") as fh:
        print(json.dumps(json.load(fh), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
