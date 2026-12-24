"""User-owned data: portfolio uploads and configuration import/export.

Writes go through the same path resolvers as the rest of the app, so in stored
mode they land in the session workspace (see ``runtime``) and in live mode in
the repository folders.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import tempfile

from . import PortfolioHelpers as ph
from . import overlays as ov
from . import params as P
from .put_spread_overlay import config as overlay_config

BUNDLE_FORMAT = "equalizer-config"
BUNDLE_VERSION = 1
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_FILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.\-]{0,95}\.(xlsx|csv)$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Portfolio files
# ---------------------------------------------------------------------------

def _parse_portfolio(fp: str, name: str):
    if name.lower().endswith(".xlsx"):
        return ph.read_bank_portfolio_xlsx(fp)
    return ph._read_portfolio_csv(fp)


def save_portfolio_upload(filename: str, data: bytes, directory: str | None = None) -> tuple[str, int]:
    """Validate and store an uploaded portfolio file; returns (stored name, equity rows).

    The file must parse with the same reader the app uses, so a broken upload is
    rejected instead of silently contributing no positions.
    """
    name = os.path.basename(filename or "").strip()
    if not _FILE_RE.match(name):
        raise ValueError("Use an .xlsx or .csv file name of letters, digits, space, '_', '-' or '.' "
                         "(e.g. 0044733_03.12.2026.xlsx).")
    if not data:
        raise ValueError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"The file exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    directory = directory or ph.default_portfolios_dir()
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=os.path.splitext(name)[1] + ".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        try:
            frame = _parse_portfolio(tmp, name)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            raise ValueError(f"Cannot read {name}: {exc}") from exc
        os.replace(tmp, os.path.join(directory, name))
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return name, len(frame)


def delete_portfolio(filename: str, directory: str | None = None) -> None:
    directory = directory or ph.default_portfolios_dir()
    if filename not in ph.list_portfolio_files(directory):
        raise ValueError(f"Unknown portfolio file: {filename}")
    os.remove(os.path.join(directory, filename))


# ---------------------------------------------------------------------------
# Configuration bundle (parameters + overlay book + named overlay configs)
# ---------------------------------------------------------------------------

def export_bundle(values: dict | None = None, overlay_df=None) -> bytes:
    """Serialise the user's configuration; defaults to what is saved."""
    configs = {}
    for name in overlay_config.list_named_configs():
        try:
            configs[name] = overlay_config.load_named_config(name).to_dict()
        except (OSError, ValueError) as exc:
            print(f"user_data: skipping overlay config {name!r}: {exc}")
    bundle = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "exported_at": dt.datetime.now().isoformat(timespec="seconds"),
        "params": P.to_saved(values if values is not None else P.load()),
        "overlays": ov.to_records(overlay_df if overlay_df is not None else ov.load()),
        "overlay_configs": configs,
    }
    return json.dumps(bundle, indent=2, ensure_ascii=False, default=str).encode("utf-8")


def parse_bundle(data: bytes | str) -> dict:
    """Validate a bundle without applying it. Returns normalised parts; raises ValueError."""
    try:
        raw = json.loads(data)
    except ValueError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(raw, dict) or raw.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"Not an Equalizer configuration bundle (format must be {BUNDLE_FORMAT!r}).")
    if raw.get("version") != BUNDLE_VERSION:
        raise ValueError(f"Unsupported bundle version {raw.get('version')!r}; expected {BUNDLE_VERSION}.")
    out = {"params": None, "overlays": None, "overlay_configs": {}, "params_reset": []}
    if raw.get("params") is not None:
        if not isinstance(raw["params"], dict):
            raise ValueError("'params' must be an object.")
        out["params"] = P.from_saved(raw["params"], out["params_reset"])
    if raw.get("overlays") is not None:
        out["overlays"] = ov.from_records(raw["overlays"])
    configs = raw.get("overlay_configs") or {}
    if not isinstance(configs, dict):
        raise ValueError("'overlay_configs' must be an object of name -> configuration.")
    errors = []
    for name, cfg in configs.items():
        try:
            overlay_config._config_path(name, os.curdir)  # name validation only
            out["overlay_configs"][name] = overlay_config.StrategyConfig.from_dict(cfg).validated()
        except (ValueError, TypeError) as exc:
            errors.append(f"{name}: {exc}")
    if errors:
        raise ValueError("Invalid overlay configurations: " + "; ".join(errors))
    return out


def apply_bundle(parsed: dict) -> list[str]:
    """Persist a parsed bundle; returns a short description of what was written."""
    done = []
    if parsed["params"] is not None:
        P.save(parsed["params"])
        done.append("parameters")
    if parsed["overlays"] is not None:
        ov.save(parsed["overlays"])
        done.append(f"overlay book ({len(parsed['overlays'])} rows)")
    for name, cfg in parsed["overlay_configs"].items():
        overlay_config.save_named_config(cfg, name)
    if parsed["overlay_configs"]:
        done.append(f"{len(parsed['overlay_configs'])} overlay configuration(s)")
    return done
