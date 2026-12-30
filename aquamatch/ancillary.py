"""
ancillary.py
============
Ancillary data (ozone, water vapour, pressure) used by ACOLITE.

ACOLITE downloads them from NASA OceanData, which needs Earthdata
credentials. When the download fails it goes on with its default values and
exits 0, so the only evidence is in its log file.
"""

from __future__ import annotations

import netrc
import os
import re
from pathlib import Path
from typing import Optional

VALID_ON_FAILURE = {"warn", "error"}

_VALUES = re.compile(r"\b(default|current) uoz: (\S+) uwv: (\S+) pressure: (\S+)")
_FAILED = re.compile(r"Downloading file (\S+) failed")
_FILE = re.compile(r"(?:Finished downloading file|\bFile) (\S+)")
_NOT_FOUND = re.compile(r"No (?:ozone file|NCEP files) found")


def parse_ancillary(
    log_file: "str | Path | None", requested: bool = True
) -> dict:
    """
    Ancillary values ACOLITE used for a scene, read from its log file.

    Returns
    -------
    dict
        ``uoz`` (cm-atm), ``uwv`` (g/cm²) and ``pressure`` (hPa), ``None``
        when not logged; ``source``, the dataset(s) read (e.g.
        ``GMAO_MERRA2``); and ``status``:

        * ``"ok"`` — values of the scene date.
        * ``"partial"`` — some values are of the date and some are defaults.
        * ``"default"`` — requested but not obtained: ACOLITE defaults.
        * ``"not_requested"`` — ``ancillary_data`` is false.
        * ``"unknown"`` — no log, or nothing about ancillary data in it.
    """
    result = {
        "status": "unknown" if requested else "not_requested",
        "source": "",
        "uoz": None,
        "uwv": None,
        "pressure": None,
    }
    if log_file is None or not Path(log_file).is_file():
        return result
    text = Path(log_file).read_text(errors="replace")

    values = {m[0]: tuple(float(v) for v in m[1:]) for m in _VALUES.findall(text)}
    current = values.get("current")
    if current:
        result.update(zip(("uoz", "uwv", "pressure"), current))
    if not requested:
        return result

    failed = set(_FAILED.findall(text))
    if current is None:
        if failed or _NOT_FOUND.search(text):
            result["status"] = "default"
        return result

    # Judged by the values: ACOLITE may log "Finished downloading" for a file
    # it did not get (no credentials).
    if current == values.get("default"):
        result["status"] = "default"
        return result
    result["status"] = "partial" if _NOT_FOUND.search(text) else "ok"
    files = [f for f in _FILE.findall(text) if f not in failed]
    result["source"] = ";".join(dict.fromkeys(f.split(".")[0] for f in files))
    return result


def latest_log(output_dir: "str | Path") -> Optional[Path]:
    """Log of the last ACOLITE run in a scene folder.

    ACOLITE 2026 writes ``acolite_run_<ts>_log_file.txt``; older versions,
    ``acolite_run_<ts>.log``."""
    output_dir = Path(output_dir)
    logs = sorted(
        [
            *output_dir.glob("acolite_run_*_log_file.txt"),
            *output_dir.glob("acolite_run_*.log"),
        ],
        key=lambda p: p.name,
    )
    return logs[-1] if logs else None


def find_earthdata_credentials(
    acolite_executable: "str | Path | None" = None,
) -> Optional[str]:
    """
    Where ACOLITE will find Earthdata credentials, or ``None``.

    Follows ACOLITE's own order: netrc file (``NETRC`` or ``~/.netrc``, machine
    ``earthdata``), environment (``EARTHDATA_u`` / ``EARTHDATA_p``, also from
    AquaMatch's ``.env``) and ACOLITE's ``config/credentials.txt``. Only their
    presence is checked; the values are neither returned nor logged.
    """
    netrc_path = Path(os.environ.get("NETRC") or Path.home() / ".netrc")
    try:
        if netrc.netrc(str(netrc_path)).authenticators("earthdata"):
            return "netrc"
    except (OSError, netrc.NetrcParseError):
        pass

    if os.environ.get("EARTHDATA_u") and os.environ.get("EARTHDATA_p"):
        return "environment"

    if acolite_executable:
        exe = Path(acolite_executable).expanduser().resolve()
        for parent in list(exe.parents)[:4]:
            found = set()
            for name in ("credentials.txt", "config.txt"):
                path = parent / "config" / name
                if path.is_file():
                    for line in path.read_text(errors="replace").splitlines():
                        key, _, value = line.partition("=")
                        if value.strip():
                            found.add(key.strip())
            if {"EARTHDATA_u", "EARTHDATA_p"} <= found:
                return "ACOLITE config"
    return None
