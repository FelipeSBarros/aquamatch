"""
ancillary.py
============
Ancillary data (ozone, water vapour, pressure) used by ACOLITE.

ACOLITE downloads them from NASA OceanData, which needs Earthdata
credentials. When the download fails it goes on with its default values and
exits 0, so the only evidence is in its log file.
"""

from __future__ import annotations

import logging
import netrc
import os
import re
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

import netCDF4

logger = logging.getLogger(__name__)

VALID_ON_FAILURE = {"warn", "error"}

_MIN_SIZE = 50 * 1024  # ACOLITE deletes smaller files
_NETCDF_LOCK = threading.Lock()  # HDF5 is not safe to use from several threads
_SENSING_START = re.compile(r"_(\d{8}T\d{6})_")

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

    Only the origin is returned; the values are neither returned nor logged.
    """
    return _earthdata_credentials(acolite_executable)[0]


def _earthdata_credentials(
    acolite_executable: "str | Path | None" = None,
) -> tuple[Optional[str], Optional[tuple[str, str]]]:
    """
    ``(origin, (user, password))``, or ``(None, None)``.

    Follows ACOLITE's own order: netrc file (``NETRC`` or ``~/.netrc``, machine
    ``earthdata``), environment (``EARTHDATA_u`` / ``EARTHDATA_p``, also from
    AquaMatch's ``.env``) and ACOLITE's ``config/`` (``config.txt`` wins over
    ``credentials.txt``).
    """
    netrc_path = Path(os.environ.get("NETRC") or Path.home() / ".netrc")
    try:
        entry = netrc.netrc(str(netrc_path)).authenticators("earthdata")
    except (OSError, netrc.NetrcParseError):
        entry = None
    if entry and entry[0] and entry[2]:
        return "netrc", (entry[0].strip('"'), entry[2].strip('"'))

    user, password = os.environ.get("EARTHDATA_u"), os.environ.get("EARTHDATA_p")
    if user and password:
        return "environment", (user, password)

    if acolite_executable:
        for folder in _config_dirs(acolite_executable):
            config = _read_config(folder / "credentials.txt")
            config.update(_read_config(folder / "config.txt"))
            user, password = config.get("EARTHDATA_u"), config.get("EARTHDATA_p")
            if user and password:
                return "ACOLITE config", (user, password)
    return None, None


def merra2_files(safe_list: "Iterable[str | Path]") -> list[str]:
    """
    MERRA-2 files needed by the scenes: unique names, sorted.

    ACOLITE interpolates between the hour of the acquisition and the next one.
    The SAFE name has the start of the datatake, and the scene can be acquired
    some minutes later, already in the next hour: three hours are listed.
    """
    names = set()
    for safe in safe_list:
        name = Path(safe).name
        match = _SENSING_START.search(name)
        try:
            start = datetime.strptime(match[1], "%Y%m%dT%H%M%S")
        except (TypeError, ValueError):
            logger.warning(f"No acquisition date in {name}: ancillary data not sought.")
            continue
        for h in range(3):
            names.add(f"GMAO_MERRA2.{start + timedelta(hours=h):%Y%m%dT%H}0000.MET.nc")
    return sorted(names)


def _config_dirs(acolite_executable: "str | Path") -> list[Path]:
    """Folders where the ``config/`` of the ACOLITE installation can be.

    ACOLITE is run by its resolved path, so that one goes first. In the
    compiled release it is in ``dist/acolite/``, below the root."""
    exe = Path(acolite_executable).expanduser()
    return [
        parent / "config"
        for start in (exe.resolve(), exe.absolute())
        for parent in list(start.parents)[:4]
    ]


def _read_config(path: Path) -> dict[str, str]:
    """``key=value`` file, read with ACOLITE's rules."""
    if not path.is_file():
        return {}
    config = {}
    for line in path.read_text(errors="replace").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and key.strip()[0] not in "#;%":
            config[key.strip()] = value.strip()
    return config


def find_met_dir(acolite_executable: "str | Path | None") -> Optional[Path]:
    """Folder where ACOLITE keeps its ancillary data (``met_dir`` in its
    ``config/config.txt``), or ``None`` when it cannot be known."""
    if not acolite_executable:
        return None
    for folder in _config_dirs(acolite_executable):
        if (folder / "config.txt").is_file():
            met_dir = _read_config(folder / "config.txt").get("met_dir")
            if not met_dir:
                return None
            return Path(met_dir.replace("$ACDIR", str(folder.parent))).absolute()
    return None


def _merra2_path(met_dir: Path, name: str) -> Path:
    """Where ACOLITE looks for the file: ``{met_dir}/{YYYY}/{DDD}/{name}``."""
    return met_dir / f"{datetime.strptime(name.split('.')[1], '%Y%m%dT%H%M%S'):%Y/%j}" / name


def _is_valid(path: Path) -> bool:
    """True for a complete NetCDF file: neither truncated nor a login page.
    ACOLITE accepts any file with the right name."""
    if not path.is_file() or path.stat().st_size < _MIN_SIZE:
        return False
    try:
        with _NETCDF_LOCK, netCDF4.Dataset(path):
            return True
    except (OSError, RuntimeError):
        return False


def _missing_merra2(names: Iterable[str], met_dir: Path) -> list[str]:
    """The files that are not in ``met_dir``, or are there but not valid."""
    return [n for n in names if not _is_valid(_merra2_path(met_dir, n))]
