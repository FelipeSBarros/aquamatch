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
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

import netCDF4
import requests

logger = logging.getLogger(__name__)

VALID_ON_FAILURE = {"warn", "error"}

_OCEANDATA_URL = "https://oceandata.sci.gsfc.nasa.gov/getfile/"
_LOGIN_HOST = "urs.earthdata.nasa.gov"
_TIMEOUT = 90  # seconds
_ATTEMPTS = 3
_REJECTED = (
    "Earthdata rejected the login: check the credentials, and that the OceanData "
    "application is authorized in your Earthdata profile"
)
_TEMPORARY = ("network error", "server error")  # start of these reasons
_MAX_IN_A_ROW = 3  # files that fail so, one after another, before giving up
_NOT_ANSWERING = "not tried: the server is not answering, run again later"
_MIN_SIZE = 50 * 1024  # ACOLITE deletes smaller files
_NETCDF_LOCK = threading.Lock()  # HDF5 is not safe to use from several threads
_SENSING_START = re.compile(r"_MSIL\d[AC]_(\d{8}T\d{6})_")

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


def merra2_on_disk(
    safe_list: "Iterable[str | Path]", acolite_executable: "str | Path | None"
) -> bool:
    """True when every MERRA-2 file of the scenes is known, valid and already
    in the data folder of ACOLITE."""
    names = merra2_files(safe_list)
    met_dir = find_met_dir(acolite_executable)
    return bool(names) and met_dir is not None and not _missing_merra2(names, met_dir)


class _EarthdataSession(requests.Session):
    """Gives the credentials to Earthdata Login over HTTPS and to no one else,
    whatever the redirects and the netrc file say."""

    def __init__(self, credentials: tuple[str, str]):
        super().__init__()
        self._credentials = tuple(c.encode() for c in credentials)

    def rebuild_auth(self, prepared_request, response):
        prepared_request.headers.pop("Authorization", None)
        url = urlparse(prepared_request.url)
        if (url.scheme, url.hostname, url.port or 443) == ("https", _LOGIN_HOST, 443):
            prepared_request.prepare_auth(self._credentials)


def _fetch(name: str, path: Path, credentials: tuple[str, str]) -> Optional[str]:
    """Download a file to ``path``. Returns ``None``, or why it failed.

    The reasons never include the URL or the message of ``requests``: during
    the login they carry temporary codes."""
    reason = None
    for attempt in range(_ATTEMPTS):
        if attempt:
            time.sleep(2**attempt)
        try:
            with _EarthdataSession(credentials) as session:
                # An explicit auth that does nothing: without it requests would
                # look for the host in the netrc file.
                r = session.get(
                    _OCEANDATA_URL + name, auth=lambda r: r, timeout=_TIMEOUT
                )
        except (
            requests.ConnectionError,
            requests.Timeout,
            requests.exceptions.ChunkedEncodingError,
        ) as exc:
            reason = f"network error ({type(exc).__name__})"
            continue
        except requests.RequestException as exc:
            return f"request failed ({type(exc).__name__})"
        if r.status_code == 429 or r.status_code >= 500:
            reason = f"server error (HTTP {r.status_code})"
            continue
        if r.status_code in (401, 403):
            return _REJECTED
        if r.status_code == 404:
            return (
                "not on the server (HTTP 404), expected for recent dates: "
                "MERRA-2 is published with a delay"
            )
        if not r.ok:
            return f"HTTP {r.status_code}"
        return _store(r.content, path)
    return reason


def _store(content: bytes, path: Path) -> Optional[str]:
    """Write a downloaded file. ``path`` never holds a partial or invalid file."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            temporary.write_bytes(content)
            if not _is_valid(temporary):
                return (
                    "the answer is not a valid NetCDF file (a login page?): check "
                    "the credentials, and that the OceanData application is "
                    "authorized in your Earthdata profile"
                )
            if not _is_valid(path):
                os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    except OSError as exc:
        return f"cannot write in {path.parent} ({type(exc).__name__})"
    return None


def download_merra2(
    safe_list: "Iterable[str | Path]",
    acolite_executable: "str | Path | None",
    max_workers: int = 4,
) -> dict:
    """
    Download the MERRA-2 files the scenes need to the data folder of ACOLITE,
    where it looks for them before trying to download them itself.

    Valid files already there are kept, and with all of them on disk neither
    the network nor the credentials are used. A file that cannot be obtained
    is reported, never raised; the rest are not tried when Earthdata rejects
    the login or the server stops answering. That a file is on disk does not prove ACOLITE
    used it: see :func:`parse_ancillary`.

    Returns
    -------
    dict
        ``met_dir`` (``None`` when the ACOLITE folder is not found); the counts
        ``n_files``, ``existing`` and ``downloaded``; and ``failed``, the
        reason for each file not obtained.
    """
    names = merra2_files(safe_list)
    met_dir = find_met_dir(acolite_executable)
    missing = names if met_dir is None else _missing_merra2(names, met_dir)
    credentials = _earthdata_credentials(acolite_executable)[1] if missing else None

    if met_dir is None:
        reasons = ["the data folder of ACOLITE was not found"] * len(missing)
    elif missing and credentials is None:
        reasons = ["no Earthdata credentials"] * len(missing)
    else:
        lock = threading.Lock()
        stop = None  # why the files still waiting are not tried
        in_a_row = 0

        def fetch(name: str) -> Optional[str]:
            nonlocal stop, in_a_row
            if stop:
                return stop
            reason = _fetch(name, _merra2_path(met_dir, name), credentials)
            with lock:
                temporary = reason is not None and reason.startswith(_TEMPORARY)
                in_a_row = in_a_row + 1 if temporary else 0
                if reason == _REJECTED:
                    stop = _REJECTED
                elif in_a_row >= _MAX_IN_A_ROW:
                    stop = stop or _NOT_ANSWERING
            return reason

        if missing:
            logger.info(f"Downloading {len(missing)} MERRA-2 file(s) to {met_dir}")
        with ThreadPoolExecutor(max_workers) as pool:
            reasons = list(pool.map(fetch, missing))

    failed = {name: reason for name, reason in zip(missing, reasons) if reason}
    result = {
        "met_dir": met_dir,
        "n_files": len(names),
        "existing": len(names) - len(missing),
        "downloaded": len(missing) - len(failed),
        "failed": failed,
    }
    logger.info(
        f"MERRA-2 ancillary files: {result['n_files']} needed, "
        f"{result['existing']} on disk, {result['downloaded']} downloaded, "
        f"{len(failed)} not obtained."
    )
    for reason in dict.fromkeys(failed.values()):
        files = [name for name, r in failed.items() if r == reason]
        logger.warning(f"Not obtained, {reason}: {', '.join(files)}")
    return result
