"""
scenes.py
=========
Local, network-free helpers for Sentinel-2 scenes: tile code, SCL path and
integrity of the downloaded ``.SAFE`` folders.

Single implementation shared by ``sentinel_data`` (which opens network
clients when imported) and ``utils``.
"""

from __future__ import annotations

import hashlib
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Subdirectory name used for all SCL GeoTIFF files under the download root.
SCL_SUBDIR = "scl"


def _tile_from_scene_id(scene_id: str) -> str | None:
    """
    Extract the 5-character MGRS tile code from a Sentinel-2 scene ID or href.

    Two formats are supported:

    Pattern 1 — ``_T21HUD_`` style, used in L1C/L2A product IDs and SAFE paths:
        ``S2A_MSIL1C_20170713T135111_N0500_R024_T21HUD_20230919T094731``

    Pattern 2 — ``/21/H/UD/`` style, used in EarthSearch S3 asset hrefs:
        ``https://sentinel-cogs.s3.us-west-2.amazonaws.com/.../21/H/UD/2020/5/.../SCL.tif``

    Returns the 5-character tile string (e.g. ``'21HUD'``), or ``None``
    if no match is found.
    """
    # Pattern 1: _T21HUD_ style (scene IDs, SAFE paths)
    match = re.search(r"_T([0-9]{2}[A-Z]{3})(?:_|\.SAFE|$)", scene_id)
    if match:
        return match.group(1)

    # Pattern 2: /21/H/UD/ style (EarthSearch S3 hrefs)
    match = re.search(r"/(\d{2})/([A-Z])/([A-Z]{2})/", scene_id)
    if match:
        return match.group(1) + match.group(2) + match.group(3)

    return None


def get_scl_path(product_id: str, output_dir: Path) -> Path:
    """
    Expected local path of the SCL file of a product (it may not exist yet).

    Args:
        product_id: product identifier (with or without .SAFE extension)
        output_dir: root download directory
    """
    product_core_id = product_id.split(".")[0]
    return Path(output_dir) / SCL_SUBDIR / f"{product_core_id}_SCL.tif"


def _checksum_matches(path: Path, name: str, expected: str) -> bool:
    """Compare a file with a manifest checksum (``SHA3-256``, ``MD5``...)."""
    try:
        digest = hashlib.new(name.lower().replace("-", "_"))
    except ValueError:
        logger.warning(f"Unknown checksum '{name}' in manifest — not verified.")
        return True
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower() == expected.strip().lower()


def safe_issue(safe_path: Path, verify_checksum: bool = False) -> Optional[str]:
    """
    Reason why a ``.SAFE`` product cannot be used, or ``None`` if complete.

    * ``"missing"`` — nothing on disk.
    * ``"empty"`` — an empty folder, or a file instead of a folder.
    * ``"incomplete"`` — no readable ``manifest.safe``, or a file listed in
      it is absent or does not have the declared size (nor, with
      ``verify_checksum=True``, the declared checksum; this reads every file).
    """
    safe_path = Path(safe_path)
    if not safe_path.exists():
        return "missing"
    if not safe_path.is_dir() or not any(safe_path.iterdir()):
        return "empty"

    try:
        root = ET.parse(safe_path / "manifest.safe").getroot()
    except (OSError, ET.ParseError):
        return "incomplete"

    n_listed = 0
    for stream in root.iter("byteStream"):
        location = stream.find("fileLocation")
        if location is None or not location.get("href"):
            continue
        n_listed += 1
        path = safe_path / location.get("href")
        if not path.is_file():
            logger.debug(f"{safe_path.name}: missing {path}")
            return "incomplete"
        size = stream.get("size")
        if size is not None and path.stat().st_size != int(size):
            logger.debug(f"{safe_path.name}: wrong size {path}")
            return "incomplete"
        checksum = stream.find("checksum")
        if verify_checksum and checksum is not None and checksum.text:
            if not _checksum_matches(
                path, checksum.get("checksumName", ""), checksum.text
            ):
                logger.debug(f"{safe_path.name}: wrong checksum {path}")
                return "incomplete"
    return None if n_listed else "incomplete"


def get_download_status(
    product_id: str,
    output_dir: Path,
    download_scl: bool,
    verify_checksum: bool = False,
) -> dict:
    """
    Local download status of a scene (SAFE folder and, if required, SCL).

    SAFE folders are nested under the full S3 key prefix (e.g.
    ``Sentinel-2/MSI/{L1C|L1C_N0500}/{YYYY}/{MM}/{DD}/{scene}.SAFE``) and the
    baseline segment is not derivable from the catalog href, so they are
    searched by name.

    Returns
    -------
    dict
        ``safe_exists`` (bool, True only for a complete product),
        ``safe_issue`` (``None``, or the reason given by :func:`safe_issue`),
        ``scl_exists`` (bool, or ``None`` if ``download_scl=False``) and
        ``all_downloaded`` (bool).
    """
    product_core_id = product_id.split(".")[0]
    issue: Optional[str] = "missing"
    for match in sorted(Path(output_dir).rglob(f"{product_core_id}.SAFE")):
        issue = safe_issue(match, verify_checksum)
        if issue is None:
            break
    safe_exists = issue is None

    scl_exists = get_scl_path(product_id, output_dir).exists() if download_scl else None

    return {
        "safe_exists": safe_exists,
        "safe_issue": issue,
        "scl_exists": scl_exists,
        "all_downloaded": safe_exists and (scl_exists or not download_scl),
    }
