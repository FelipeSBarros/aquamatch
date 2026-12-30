"""
l2w_products.py
===============
Validation of ACOLITE L2W product names (``l2w_parameters``).

ACOLITE silently skips L2W parameters it does not know: the scene is
processed, the log says ``Parameter chl_re not computed`` and the product is
simply missing from the ``*_L2W.nc``. This module checks every requested name
*before* running ACOLITE, against the ``config/parameter_labels.txt`` file of
the ACOLITE installation configured for the run (the list of L2W output
names, including wildcards such as ``Rrs_*``), plus a small set of request
aliases that ACOLITE accepts but that are named differently in the output
(e.g. ``t_nechad`` -> ``TUR_Nechad2009_665``). When the ACOLITE installation
cannot be located, a snapshot bundled with AquaMatch is used instead.

After a run, :func:`parse_not_computed` reads the ACOLITE log to report
parameters that were valid but could not be computed for the sensor.
"""

from __future__ import annotations

import difflib
import fnmatch
import logging
import re
from importlib import resources
from pathlib import Path
from typing import Iterable, Optional

logger = logging.getLogger(__name__)

PARAMETER_LABELS_FILE = "parameter_labels.txt"
_BUNDLED_LABELS = "acolite_parameter_labels.txt"

# Request names accepted by ACOLITE's L2W step whose output variable carries
# another name (algorithm + band), so they are not in parameter_labels.txt.
# Verified with ACOLITE 20260421 (t_nechad -> TUR_Nechad2009_665,
# spm_nechad -> SPM_Nechad2010_665 in a Sentinel-2 L2W).
REQUEST_ALIASES = {
    "t_nechad",
    "spm_nechad",
    "t_dogliotti",
    "t_dogliotti_red",
    "t_dogliotti_nir",
}


class InvalidL2WParameterError(ValueError):
    """Raised when ``l2w_parameters`` contains names ACOLITE does not know."""


def find_parameter_labels(acolite_executable: "str | Path | None") -> Optional[Path]:
    """Locate ``config/parameter_labels.txt`` for an ACOLITE installation.

    The compiled Linux release keeps ``config/`` next to the ``acolite``
    launcher (itself a symlink into ``dist/``); a source checkout keeps it
    next to ``launch_acolite.py``. Both the given path and its resolved
    target are searched, walking up to three parent directories.
    """
    if not acolite_executable:
        return None
    exe = Path(acolite_executable).expanduser()
    candidates = [exe]
    try:
        candidates.append(exe.resolve())
    except OSError:
        pass
    for start in candidates:
        for parent in list(start.parents)[:4]:
            labels = parent / "config" / PARAMETER_LABELS_FILE
            if labels.is_file():
                return labels
    return None


def _parse_labels(text: str) -> list[str]:
    names = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("header="):
            continue
        name = line.split(",", 1)[0].strip()
        if name:
            names.append(name)
    return names


def load_valid_names(
    acolite_executable: "str | Path | None" = None,
) -> tuple[list[str], str]:
    """Return ``(names, source)``: valid L2W names and where they came from.

    ``names`` are the patterns of ``parameter_labels.txt`` (and of
    ``parameter_labels_user.txt`` when present) plus :data:`REQUEST_ALIASES`.
    """
    labels = find_parameter_labels(acolite_executable)
    if labels is not None:
        text = labels.read_text(errors="replace")
        user = labels.with_name("parameter_labels_user.txt")
        if user.is_file():
            text += "\n" + user.read_text(errors="replace")
        source = str(labels)
    else:
        text = (
            resources.files("aquamatch")
            .joinpath("templates", _BUNDLED_LABELS)
            .read_text()
        )
        source = f"bundled snapshot ({_BUNDLED_LABELS})"
    names = _parse_labels(text) + sorted(REQUEST_ALIASES)
    return names, source


def is_valid_name(name: str, valid_names: Iterable[str]) -> bool:
    """Case-insensitive match of ``name`` against the valid patterns.

    A requested wildcard (``Rrs_*``) must equal a pattern; a concrete name
    (``Rrs_665``, ``TUR_Nechad2009_665``) may match a wildcard pattern.
    """
    lower = name.strip().lower()
    for pattern in valid_names:
        p = pattern.lower()
        if lower == p:
            return True
        if "*" in p and "*" not in lower and fnmatch.fnmatchcase(lower, p):
            return True
    return False


def validate_l2w_parameters(
    parameters: Iterable[str],
    acolite_executable: "str | Path | None" = None,
) -> list[str]:
    """Validate ``parameters``; raise :class:`InvalidL2WParameterError`.

    Returns the parameter list unchanged when every name is valid. The error
    message lists each invalid name with the closest valid names.
    """
    parameters = [str(p).strip() for p in parameters if str(p).strip()]
    valid_names, source = load_valid_names(acolite_executable)
    invalid = [p for p in parameters if not is_valid_name(p, valid_names)]
    if invalid:
        lower_map = {v.lower(): v for v in valid_names}
        lines = []
        for name in invalid:
            prefix = [
                v
                for v in valid_names
                if v.lower().startswith(name.lower()) and not v.endswith("_nocheck")
            ]
            close = prefix[:10] or [
                lower_map[m]
                for m in difflib.get_close_matches(
                    name.lower(), list(lower_map), n=5, cutoff=0.6
                )
            ]
            hint = f" (did you mean: {', '.join(close)}?)" if close else ""
            lines.append(f"  - {name}{hint}")
        raise InvalidL2WParameterError(
            "Unknown ACOLITE L2W parameter(s) in l2w_parameters — ACOLITE would "
            "silently skip them:\n"
            + "\n".join(lines)
            + f"\nValid names were read from {source}."
        )
    logger.debug(f"l2w_parameters validated against {source}: {parameters}")
    return parameters


_NOT_COMPUTED = re.compile(r"Parameter\s+(\S+)\s+not computed")


def parse_not_computed(log_file: "str | Path | None") -> list[str]:
    """Names reported by ACOLITE as ``Parameter X not computed`` in a log."""
    if log_file is None:
        return []
    log_file = Path(log_file)
    if not log_file.is_file():
        return []
    found = _NOT_COMPUTED.findall(log_file.read_text(errors="replace"))
    return list(dict.fromkeys(found))
