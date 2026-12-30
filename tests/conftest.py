from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from aquamatch.acolite_spec import AcoliteConfig, IOConfig

# Prevent the module-level Client.open() network call in sentinel_data.py
# from firing during test collection.
_pystac_patch = patch(
    "pystac_client.Client.open",
    return_value=MagicMock(),
)
_pystac_patch.start()


@pytest.fixture(autouse=True)
def _no_real_s3(monkeypatch):
    """The module-level S3 resource points to the real Dataspace bucket: a
    test that forgets to inject a fake one must not reach the network."""
    import aquamatch.sentinel_data as sentinel_data

    monkeypatch.setattr(sentinel_data, "s3", MagicMock(name="s3"))


@pytest.fixture(autouse=True)
def _no_real_http(monkeypatch):
    """Every ``requests`` call ends in this method: a test that forgets to
    simulate the server must not reach the network."""

    def send(self, request, **kwargs):
        raise AssertionError(f"network access in a test: {request.url}")

    monkeypatch.setattr("requests.adapters.HTTPAdapter.send", send)


# ---------------------------------------------------------------------------
# Shared test helpers
# ---------------------------------------------------------------------------

# Canonical SAFE name — tile 21HUD
_SAFE_NAME = "S2A_MSIL1C_20250801T101031_N0500_R024_T21HUD_20230919T094731.SAFE"


def _write_yaml(tmp_path: Path, content: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(content)
    return p


def _make_safe(tmp_path, name=_SAFE_NAME):
    safe = tmp_path / name
    safe.mkdir(parents=True, exist_ok=True)
    (safe / "dummy.xml").write_text("<root/>")
    return safe


def _make_cfg(tmp_path):
    exe = tmp_path / "acolite"
    exe.write_text("#!/bin/sh")
    exe.chmod(0o755)
    return AcoliteConfig(
        acolite_executable=str(exe),
        io=IOConfig(inputfile="", output=str(tmp_path)),
    )


_SCENE_ID = "S2A_MSIL1C_20240315T135111_N0500_R024_T21HUD_20240315T160000"


def _make_catalog(tmp_path: Path) -> Path:
    catalog_data = [
        {
            "field_date": "2024-03-15",
            "images_found": {
                "same_day": [
                    {
                        "id": _SCENE_ID,
                        "href": f"https://eodata.dataspace.copernicus.eu/eodata/{_SCENE_ID}/path",
                        "l2a_scl": None,
                        "delta_days": 0,
                        "cloud_cover": 5,
                        "datetime": "2024-03-15T13:51:11Z",
                    }
                ],
                "previous": [],
                "posterior": [],
            },
        }
    ]
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog_data))
    return path


def _fake_s3_with_bucket():
    fake_bucket = MagicMock(name="fake_bucket")
    fake_s3 = MagicMock(name="fake_s3")
    fake_s3.Bucket.return_value = fake_bucket
    return fake_s3, fake_bucket


def _write_safe(folder: Path, files: "dict[str, bytes] | None" = None) -> Path:
    """Write a complete .SAFE folder: the files plus a manifest.safe that
    declares their sizes and SHA3-256 checksums, as in the CDSE products."""
    files = files or {"MTD_MSIL1C.xml": b"<root/>", "GRANULE/B02.jp2": b"pixels"}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        target = folder / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    (folder / "manifest.safe").write_bytes(_manifest_bytes(files))
    return folder


def _manifest_bytes(files: "dict[str, bytes]") -> bytes:
    import hashlib

    objects = "".join(
        f'<dataObject ID="o{i}"><byteStream mimeType="x" size="{len(content)}">'
        f'<fileLocation href="./{name}" locatorType="URL"/>'
        f'<checksum checksumName="SHA3-256">{hashlib.sha3_256(content).hexdigest()}'
        "</checksum></byteStream></dataObject>"
        for i, (name, content) in enumerate(files.items())
    )
    return (
        '<?xml version="1.0"?><xfdu:XFDU xmlns:xfdu="urn:ccsds:schema:xfdu:1">'
        f"<dataObjectSection>{objects}</dataObjectSection></xfdu:XFDU>"
    ).encode()


def _netcdf_bytes(tmp_path: Path) -> bytes:
    """A small NetCDF with the variables ACOLITE reads (above 50 KB)."""
    import uuid

    import netCDF4
    import numpy as np

    path = tmp_path / f"{uuid.uuid4().hex}.nc"
    with netCDF4.Dataset(path, "w") as d:
        d.createDimension("lat", 100)
        d.createDimension("lon", 100)
        for name in ("TO3", "TQV", "PS"):
            d.createVariable(name, "f8", ("lat", "lon"))[:] = np.ones((100, 100))
    content = path.read_bytes()
    path.unlink()
    return content


class FakeNasa:
    """OceanData and Earthdata Login, below ``requests``: its real redirects
    and headers are exercised.

    ``answers`` maps a file name to the list of answers to give, one per
    attempt (the last one is repeated): an HTTP status, the bytes of a 200
    answer or an exception. The default is a valid NetCDF.
    """

    LOGIN = ("the-user", "the-password")
    OAUTH_CODE = "temporary-code"
    login_url = "https://urs.earthdata.nasa.gov/oauth/authorize"

    def __init__(self, content: bytes):
        self.content = content
        self.answers: dict = {}
        self.requests: list = []  # (url, Authorization header, timeout)
        self.attempts: dict = {}

    def send(self, adapter, request, **kwargs):
        import base64
        from urllib.parse import parse_qs, urlparse

        auth = request.headers.get("Authorization")
        self.requests.append((request.url, auth, kwargs.get("timeout")))
        url = urlparse(request.url)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path.startswith("/getfile/") and "code" not in query:
            name = url.path.rsplit("/", 1)[1]
            self.attempts[name] = self.attempts.get(name, 0) + 1
            return self._answer(request, 302, to=f"{self.login_url}?state={name}")
        if url.path == "/oauth/authorize":
            expected = base64.b64encode(":".join(self.LOGIN).encode()).decode()
            if auth != f"Basic {expected}":
                return self._answer(request, 401)
            return self._answer(
                request,
                302,
                to="https://oceandata.sci.gsfc.nasa.gov/getfile/"
                f"{query['state']}?code={self.OAUTH_CODE}",
            )
        name = url.path.rsplit("/", 1)[1]
        answers = self.answers.get(name, [self.content])
        answer = answers[min(self.attempts[name], len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, int):
            return self._answer(request, answer)
        return self._answer(request, 200, answer)

    @staticmethod
    def _answer(request, status, content=b"", to=None):
        import io

        import requests

        r = requests.Response()
        r.status_code, r.url, r.request = status, request.url, request
        r.raw = io.BytesIO(content)
        if to:
            r.headers["Location"] = to
        return r


@pytest.fixture
def nasa(monkeypatch, tmp_path, _no_real_http):
    fake = FakeNasa(_netcdf_bytes(tmp_path))
    monkeypatch.setattr(
        "requests.adapters.HTTPAdapter.send",
        lambda self, request, **kw: fake.send(self, request, **kw),
    )
    return fake
