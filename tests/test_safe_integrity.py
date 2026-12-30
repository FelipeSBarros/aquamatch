"""Download of .SAFE products and detection of empty/incomplete ones."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from aquamatch import sentinel_data, utils
from aquamatch.sentinel_data import download_product, get_download_status, run_download
from aquamatch.utils import audit_downloads

from .conftest import _SCENE_ID, _make_catalog, _manifest_bytes, _write_safe

PREFIX = f"Sentinel-2/MSI/L1C/2024/03/15/{_SCENE_ID}.SAFE"
FILES = {"MTD_MSIL1C.xml": b"<root/>", "GRANULE/B02.jp2": b"pixels"}


class FakeBucket:
    """In-memory S3 bucket."""

    def __init__(self, contents: dict[str, bytes]):
        self.contents = contents
        self.downloaded = []
        self.objects = self

    def filter(self, Prefix):
        return [
            SimpleNamespace(key=k, size=len(v))
            for k, v in self.contents.items()
            if k.startswith(Prefix)
        ]

    def Object(self, key):
        def download_file(path):
            self.downloaded.append(key)
            with open(path, "wb") as f:
                f.write(self.contents[key])

        return SimpleNamespace(download_file=download_file)


def _bucket(marker=True):
    contents = {f"{PREFIX}/": b""} if marker else {}
    if marker:
        contents[f"{PREFIX}/GRANULE/"] = b""
    contents[f"{PREFIX}/manifest.safe"] = _manifest_bytes(FILES)
    contents.update({f"{PREFIX}/{k}": v for k, v in FILES.items()})
    return FakeBucket(contents)


class TestFolderMarker:
    def test_marker_does_not_become_a_file(self, tmp_path):
        download_product(_bucket(), f"{PREFIX}/", tmp_path)
        assert (tmp_path / PREFIX).is_dir()
        assert (tmp_path / PREFIX / "manifest.safe").is_file()
        assert (tmp_path / PREFIX / "GRANULE" / "B02.jp2").is_file()

    def test_empty_file_of_an_earlier_run_is_replaced(self, tmp_path):
        safe = tmp_path / PREFIX
        safe.parent.mkdir(parents=True)
        safe.touch()
        download_product(_bucket(), f"{PREFIX}/", tmp_path)
        assert (safe / "manifest.safe").is_file()

    def test_non_empty_file_is_never_deleted(self, tmp_path):
        safe = tmp_path / PREFIX
        safe.parent.mkdir(parents=True)
        safe.write_text("something else")
        with pytest.raises(OSError):
            download_product(_bucket(), f"{PREFIX}/", tmp_path)
        assert safe.read_text() == "something else"

    def test_only_markers_is_an_error(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            download_product(FakeBucket({f"{PREFIX}/": b""}), PREFIX, tmp_path)

    def test_truncated_file_is_downloaded_again(self, tmp_path):
        safe = _write_safe(tmp_path / PREFIX, FILES)
        (safe / "GRANULE" / "B02.jp2").write_bytes(b"pix")
        bucket = _bucket()
        download_product(bucket, f"{PREFIX}/", tmp_path)
        assert bucket.downloaded == [f"{PREFIX}/GRANULE/B02.jp2"]
        assert (safe / "GRANULE" / "B02.jp2").read_bytes() == b"pixels"


def _empty_file(p):
    p.parent.mkdir(parents=True)
    p.touch()


def _empty_folder(p):
    p.mkdir(parents=True)


def _no_manifest(p):
    _write_safe(p)
    (p / "manifest.safe").unlink()


def _only_manifest(p):
    p.mkdir(parents=True)
    (p / "manifest.safe").write_bytes(_manifest_bytes(FILES))


def _broken_manifest(p):
    _write_safe(p)
    (p / "manifest.safe").write_text("<xfdu")


def _manifest_without_files(p):
    p.mkdir(parents=True)
    (p / "manifest.safe").write_bytes(_manifest_bytes({}))


def _truncated(p):
    _write_safe(p)
    (p / "GRANULE" / "B02.jp2").write_bytes(b"pix")


CASES = [
    (_empty_file, "empty"),
    (_empty_folder, "empty"),
    (_no_manifest, "incomplete"),
    (_only_manifest, "incomplete"),
    (_broken_manifest, "incomplete"),
    (_manifest_without_files, "incomplete"),
    (_truncated, "incomplete"),
    (lambda p: None, "missing"),
]


@pytest.mark.parametrize("status_fn", [get_download_status, utils._get_download_status])
class TestDownloadStatus:
    @pytest.mark.parametrize("make, issue", CASES)
    def test_damaged_scene_is_not_downloaded(self, tmp_path, status_fn, make, issue):
        make(tmp_path / PREFIX)
        status = status_fn(_SCENE_ID, tmp_path, download_scl=False)
        assert status["safe_exists"] is False
        assert status["all_downloaded"] is False
        assert status["safe_issue"] == issue

    def test_complete_scene(self, tmp_path, status_fn):
        _write_safe(tmp_path / PREFIX)
        status = status_fn(_SCENE_ID, tmp_path, download_scl=False)
        assert status["safe_exists"] is True
        assert status["safe_issue"] is None

    def test_checksum_is_optional(self, tmp_path, status_fn):
        safe = _write_safe(tmp_path / PREFIX)
        (safe / "GRANULE" / "B02.jp2").write_bytes(b"PIXELS")  # same size
        assert status_fn(_SCENE_ID, tmp_path, False)["safe_exists"] is True
        status = status_fn(_SCENE_ID, tmp_path, False, verify_checksum=True)
        assert status["safe_exists"] is False
        assert status["safe_issue"] == "incomplete"


def test_single_implementation():
    assert sentinel_data.get_download_status is utils._get_download_status


def test_audit_reports_the_reason(tmp_path):
    _empty_file(tmp_path / PREFIX)
    df = audit_downloads(_make_catalog(tmp_path), tmp_path, download_scl=False)
    assert not df.loc[0, "all_downloaded"]
    assert df.loc[0, "safe_issue"] == "empty"


@pytest.mark.parametrize("make", [_empty_file, _only_manifest, _truncated])
def test_run_download_completes_a_damaged_scene(tmp_path, make):
    make(tmp_path / PREFIX)
    catalog = _make_catalog(tmp_path)
    data = json.loads(catalog.read_text())
    data[0]["images_found"]["same_day"][0]["href"] = f"s3://eodata/{PREFIX}/"
    catalog.write_text(json.dumps(data))
    s3 = SimpleNamespace(Bucket=lambda name: _bucket())
    stats = run_download(catalog, tmp_path, download_scl=False, s3=s3)
    assert stats["errors"] == 0
    assert stats["safe_downloaded"] == 1
    assert get_download_status(_SCENE_ID, tmp_path, False)["all_downloaded"] is True
