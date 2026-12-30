"""Download of the MERRA-2 ancillary files, without network."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
import requests

from aquamatch.ancillary import (
    _fetch,
    _is_valid,
    _merra2_path,
    _missing_merra2,
    download_merra2,
    find_met_dir,
    merra2_files,
)

from .conftest import _netcdf_bytes


def test_the_suite_cannot_reach_the_network():
    with pytest.raises(AssertionError, match="network"):
        requests.get("https://example.com", timeout=1)


def _safe(start: str, tile: str = "21HVD") -> str:
    return f"S2A_MSIL1C_{start}_N0510_R024_T{tile}_20240123T170000.SAFE"


def _names(*stamps: str) -> list[str]:
    return [f"GMAO_MERRA2.{s}0000.MET.nc" for s in stamps]


class TestFileNames:
    def test_three_hours_from_the_start_of_the_datatake(self):
        assert merra2_files([_safe("20240123T134659")]) == _names(
            "20240123T13", "20240123T14", "20240123T15"
        )

    @pytest.mark.parametrize(
        "start, expected",
        [
            ("20231231T231500", ("20231231T23", "20240101T00", "20240101T01")),
            ("20240228T221500", ("20240228T22", "20240228T23", "20240229T00")),
            ("20230228T221500", ("20230228T22", "20230228T23", "20230301T00")),
        ],
    )
    def test_change_of_day(self, start, expected):
        assert merra2_files([_safe(start)]) == _names(*expected)

    def test_tiles_of_one_datatake_share_files(self, tmp_path):
        safes = [tmp_path / _safe("20240123T134659", t) for t in ("21HVD", "21HWD")]
        assert len(merra2_files(safes)) == 3

    def test_sorted(self):
        names = merra2_files([_safe("20240123T134659"), _safe("20200101T100000")])
        assert names == sorted(names) and len(names) == 6

    @pytest.mark.parametrize(
        "name",
        [
            "scene.SAFE",
            _safe("20241323T134659"),
            # Name format before December 2016: the first date is not the
            # acquisition but the creation of the product.
            "S2A_OPER_PRD_MSIL1C_PDMC_20160102T030405_R024_V20151231T134659_"
            "20151231T134659.SAFE",
        ],
    )
    def test_name_without_a_date_is_skipped_with_a_warning(self, name, caplog):
        assert merra2_files([name]) == []
        assert name in caplog.text


def _install(tmp_path, config="met_dir=$ACDIR/data/MET\n") -> Path:
    """ACOLITE installation; returns its root."""
    root = tmp_path / "acolite_py_linux"
    (root / "config").mkdir(parents=True)
    (root / "config" / "config.txt").write_text(config)
    (root / "acolite").write_text("#!/bin/sh\n")
    return root


class TestMetDir:
    def test_plain_executable(self, tmp_path):
        root = _install(tmp_path)
        assert find_met_dir(root / "acolite") == root / "data" / "MET"

    def test_compiled_release(self, tmp_path):
        """``acolite`` is a link into ``dist/``, below the real root."""
        root = _install(tmp_path)
        (root / "acolite").unlink()
        real = root / "dist" / "acolite" / "acolite"
        real.parent.mkdir(parents=True)
        real.write_text("#!/bin/sh\n")
        (root / "acolite").symlink_to("./dist/acolite/acolite")
        assert find_met_dir(root / "acolite") == root / "data" / "MET"

    def test_link_outside_the_installation(self, tmp_path):
        root = _install(tmp_path)
        link = tmp_path / "bin" / "acolite"
        link.parent.mkdir()
        link.symlink_to(root / "acolite")
        assert find_met_dir(link) == root / "data" / "MET"

    def test_custom_folder(self, tmp_path):
        root = _install(
            tmp_path, f"# met_dir=$ACDIR/no\n;met_dir=no\n met_dir = {tmp_path}/met\n"
        )
        assert find_met_dir(root / "acolite") == tmp_path / "met"

    def test_not_found(self, tmp_path):
        assert find_met_dir(None) is None
        assert find_met_dir(tmp_path / "absent" / "acolite") is None
        assert find_met_dir(_install(tmp_path, "met_dir=\n") / "acolite") is None

    def test_a_file_goes_to_the_folder_of_its_own_day(self):
        first, last = merra2_files([_safe("20231231T224500")])[::2]
        assert _merra2_path(Path("m"), first) == Path("m/2023/365") / first
        assert _merra2_path(Path("m"), last) == Path("m/2024/001") / last


HTML = b"<html><title>Earthdata Login</title></html>" * 2000  # above 50 KB


class TestValidation:
    def _file(self, tmp_path, content: bytes) -> Path:
        path = tmp_path / "f.nc"
        path.write_bytes(content)
        return path

    def test_valid(self, tmp_path):
        assert _is_valid(self._file(tmp_path, _netcdf_bytes(tmp_path)))

    def test_absent(self, tmp_path):
        assert not _is_valid(tmp_path / "absent.nc")
        assert not _is_valid(tmp_path)

    def test_login_page(self, tmp_path):
        assert not _is_valid(self._file(tmp_path, HTML))

    def test_truncated(self, tmp_path):
        content = _netcdf_bytes(tmp_path)[:-1000]
        assert len(content) > 50 * 1024
        assert not _is_valid(self._file(tmp_path, content))

    def test_too_small(self, tmp_path):
        """ACOLITE deletes the files under 50 KB, even readable ones."""
        import netCDF4

        path = tmp_path / "small.nc"
        netCDF4.Dataset(path, "w").close()
        assert not _is_valid(path)

    def test_missing_files(self, tmp_path):
        names = merra2_files([_safe("20240123T134659")])
        for name, content in zip(names, (_netcdf_bytes(tmp_path), HTML)):
            path = _merra2_path(tmp_path, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        assert _missing_merra2(names, tmp_path) == names[1:]


NAME = "GMAO_MERRA2.20240123T130000.MET.nc"


class TestCredentialsOnTheWire:
    def test_only_earthdata_login_gets_them(self, nasa, tmp_path):
        assert _fetch(NAME, tmp_path / NAME, nasa.LOGIN) is None
        hosts = [(url.split("/")[2], bool(auth)) for url, auth, _ in nasa.requests]
        assert hosts == [
            ("oceandata.sci.gsfc.nasa.gov", False),
            ("urs.earthdata.nasa.gov", True),
            ("oceandata.sci.gsfc.nasa.gov", False),
        ]
        assert all(timeout for *_, timeout in nasa.requests)

    @pytest.mark.parametrize(
        "login_url",
        [
            "https://urs.earthdata.nasa.gov.example.com/oauth/authorize",
            "https://urs.earthdata.nasa.gov@example.com/oauth/authorize",
            "https://example.com/oauth/authorize",
            "http://urs.earthdata.nasa.gov/oauth/authorize",
            "https://urs.earthdata.nasa.gov:8443/oauth/authorize",
        ],
    )
    def test_any_other_address_does_not(self, nasa, tmp_path, login_url):
        nasa.login_url = login_url
        assert _fetch(NAME, tmp_path / NAME, nasa.LOGIN)
        assert len(nasa.requests) == 2
        sent = " ".join(str(auth) for _, auth, _ in nasa.requests)
        assert base64.b64encode(":".join(nasa.LOGIN).encode()).decode() not in sent

    @pytest.mark.parametrize("entry", ["default", "machine oceandata.sci.gsfc.nasa.gov"])
    def test_netrc_is_not_used_behind_our_back(
        self, nasa, tmp_path, monkeypatch, entry
    ):
        netrc = tmp_path / "netrc"
        netrc.write_text(f"{entry} login other password other\n")
        netrc.chmod(0o600)
        monkeypatch.setenv("NETRC", str(netrc))
        assert _fetch(NAME, tmp_path / NAME, nasa.LOGIN) is None
        assert [bool(auth) for _, auth, _ in nasa.requests] == [False, True, False]


class TestStore:
    def test_file_is_complete_and_alone(self, nasa, tmp_path):
        path = tmp_path / "met" / "2024" / "023" / NAME
        assert _fetch(NAME, path, nasa.LOGIN) is None
        assert path.read_bytes() == nasa.content
        assert list(path.parent.iterdir()) == [path]

    @pytest.mark.parametrize("case", ["login page", "small", "truncated"])
    def test_invalid_content_leaves_nothing(self, nasa, tmp_path, case):
        content = {
            "login page": HTML, "small": b"x", "truncated": nasa.content[:-1000]
        }[case]
        nasa.answers[NAME] = [content]
        path = tmp_path / "met" / NAME
        assert "NetCDF" in _fetch(NAME, path, nasa.LOGIN)
        assert list(path.parent.iterdir()) == []

    def test_invalid_file_is_replaced(self, nasa, tmp_path):
        path = tmp_path / NAME
        path.write_bytes(HTML)
        assert _fetch(NAME, path, nasa.LOGIN) is None
        assert path.read_bytes() == nasa.content

    def test_valid_file_is_not_replaced(self, nasa, tmp_path):
        """Another process may have written it in the meantime."""
        path = tmp_path / NAME
        path.write_bytes(nasa.content)
        inode = path.stat().st_ino
        assert _fetch(NAME, path, nasa.LOGIN) is None
        assert path.stat().st_ino == inode

    def test_folder_that_cannot_be_written(self, nasa, tmp_path):
        (tmp_path / "met").write_text("a file, not a folder")
        assert "write" in _fetch(NAME, tmp_path / "met" / NAME, nasa.LOGIN)


@pytest.fixture
def waits(monkeypatch):
    """Waits between attempts, without waiting."""
    seconds = []
    monkeypatch.setattr("aquamatch.ancillary.time.sleep", seconds.append)
    return seconds


class TestRetries:
    @pytest.mark.parametrize(
        "problem", [500, 503, 429, requests.ConnectionError("x"), requests.Timeout("x")]
    )
    def test_temporary_problem(self, nasa, tmp_path, waits, problem):
        nasa.answers[NAME] = [problem, nasa.content]
        assert _fetch(NAME, tmp_path / NAME, nasa.LOGIN) is None
        assert nasa.attempts[NAME] == 2 and len(waits) == 1

    def test_gives_up_after_three_attempts(self, nasa, tmp_path, waits):
        nasa.answers[NAME] = [503]
        assert "503" in _fetch(NAME, tmp_path / NAME, nasa.LOGIN)
        assert nasa.attempts[NAME] == 3
        assert len(waits) == 2 and waits[1] > waits[0]

    @pytest.mark.parametrize(
        "answer, reason",
        [
            (401, "credentials"),
            (403, "credentials"),
            (404, "404"),
            (410, "410"),
            (HTML, "login page"),
            (requests.TooManyRedirects("x"), "TooManyRedirects"),
        ],
    )
    def test_permanent_problem_is_not_retried(
        self, nasa, tmp_path, waits, answer, reason
    ):
        nasa.answers[NAME] = [answer]
        assert reason in _fetch(NAME, tmp_path / NAME, nasa.LOGIN)
        assert nasa.attempts[NAME] == 1 and waits == []

    def test_rejected_login(self, nasa, tmp_path, waits):
        reason = _fetch(NAME, tmp_path / NAME, ("the-user", "wrong"))
        assert "credentials" in reason and "wrong" not in reason
        assert nasa.attempts[NAME] == 1

    def test_reason_does_not_include_the_message_of_requests(
        self, nasa, tmp_path, waits
    ):
        nasa.answers[NAME] = [requests.ConnectionError(f"/x?code={nasa.OAUTH_CODE}")]
        reason = _fetch(NAME, tmp_path / NAME, nasa.LOGIN)
        assert "ConnectionError" in reason and nasa.OAUTH_CODE not in reason


SAFE = _safe("20240123T134659")
FILES = merra2_files([SAFE])


class TestDownload:
    @pytest.fixture(autouse=True)
    def _login(self, monkeypatch, tmp_path, waits, caplog):
        caplog.set_level("DEBUG")
        monkeypatch.setenv("NETRC", str(tmp_path / "no-netrc"))
        monkeypatch.setenv("EARTHDATA_u", "the-user")
        monkeypatch.setenv("EARTHDATA_p", "the-password")

    def _no_login(self, monkeypatch):
        monkeypatch.delenv("EARTHDATA_u")
        monkeypatch.delenv("EARTHDATA_p")

    def _on_disk(self, root, names, content):
        for name in names:
            path = _merra2_path(root / "data" / "MET", name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    def test_existing_downloaded_and_failed(self, nasa, tmp_path, caplog):
        root = _install(tmp_path)
        self._on_disk(root, FILES[:1], nasa.content)
        nasa.answers[FILES[2]] = [404]
        result = download_merra2([SAFE], root / "acolite")
        reason = result["failed"].pop(FILES[2])
        assert "404" in reason
        assert result == {
            "met_dir": root / "data" / "MET",
            "n_files": 3,
            "existing": 1,
            "downloaded": 1,
            "failed": {},
        }
        assert set(nasa.attempts) == set(FILES[1:])
        assert _is_valid(_merra2_path(root / "data" / "MET", FILES[1]))
        assert FILES[2] in caplog.text and reason in caplog.text

    def test_all_on_disk_needs_neither_network_nor_credentials(
        self, nasa, tmp_path, monkeypatch
    ):
        self._no_login(monkeypatch)
        root = _install(tmp_path)
        self._on_disk(root, FILES, nasa.content)
        result = download_merra2([SAFE], root / "acolite")
        assert (result["existing"], result["failed"]) == (3, {})
        assert nasa.requests == []

    def test_without_credentials(self, nasa, tmp_path, monkeypatch):
        self._no_login(monkeypatch)
        result = download_merra2([SAFE], _install(tmp_path) / "acolite")
        assert list(result["failed"]) == FILES
        assert "credentials" in result["failed"][FILES[0]]
        assert nasa.requests == []

    def test_without_acolite_folder(self, nasa, tmp_path):
        result = download_merra2([SAFE], tmp_path / "absent" / "acolite")
        assert result["met_dir"] is None
        assert list(result["failed"]) == FILES
        assert nasa.requests == []

    def test_no_scenes(self, nasa, tmp_path):
        result = download_merra2([], _install(tmp_path) / "acolite")
        assert (result["n_files"], result["failed"]) == (0, {})

    def test_rejected_login_stops_the_rest(self, nasa, tmp_path, monkeypatch):
        monkeypatch.setenv("EARTHDATA_p", "wrong")
        safes = [_safe(f"202401{d:02d}T134659") for d in range(1, 11)]
        result = download_merra2(safes, _install(tmp_path) / "acolite", max_workers=1)
        assert len(nasa.attempts) == 1
        assert len(result["failed"]) == result["n_files"] == 30

    @pytest.mark.parametrize("answer", [503, requests.Timeout("x")])
    def test_server_down_does_not_hold_the_batch(self, nasa, tmp_path, answer):
        """Every file would wait for its three timeouts: hours in a long batch."""
        safes = [_safe(f"202401{d:02d}T134659") for d in range(1, 11)]
        nasa.answers = {name: [answer] for name in merra2_files(safes)}
        result = download_merra2(safes, _install(tmp_path) / "acolite", max_workers=1)
        assert len(nasa.attempts) == 3
        assert len(result["failed"]) == 30
        assert "not tried" in list(result["failed"].values())[-1]

    def test_isolated_failures_do_not_stop_the_rest(self, nasa, tmp_path):
        safes = [_safe(f"202401{d:02d}T134659") for d in range(1, 11)]
        names = merra2_files(safes)
        nasa.answers = {name: [503] for name in names[::2]}
        result = download_merra2(safes, _install(tmp_path) / "acolite", max_workers=1)
        assert len(nasa.attempts) == 30
        assert list(result["failed"]) == names[::2]

    @pytest.mark.parametrize("answer", [None, 401, 404, 500, HTML, "error"])
    def test_nothing_secret_is_logged_or_returned(
        self, nasa, tmp_path, caplog, answer
    ):
        if answer == "error":
            answer = requests.ConnectionError(f"/x?code={nasa.OAUTH_CODE}")
        if answer is not None:
            nasa.answers = {name: [answer] for name in FILES}
        result = download_merra2([SAFE], _install(tmp_path) / "acolite")
        encoded = base64.b64encode(":".join(nasa.LOGIN).encode()).decode()
        for secret in (*nasa.LOGIN, encoded, nasa.OAUTH_CODE):
            assert secret not in caplog.text
            assert secret not in repr(result)
