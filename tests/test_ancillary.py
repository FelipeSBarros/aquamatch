"""Ancillary data (ozone, water vapour, pressure) actually used by ACOLITE."""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest

from aquamatch.acolite_spec import (
    ANCILLARY_RETURNCODE,
    SCENES_INDEX,
    AcoliteConfig,
    IOConfig,
    RadCorConfig,
)
from aquamatch.ancillary import (
    _earthdata_credentials,
    find_earthdata_credentials,
    parse_ancillary,
)
from aquamatch.pipeline_config import PipelineConfig

from .conftest import _make_safe

T = "2026-06-26 09:47:40: "
_FILE = "GMAO_MERRA2.20200126T130000.MET.nc"
FAILED = [
    "Getting ancillary data for 2020-01-26T13:51:35+00:00 -56.414E -32.795N",
    f"Downloading file {_FILE}",
    f"Downloading file {_FILE} failed",
    "No ozone file found for 2020-01-26T13:51:35+00:00",
    "No NCEP files found for 2020-01-26T13:51:35+00:00",
    "default uoz: 0.30 uwv: 1.50 pressure: 1013.25",
    "current uoz: 0.30 uwv: 1.50 pressure: 1013.25",
]
OK = [
    FAILED[0],
    f"Downloading file {_FILE}",
    f"Finished downloading file {_FILE}",
    "default uoz: 0.30 uwv: 1.50 pressure: 1013.25",
    "current uoz: 0.28 uwv: 2.31 pressure: 1002.10",
]
# Without credentials ACOLITE 2026 can print "Finished downloading" for a
# file it never wrote: only the values tell.
FALSE_FINISH = OK[:3] + FAILED[3:]


def _log(folder: Path, lines) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "acolite_run_20260626_094547_log_file.txt"
    p.write_text("".join(f"{T}{line}\n" for line in lines))
    return p


@pytest.fixture(autouse=True)
def _no_credentials(monkeypatch, tmp_path):
    for k in ("EARTHDATA_u", "EARTHDATA_p", "NETRC"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


class TestParse:
    def test_failed_download_means_defaults(self, tmp_path):
        a = parse_ancillary(_log(tmp_path, FAILED))
        assert a == {
            "status": "default", "source": "", "uoz": 0.30, "uwv": 1.50,
            "pressure": 1013.25,
        }

    def test_values_used(self, tmp_path):
        a = parse_ancillary(_log(tmp_path, OK))
        assert a == {
            "status": "ok", "source": "GMAO_MERRA2", "uoz": 0.28, "uwv": 2.31,
            "pressure": 1002.10,
        }

    def test_finished_message_is_not_trusted(self, tmp_path):
        assert parse_ancillary(_log(tmp_path, FALSE_FINISH))["status"] == "default"

    def test_partial(self, tmp_path):
        lines = FAILED[:3] + [FAILED[3], FAILED[5]] + [
            "current uoz: 0.30 uwv: 2.31 pressure: 1002.10"
        ]
        assert parse_ancillary(_log(tmp_path, lines))["status"] == "partial"

    def test_failure_without_values(self, tmp_path):
        assert parse_ancillary(_log(tmp_path, FAILED[:3]))["status"] == "default"

    def test_no_log(self, tmp_path):
        assert parse_ancillary(None)["status"] == "unknown"
        assert parse_ancillary(tmp_path / "absent.txt")["status"] == "unknown"

    def test_not_requested(self, tmp_path):
        a = parse_ancillary(_log(tmp_path, FAILED[5:]), requested=False)
        assert a["status"] == "not_requested"
        assert a["pressure"] == 1013.25


def _exe(tmp_path, credentials=""):
    exe = tmp_path / "acolite_py" / "acolite"
    (exe.parent / "config").mkdir(parents=True, exist_ok=True)
    exe.write_text("#!/bin/sh\n")
    (exe.parent / "config" / "credentials.txt").write_text(credentials)
    return exe


class TestCredentials:
    def test_none(self, tmp_path):
        exe = _exe(tmp_path, "EARTHDATA_u=\nEARTHDATA_p=\n")
        assert find_earthdata_credentials(exe) is None

    def test_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EARTHDATA_u", "user")
        assert find_earthdata_credentials(_exe(tmp_path)) is None
        monkeypatch.setenv("EARTHDATA_p", "secret")
        assert find_earthdata_credentials(_exe(tmp_path)) == "environment"

    def test_acolite_config(self, tmp_path):
        exe = _exe(tmp_path, "EARTHDATA_u=user\nEARTHDATA_p=secret\n")
        assert find_earthdata_credentials(exe) == "ACOLITE config"

    def test_netrc(self, tmp_path, monkeypatch):
        netrc = tmp_path / "netrc"
        netrc.write_text("machine earthdata login user password secret\n")
        netrc.chmod(0o600)
        monkeypatch.setenv("NETRC", str(netrc))
        assert find_earthdata_credentials(_exe(tmp_path)) == "netrc"

    def test_values_follow_the_order_of_acolite(self, tmp_path, monkeypatch):
        exe = _exe(tmp_path, "EARTHDATA_u=file\nEARTHDATA_p=p3\n")
        assert _earthdata_credentials(exe) == ("ACOLITE config", ("file", "p3"))
        monkeypatch.setenv("EARTHDATA_u", "env")
        monkeypatch.setenv("EARTHDATA_p", "p2")
        assert _earthdata_credentials(exe) == ("environment", ("env", "p2"))
        netrc = tmp_path / "netrc"
        netrc.write_text("machine earthdata login '\"net\"' password '\"p1\"'\n".replace("'", ""))
        netrc.chmod(0o600)
        monkeypatch.setenv("NETRC", str(netrc))
        assert _earthdata_credentials(exe) == ("netrc", ("net", "p1"))

    def test_config_txt_wins_and_comments_are_ignored(self, tmp_path):
        exe = _exe(tmp_path, "EARTHDATA_u=other\nEARTHDATA_p=secret=1\n")
        config = exe.parent / "config" / "config.txt"
        config.write_text("EARTHDATA_u=user\n#EARTHDATA_p=old\n")
        assert _earthdata_credentials(exe)[1] == ("user", "secret=1")

    def test_no_values(self, tmp_path):
        assert _earthdata_credentials(_exe(tmp_path)) == (None, None)


class TestBatch:
    def _run(self, tmp_path, lines, on_failure="warn", **kwargs):
        exe = _exe(tmp_path, kwargs.pop("credentials", ""))
        cfg = AcoliteConfig(
            acolite_executable=str(exe),
            io=IOConfig(inputfile="", output=str(tmp_path / "out")),
            radcor=RadCorConfig(ancillary_on_failure=on_failure),
        )
        safe = _make_safe(tmp_path / "safe")
        self.calls = 0

        def fake_run(cmd, **_):
            if cmd[0] == "git":
                raise OSError
            self.calls += 1
            out = tmp_path / "out" / safe.stem
            _log(out, lines)
            for f in ("x_L1R.nc", "x_L2R.nc", "x_L2W.nc"):
                (out / f).write_bytes(b"")
            return type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()

        with patch("aquamatch.acolite_spec.subprocess.run", side_effect=fake_run):
            results = cfg.run_batch([safe], base_output=tmp_path / "out")
        with (tmp_path / "out" / SCENES_INDEX).open() as f:
            return results[0], next(csv.DictReader(f))

    CREDS = "EARTHDATA_u=user\nEARTHDATA_p=secret\n"

    def test_defaults_are_recorded_and_warned(self, tmp_path, caplog):
        r, row = self._run(tmp_path, FAILED)
        assert r["returncode"] == 0
        assert row["status"] == "ok"
        assert row["ancillary_status"] == "default"
        assert row["uoz"] == "0.3" and row["pressure"] == "1013.25"
        text = caplog.text
        assert "Earthdata credentials" in text
        assert "1/1 scene(s)" in text
        assert "secret" not in text

    def test_values_are_recorded(self, tmp_path):
        _, row = self._run(tmp_path, OK, credentials=self.CREDS)
        assert row["ancillary_status"] == "ok"
        assert row["ancillary_source"] == "GMAO_MERRA2"
        assert (row["uoz"], row["uwv"], row["pressure"]) == ("0.28", "2.31", "1002.1")

    def test_error_mode(self, tmp_path):
        r, row = self._run(tmp_path, FAILED, "error", credentials=self.CREDS)
        assert r["returncode"] == ANCILLARY_RETURNCODE
        assert row["status"] == "error"

    def test_error_mode_reprocesses_defaulted_scene(self, tmp_path):
        self._run(tmp_path, FAILED, "error", credentials=self.CREDS)
        r, row = self._run(tmp_path, OK, "error", credentials=self.CREDS)
        assert self.calls == 1
        assert row["status"] == "ok" and row["ancillary_status"] == "ok"

    def test_warn_mode_keeps_existing_scene(self, tmp_path):
        self._run(tmp_path, FAILED)
        r, row = self._run(tmp_path, OK)
        assert self.calls == 0
        assert r["skipped_existing"] is True
        assert row["ancillary_status"] == "default"

    def test_error_mode_stops_before_the_batch_without_credentials(self, tmp_path):
        with pytest.raises(ValueError, match="Earthdata"):
            self._run(tmp_path, OK, "error")
        assert self.calls == 0

    def test_index_of_an_older_version_is_completed(self, tmp_path):
        self._run(tmp_path, FAILED)
        index = tmp_path / "out" / SCENES_INDEX
        with index.open() as f:
            row = next(csv.DictReader(f))
        old = {k: v for k, v in row.items() if k in ("scene", "status", "l2w_nc")}
        with index.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(old))
            w.writeheader()
            w.writerow(old)
        _, row = self._run(tmp_path, OK)
        assert row["status"] == "ok"
        assert row["ancillary_status"] == "default"


def test_yaml_option(tmp_path):
    raw = {"acolite": {"radcor": {"ancillary_on_failure": "error"}}}
    cfg = PipelineConfig._from_dict(raw)
    assert cfg.to_acolite_config().radcor.ancillary_on_failure == "error"
    raw["acolite"]["radcor"]["ancillary_on_failure"] = "ignore"
    with pytest.raises(ValueError, match="ancillary_on_failure"):
        PipelineConfig._from_dict(raw)


def test_env_file_of_the_working_folder_is_loaded(tmp_path, monkeypatch):
    """An editable install finds its own .env first: the one of the folder
    where the pipeline runs must be loaded too, and win."""
    import os

    from aquamatch.credentials import load_env

    (tmp_path / ".env").write_text("EARTHDATA_u=user\nEARTHDATA_p=secret\n")
    monkeypatch.chdir(tmp_path)
    with patch.dict(os.environ):
        load_env()
        assert find_earthdata_credentials(_exe(tmp_path)) == "environment"
        os.environ["EARTHDATA_u"] = "from the shell"
        load_env()
        assert os.environ["EARTHDATA_u"] == "from the shell"
