"""The MERRA-2 download inside the pipeline: YAML, batch and ACOLITE."""

from __future__ import annotations

from pathlib import Path

import pytest

from aquamatch.acolite_spec import AcoliteConfig, IOConfig, RadCorConfig, S2Config
from aquamatch.ancillary import _merra2_path, merra2_files
from aquamatch.pipeline_config import PipelineConfig

from .conftest import _make_safe

SCENE = "S2A_MSIL1C_20240123T134659_N0510_R024_T21HVD_20240123T170000.SAFE"
OTHER = "S2B_MSIL1C_20240202T134659_N0510_R024_T21HVD_20240202T170000.SAFE"
FILES = merra2_files([SCENE])


class FakeAcolite:
    """``subprocess.run`` of an ACOLITE that, like the real one, needs in its
    ``met_dir`` the files of the acquisition hour and of the next one."""

    def __init__(self, tmp_path):
        self.root = tmp_path / "acolite_py_linux"
        (self.root / "config").mkdir(parents=True)
        (self.root / "config" / "config.txt").write_text("met_dir=$ACDIR/data/MET\n")
        self.exe = self.root / "acolite"
        self.exe.write_text("#!/bin/sh\n")
        self.met_dir = self.root / "data" / "MET"
        self.scenes: list = []

    def put(self, names, content):
        for name in names:
            path = _merra2_path(self.met_dir, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)

    def run(self, cmd, **_):
        if cmd[0] == "git":
            raise OSError
        settings = dict(
            line.split("=", 1)
            for line in Path(cmd[-1].split("=", 1)[1]).read_text().splitlines()
        )
        scene, out = Path(settings["inputfile"]), Path(settings["output"])
        self.scenes.append(scene.name)
        lines = []
        found = True
        for name in merra2_files([scene.name])[:2]:
            if _merra2_path(self.met_dir, name).is_file():
                lines.append(f"File {name} exists")
            else:
                found = False
                lines.append(f"Downloading file {name}")
                lines.append(f"Downloading file {name} failed")
        lines.append("default uoz: 0.30 uwv: 1.50 pressure: 1013.25")
        lines.append(
            "current uoz: 0.28 uwv: 2.31 pressure: 1002.10"
            if found
            else "current uoz: 0.30 uwv: 1.50 pressure: 1013.25"
        )
        log = out / f"acolite_run_20260101_00000{len(self.scenes)}_log_file.txt"
        log.write_text("".join(f"2026-01-01 00:00:00: {x}\n" for x in lines))
        for product in ("L1R", "L2R", "L2W"):
            (out / f"x_{product}.nc").write_bytes(b"")
        return type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()


@pytest.fixture
def acolite(tmp_path, monkeypatch):
    fake = FakeAcolite(tmp_path)
    monkeypatch.setattr("aquamatch.acolite_spec.subprocess.run", fake.run)
    monkeypatch.setattr("aquamatch.ancillary.time.sleep", lambda s: None)
    monkeypatch.setenv("NETRC", str(tmp_path / "no-netrc"))
    monkeypatch.delenv("EARTHDATA_u", raising=False)
    monkeypatch.delenv("EARTHDATA_p", raising=False)
    return fake


@pytest.fixture
def login(monkeypatch, acolite, nasa):
    monkeypatch.setenv("EARTHDATA_u", nasa.LOGIN[0])
    monkeypatch.setenv("EARTHDATA_p", nasa.LOGIN[1])


def _config(acolite, tmp_path, resolution=10, **radcor) -> AcoliteConfig:
    return AcoliteConfig(
        acolite_executable=str(acolite.exe),
        io=IOConfig(inputfile="", output=str(tmp_path / "out")),
        radcor=RadCorConfig(**radcor),
        s2=S2Config(s2_target_res=resolution),
    )


class TestOption:
    @pytest.mark.parametrize("raw, expected", [({}, True), ({"ancillary_download": False}, False)])
    def test_yaml(self, raw, expected):
        """A YAML of 0.2.1, without the key, downloads."""
        raw = {"acolite": {"radcor": {"ancillary_data": True, **raw}}}
        radcor = PipelineConfig._from_dict(raw).to_acolite_config().radcor
        assert radcor.ancillary_download is expected

    def test_template(self, tmp_path):
        import yaml
        from importlib import resources

        text = (
            resources.files("aquamatch")
            .joinpath("templates", "pipeline_config_template.yaml")
            .read_text()
        )
        assert yaml.safe_load(text)["acolite"]["radcor"]["ancillary_download"] is True

    def test_it_is_not_an_acolite_setting(self):
        cfg = AcoliteConfig(
            acolite_executable="acolite",
            io=IOConfig(inputfile="", output="out"),
            radcor=RadCorConfig(ancillary_download=True),
        )
        assert "ancillary_download" not in cfg.to_settings_dict()


@pytest.mark.parametrize("download", [True, False])
class TestWithoutCredentials:
    """``ancillary_on_failure: error`` stops the batch only when it matters."""

    def _run(self, acolite, tmp_path, download, scene=SCENE):
        cfg = _config(
            acolite, tmp_path, ancillary_on_failure="error", ancillary_download=download
        )
        return cfg.run_batch([_make_safe(tmp_path / "safe", scene)], tmp_path / "out")

    def test_goes_on_with_every_file_on_disk(self, acolite, nasa, tmp_path, download):
        acolite.put(FILES, nasa.content)
        (result,) = self._run(acolite, tmp_path, download)
        assert result["returncode"] == 0
        assert result["ancillary"]["status"] == "ok"
        assert nasa.requests == []

    @pytest.mark.parametrize("case", ["one missing", "one invalid", "no met_dir"])
    def test_stops_otherwise(self, acolite, nasa, tmp_path, download, case):
        acolite.put(FILES, nasa.content)
        if case == "one missing":
            _merra2_path(acolite.met_dir, FILES[1]).unlink()
        elif case == "one invalid":
            acolite.put(FILES[1:2], b"x")
        else:
            (acolite.root / "config" / "config.txt").unlink()
        with pytest.raises(ValueError, match="Earthdata"):
            self._run(acolite, tmp_path, download)
        assert acolite.scenes == []

    def test_stops_when_the_files_are_not_known(
        self, acolite, nasa, tmp_path, download
    ):
        with pytest.raises(ValueError, match="Earthdata"):
            self._run(acolite, tmp_path, download, scene="scene.SAFE")


@pytest.mark.usefixtures("login")
class TestBatch:
    def _run(self, cfg, tmp_path, scenes=(SCENE,), **kwargs):
        safes = [_make_safe(tmp_path / "safe", s) for s in scenes]
        return cfg.run_batch(safes, tmp_path / "out", **kwargs)

    def test_once_for_every_resolution(self, acolite, nasa, tmp_path):
        results = self._run(_config(acolite, tmp_path, [10, 20]), tmp_path)
        assert nasa.attempts == dict.fromkeys(FILES, 1)
        assert [r["ancillary"]["status"] for r in results] == ["ok", "ok"]

    @pytest.mark.parametrize(
        "radcor, kwargs",
        [
            ({}, {"dry_run": True}),
            ({}, {"scenes": ()}),
            ({"ancillary_data": False}, {}),
            ({"ancillary_download": False}, {}),
        ],
    )
    def test_nothing_to_download(self, acolite, nasa, tmp_path, radcor, kwargs):
        self._run(_config(acolite, tmp_path, **radcor), tmp_path, **kwargs)
        assert nasa.requests == []

    def test_only_pending_scenes(self, acolite, nasa, tmp_path):
        cfg = _config(acolite, tmp_path, ancillary_download=False)
        self._run(cfg, tmp_path)
        cfg = _config(acolite, tmp_path)
        self._run(cfg, tmp_path)
        assert nasa.requests == []
        self._run(cfg, tmp_path, scenes=(SCENE, OTHER))
        assert sorted(nasa.attempts) == merra2_files([OTHER])

    def test_scene_that_is_not_there(self, acolite, nasa, tmp_path):
        _config(acolite, tmp_path).run_batch([tmp_path / SCENE], tmp_path / "out")
        assert nasa.requests == []

    def test_pending_in_one_resolution(self, acolite, nasa, tmp_path):
        cfg = _config(acolite, tmp_path, [10], ancillary_download=False)
        self._run(cfg, tmp_path)
        assert (tmp_path / "out" / "res10").is_dir()
        self._run(_config(acolite, tmp_path, [10, 20]), tmp_path)
        assert sorted(nasa.attempts) == FILES
        assert len(acolite.scenes) == 2

    def test_reprocessing_asked_by_the_user(self, acolite, nasa, tmp_path):
        self._run(_config(acolite, tmp_path, ancillary_download=False), tmp_path)
        self._run(_config(acolite, tmp_path), tmp_path, skip_existing=False)
        assert sorted(nasa.attempts) == FILES

    def test_scene_with_defaults_is_recovered(self, acolite, nasa, tmp_path):
        self._run(_config(acolite, tmp_path, ancillary_download=False), tmp_path)
        cfg = _config(acolite, tmp_path, ancillary_on_failure="error")
        (result,) = self._run(cfg, tmp_path)
        assert result["ancillary"]["status"] == "ok"

    def test_missing_file_does_not_stop_the_batch(
        self, acolite, nasa, tmp_path, caplog
    ):
        nasa.answers[FILES[0]] = [404]
        results = self._run(
            _config(acolite, tmp_path), tmp_path, scenes=(SCENE, OTHER)
        )
        assert [r["ancillary"]["status"] for r in results] == ["default", "ok"]
        assert FILES[0] in caplog.text
