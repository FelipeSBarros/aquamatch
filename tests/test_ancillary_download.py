"""Download of the MERRA-2 ancillary files, without network."""

from __future__ import annotations

from pathlib import Path

import pytest
import requests

from aquamatch.ancillary import _merra2_path, find_met_dir, merra2_files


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

    @pytest.mark.parametrize("name", ["scene.SAFE", _safe("20241323T134659")])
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
