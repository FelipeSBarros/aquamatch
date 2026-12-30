"""Download of the MERRA-2 ancillary files, without network."""

from __future__ import annotations

import pytest
import requests

from aquamatch.ancillary import merra2_files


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
