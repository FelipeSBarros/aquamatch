"""Field dates without scenes, selection per tile and scenes without SCL."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from aquamatch.sentinel_data import (
    _select_scenes,
    build_catalog,
    run_download,
    search_images,
)
from aquamatch.utils import analyze_temporal_opportunity, audit_downloads

from .conftest import _SCENE_ID, _make_catalog, _write_safe


def _img(tile, date="2025-08-01", delta=0, cloud=5):
    compact = date.replace("-", "")
    return {
        "id": f"S2A_MSIL1C_{compact}T134211_N0500_R124_T{tile}_{compact}T160000.SAFE",
        "datetime": f"{date}T13:42:11Z",
        "cloud_cover": cloud,
        "href": "s3://eodata/x",
        "delta_days": delta,
        "l2a_scl": [],
    }


def _build(tmp_path, rows, search):
    csv_file = tmp_path / "campaigns.csv"
    pd.DataFrame(rows, columns=["date", "longitud", "latitud", "s2_tile"]).to_csv(
        csv_file, index=False
    )
    out = tmp_path / "catalog.json"
    with patch("aquamatch.sentinel_data.search_images", side_effect=search):
        build_catalog(csv_file, out)
    return out, json.loads(out.read_text())


class TestDatesWithoutScenes:
    ROWS = [
        ("2025-08-01", -56.5, -32.85, "21HVD"),
        ("2025-09-01", -56.5, -32.85, "21HVD"),
    ]

    @staticmethod
    def _search(bbox, date, *a, **k):
        return [_img("21HVD")] if date == "2025-08-01" else []

    def test_every_field_date_is_in_the_catalog(self, tmp_path):
        _, data = _build(tmp_path, self.ROWS, self._search)
        assert [e["field_date"] for e in data] == ["2025-08-01", "2025-09-01"]
        assert data[1]["images_found"] == {
            "same_day": [],
            "previous": [],
            "posterior": [],
        }

    def test_availability_counts_the_empty_date(self, tmp_path):
        out, _ = _build(tmp_path, self.ROWS, self._search)
        df = analyze_temporal_opportunity(out, tmp_path / "f.png", max_delta_days=1)
        assert df["n_dates"].tolist() == [2, 2]
        assert df["availability"].tolist() == [50.0, 50.0]

    def test_date_whose_scenes_are_all_from_another_tile(self, tmp_path):
        _, data = _build(tmp_path, self.ROWS, lambda *a, **k: [_img("21HWD")])
        assert len(data) == 2
        assert all(not any(e["images_found"].values()) for e in data)

    def test_old_catalog_is_flagged(self, tmp_path, caplog):
        catalog = _make_catalog(tmp_path)  # no "locations" key
        analyze_temporal_opportunity(catalog, tmp_path / "f.png", max_delta_days=1)
        assert "without scenes" in caplog.text


class TestTwoTilesOnOneDate:
    ROWS = [
        ("2025-08-01", -56.5, -32.85, "21HVD"),
        ("2025-08-01", -55.9, -32.80, "21HWD"),
    ]

    def test_entry_keeps_tile_and_coordinates(self, tmp_path):
        _, data = _build(tmp_path, self.ROWS, lambda *a, **k: [_img("21HVD")])
        assert data[0]["locations"] == [
            {"s2_tile": "21HVD", "longitud": -56.5, "latitud": -32.85},
            {"s2_tile": "21HWD", "longitud": -55.9, "latitud": -32.80},
        ]

    def test_availability_per_date_and_tile(self, tmp_path):
        out, _ = _build(tmp_path, self.ROWS, lambda *a, **k: [_img("21HVD")])
        row = analyze_temporal_opportunity(
            out, tmp_path / "f.png", max_delta_days=0
        ).iloc[0]
        assert row["availability"] == 100.0  # the date has a scene...
        assert row["n_date_tiles"] == 2
        assert row["availability_date_tile"] == 50.0  # ...one tile does not

    def test_best_selects_one_scene_per_tile(self):
        images = {
            "same_day": [_img("21HVD"), _img("21HVD", cloud=9)],
            "previous": [_img("21HWD", "2025-07-31", 1)],
            "posterior": [],
        }
        ids = [i["id"] for i in _select_scenes(images, "best", max_per_date=1)]
        assert ids == [images["same_day"][0]["id"], images["previous"][0]["id"]]

    def test_flat_list_selects_one_scene_per_tile(self):
        images = [_img("21HVD"), _img("21HWD"), _img("21HVD", cloud=9)]
        assert _select_scenes(images, "best", max_per_date=1) == images[:2]


class TestSceneWithoutScl:
    def test_is_not_an_error(self, tmp_path):
        catalog = _make_catalog(tmp_path)  # its only scene has l2a_scl = None
        with patch("aquamatch.sentinel_data.download_product"):
            stats = run_download(catalog, tmp_path, download_scl=True, s3=MagicMock())
        assert stats["safe_downloaded"] == 1
        assert stats["errors"] == 0
        assert stats["scl_unavailable"] == 1
        assert stats["scl_downloaded"] == 0

    def test_audit_tells_unavailable_from_missing(self, tmp_path):
        catalog = _make_catalog(tmp_path)
        _write_safe(tmp_path / f"{_SCENE_ID}.SAFE")
        row = audit_downloads(catalog, tmp_path, download_scl=True).iloc[0]
        assert row["scl_issue"] == "unavailable"

        data = json.loads(catalog.read_text())
        data[0]["images_found"]["same_day"][0]["l2a_scl"] = "https://x/SCL.tif"
        catalog.write_text(json.dumps(data))
        row = audit_downloads(catalog, tmp_path, download_scl=True).iloc[0]
        assert row["scl_issue"] == "missing"

    def test_l2a_search_does_not_filter_by_cloud_cover(self):
        l1c = _img("21HVD")
        catalog = MagicMock()
        catalog.search.return_value = [
            {
                "id": l1c["id"],
                "properties": {"datetime": l1c["datetime"], "eo:cloud_cover": 5},
                "assets": {"data": {"href": "s3://x"}},
            }
        ]
        client = MagicMock()
        client.search.return_value.items.return_value = []
        search_images(None, "2025-08-01", 1, 10, catalog=catalog, client=client)
        assert "query" not in client.search.call_args.kwargs
