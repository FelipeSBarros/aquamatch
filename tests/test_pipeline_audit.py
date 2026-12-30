"""The YAML ``audit`` section: availability and integrity reports."""

from __future__ import annotations

import json
from unittest.mock import patch

import pandas as pd
import pytest

import aquamatch
from aquamatch.pipeline_config import PipelineConfig

from .conftest import _SCENE_ID, _make_catalog, _write_safe

OTHER = _SCENE_ID.replace("20240315T135111", "20240314T135111")


def _config(tmp_path, **audit):
    catalog = _make_catalog(tmp_path)
    data = json.loads(catalog.read_text())
    img = data[0]["images_found"]["same_day"][0]
    data[0]["images_found"]["previous"] = [{**img, "id": OTHER, "delta_days": 1}]
    data[0]["locations"] = [{"s2_tile": "21HUD", "longitud": -57.0, "latitud": -33.0}]
    data.append(
        {
            "field_date": "2024-05-01",
            "locations": data[0]["locations"],
            "images_found": {"same_day": [], "previous": [], "posterior": []},
        }
    )
    catalog.write_text(json.dumps(data))
    return PipelineConfig._from_dict(
        {
            "insitu": {"enabled": False},
            "sentinel": {"catalog_json": str(catalog), "time_delta": 3},
            "download": {
                "catalog_json": str(catalog),
                "output_dir": str(tmp_path / "downloads"),
                "download_scl": False,
            },
            "acolite": {"enabled": False},
            "tiles": {"21HUD": {"limit": [-34.2, -56.8, -33.0, -55.1]}},
            "audit": {"output_dir": str(tmp_path / "audit"), **audit},
        }
    )


def _run(cfg, **kwargs):
    with patch("aquamatch.sentinel_data.build_catalog"), patch(
        "aquamatch.sentinel_data.run_download"
    ):
        return cfg.run(**kwargs)


def test_reports_are_written(tmp_path):
    _write_safe(tmp_path / "downloads" / f"{_SCENE_ID}.SAFE")
    summary = _run(_config(tmp_path, enabled=True))
    out = tmp_path / "audit"

    opportunity = pd.read_csv(out / "temporal_opportunity.csv")
    assert opportunity["delta_days"].tolist() == [0, 1, 2, 3]  # sentinel.time_delta
    assert opportunity["availability"].tolist() == [50.0] * 4
    assert (out / "temporal_opportunity.png").is_file()

    downloads = pd.read_csv(out / "downloads_audit.csv").set_index("scene_id")
    assert downloads.loc[_SCENE_ID, "selected"]
    assert downloads.loc[_SCENE_ID, "all_downloaded"]
    assert not downloads.loc[OTHER, "selected"]
    assert not downloads.loc[OTHER, "all_downloaded"]

    audit = summary["audit"]
    assert audit["status"] == "ok"
    assert audit["downloads"]["n_selected"] == 1
    assert audit["downloads"]["n_selected_incomplete"] == 0


def test_incomplete_selected_scene_is_reported(tmp_path, caplog):
    summary = _run(_config(tmp_path, enabled=True))
    assert summary["audit"]["downloads"]["n_selected_incomplete"] == 1
    assert _SCENE_ID in caplog.text


def test_configuration_and_versions_are_saved(tmp_path):
    cfg = _config(tmp_path, enabled=True, max_delta_days=1)
    _run(cfg)
    info = json.loads((tmp_path / "audit" / "run_info.json").read_text())
    assert info["aquamatch_version"].startswith(aquamatch.__version__)
    assert "acolite_version" in info and "python_version" in info
    assert info["audit"]["downloads"]["n_selected"] == 1
    # the saved YAML is a valid configuration equal to the one that ran
    assert PipelineConfig.from_yaml(tmp_path / "audit" / "run_config.yaml") == cfg


def test_disabled_by_default(tmp_path):
    summary = _run(_config(tmp_path))
    assert summary["audit"] == {"status": "skipped"}
    assert not (tmp_path / "audit").exists()


def test_dry_run_writes_nothing(tmp_path):
    summary = _run(_config(tmp_path, enabled=True), dry_run=True)
    assert summary["audit"] == {"status": "dry_run"}
    assert not (tmp_path / "audit").exists()


def test_reports_need_a_catalog(tmp_path):
    cfg = _config(tmp_path, enabled=True)
    (tmp_path / "catalog.json").unlink()
    audit = _run(cfg)["audit"]
    assert audit["status"] == "error"
    assert (tmp_path / "audit" / "run_info.json").is_file()


def test_unknown_key_is_rejected():
    with pytest.raises(ValueError, match="audit"):
        PipelineConfig._from_dict({"audit": {"enable": True}, "acolite": {"enabled": False}})
