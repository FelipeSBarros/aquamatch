"""
Tests for L2W product validation, multi-resolution ACOLITE runs, output
formats (NetCDF and/or GeoTIFF), the mapping to real ACOLITE settings keys
and the per-resolution scenes index.
"""

from __future__ import annotations

import csv
from pathlib import Path
from unittest.mock import patch

import pytest

from aquamatch.acolite_spec import (
    AcoliteConfig,
    GlintConfig,
    IOConfig,
    L2WConfig,
    OutputConfig,
    S2Config,
    NO_OUTPUT_RETURNCODE,
    SCENES_INDEX,
    is_scene_processed,
    write_scenes_index,
)
from aquamatch.datacube import derived_resolution
from aquamatch.l2w_products import (
    InvalidL2WParameterError,
    find_parameter_labels,
    is_valid_name,
    load_valid_names,
    parse_not_computed,
    validate_l2w_parameters,
)
from aquamatch.pipeline_config import PipelineConfig

_SAFE_NAME = "S2A_MSIL1C_20250801T101031_N0500_R024_T21HUD_20230919T094731.SAFE"

# Keys of ACOLITE 20260421 config/defaults.txt (+ CLI keys) that AquaMatch
# may write. Any settings key outside this set is ignored by ACOLITE.
_ACOLITE_KEYS = {
    "inputfile", "output", "limit", "polygon", "polygon_clip",
    "atmospheric_correction_method", "dsf_tile_dimensions",
    "dsf_min_tile_cover", "ancillary_data", "uoz_default", "uwv_default",
    "pressure_default", "tact_run", "tact_emissivity", "tact_reanalysis",
    "dsf_residual_glint_correction", "dsf_residual_glint_correction_method",
    "glint_mask_rhos_wave", "glint_mask_rhos_threshold", "l2w_parameters",
    "l2w_mask", "l2w_mask_negative_rhow", "l2w_mask_cirrus",
    "l2w_mask_high_toa", "l2w_mask_high_toa_threshold", "output_rhorc",
    "l2w_mask_wave", "l2w_mask_threshold", "l2w_mask_cirrus_threshold",
    "l2w_mask_smooth", "l2w_mask_smooth_sigma", "l2w_export_geotiff",
    "l2w_delete_netcdf", "l1r_delete_netcdf", "l2r_delete_netcdf",
    "l2r_export_geotiff", "export_geotiff_coordinates",
    "export_cloud_optimized_geotiff", "netcdf_compression",
    "netcdf_compression_level", "rgb_rhot", "rgb_rhos", "output_xy",
    "output_geometry", "copy_datasets", "s2_target_res", "merge_tiles",
    "merge_full_tiles", "extend_region", "geometry_type", "geometry_res",
    "blackfill_skip", "blackfill_max", "blackfill_wave", "dsf_aot_estimate",
    "dsf_spectrum_option", "dsf_nbands", "dsf_nbands_fit", "dsf_filter_rhot",
    "dsf_filter_percentile", "dsf_smooth_aot", "dsf_write_aot_550", "dsf_fixed_aot",
    "dsf_aot_most_common_model", "dsf_allow_lut_boundaries",
    "dsf_min_tile_aot", "dsf_max_tile_aot", "reproject_outputs",
    "output_projection_epsg", "output_projection_resolution",
    "output_projection_resampling_method",
}


def _cfg(tmp_path, **kwargs) -> AcoliteConfig:
    exe = tmp_path / "acolite"
    exe.write_text("#!/bin/sh\n")
    return AcoliteConfig(
        acolite_executable=str(exe),
        io=IOConfig(inputfile="", output=str(tmp_path / "out")),
        **kwargs,
    )


def _fake_acolite_install(tmp_path, labels: str) -> Path:
    root = tmp_path / "acolite_py_linux_20260421.0" / "acolite_py_linux"
    (root / "config").mkdir(parents=True)
    (root / "config" / "parameter_labels.txt").write_text(labels)
    exe = root / "acolite"
    exe.write_text("#!/bin/sh\n")
    return exe


# ---------------------------------------------------------------------------
# l2w_products
# ---------------------------------------------------------------------------


class TestL2WValidation:
    def test_bundled_snapshot_used_without_install(self):
        names, source = load_valid_names("/does/not/exist/acolite")
        assert "bundled" in source
        assert "ndci" in names and "Rrs_*" in names

    def test_wildcards_and_aliases_are_valid(self):
        validate_l2w_parameters(
            ["Rrs_*", "rhow_*", "ndci", "t_nechad", "spm_nechad", "chl_re_mishra"]
        )

    def test_concrete_band_matches_wildcard(self):
        names, _ = load_valid_names(None)
        assert is_valid_name("Rrs_665", names)
        assert is_valid_name("TUR_Nechad2009_665", names)

    def test_case_insensitive(self):
        validate_l2w_parameters(["NDCI", "rrs_*", "tur_nechad2016"])

    @pytest.mark.parametrize("bad", ["chl_re", "aphy_443", "ndwi"])
    def test_names_acolite_skipped_in_2025_run_are_rejected(self, bad):
        with pytest.raises(InvalidL2WParameterError, match=bad):
            validate_l2w_parameters(["ndci", bad])

    def test_error_suggests_close_names(self):
        with pytest.raises(InvalidL2WParameterError, match="chl_re_mishra"):
            validate_l2w_parameters(["chl_re"])

    def test_labels_found_next_to_symlinked_executable(self, tmp_path):
        exe = _fake_acolite_install(tmp_path, "header=parameter\nmy_par,0,1\n")
        dist = exe.parent / "dist" / "acolite"
        dist.mkdir(parents=True)
        (dist / "acolite").write_text("")
        exe.unlink()
        exe.symlink_to(dist / "acolite")
        assert find_parameter_labels(exe) == exe.parent / "config" / "parameter_labels.txt"
        validate_l2w_parameters(["my_par"], exe)
        with pytest.raises(InvalidL2WParameterError):
            validate_l2w_parameters(["ndci"], exe)  # not in this install

    def test_parse_not_computed(self, tmp_path):
        log = tmp_path / "acolite_run_x_log_file.txt"
        log.write_text(
            "2026: Parameter chl_re not computed\n"
            "2026: Parameter ndwi not computed\n"
            "2026: Parameter chl_re not computed\n"
        )
        assert parse_not_computed(log) == ["chl_re", "ndwi"]
        assert parse_not_computed(None) == []


# ---------------------------------------------------------------------------
# Settings keys
# ---------------------------------------------------------------------------


class TestSettingsKeys:
    def test_all_written_keys_exist_in_acolite(self, tmp_path):
        cfg = _cfg(tmp_path)
        cfg.radcor.ancillary_data = False
        cfg.tact.tact_run = True
        cfg.dsf.dsf_filter_rhot = True
        cfg.dsf.dsf_fixed_aot = 0.1
        cfg.reproject.reproject_outputs = True
        cfg.reproject.output_projection_epsg = 32721
        cfg.reproject.output_projection_resolution = 20.0
        cfg.io = IOConfig(inputfile="", output="o", limit=(-33, -57, -32, -56))
        unknown = set(cfg.to_settings_dict()) - _ACOLITE_KEYS
        assert not unknown, f"keys ACOLITE does not know: {sorted(unknown)}"

    def test_legacy_glint_method_mapped(self):
        assert GlintConfig(glint_method="vanhellemont2019").glint_method.value == "default"

    def test_invalid_glint_method_rejected(self):
        with pytest.raises(ValueError, match="glint_method"):
            GlintConfig(glint_method="hedley")

    def test_exp_processor(self, tmp_path):
        cfg = _cfg(tmp_path)
        cfg.radcor.aerosol_correction = "exp"
        assert cfg.to_settings_dict()["atmospheric_correction_method"] == "exponential"


# ---------------------------------------------------------------------------
# Output formats
# ---------------------------------------------------------------------------


class TestFormats:
    @pytest.mark.parametrize(
        "formats, export, delete",
        [
            (["netcdf"], "false", "false"),
            (["geotiff"], "true", "true"),
            (["netcdf", "geotiff"], "true", "false"),
        ],
    )
    def test_settings(self, tmp_path, formats, export, delete):
        cfg = _cfg(tmp_path, output_format=OutputConfig(formats=formats))
        s = cfg.to_settings_dict()
        assert s["l2w_export_geotiff"] == export
        assert s["l2w_delete_netcdf"] == delete

    @pytest.mark.parametrize("formats", [[], ["tif"], ["netcdf", "zarr"]])
    def test_invalid_formats(self, formats):
        with pytest.raises(ValueError):
            OutputConfig(formats=formats).validate()

    def test_keep_intermediate(self, tmp_path):
        cfg = _cfg(tmp_path, output_format=OutputConfig(keep_l1r=False))
        s = cfg.to_settings_dict()
        assert s["l1r_delete_netcdf"] == "true"
        assert s["l2r_delete_netcdf"] == "false"

    def _scene(self, tmp_path, files):
        d = tmp_path / "scene"
        d.mkdir()
        for f in files:
            (d / f).write_bytes(b"")
        return d

    def test_processed_geotiff_only(self, tmp_path):
        cfg = _cfg(
            tmp_path,
            output_format=OutputConfig(formats=["geotiff"], keep_l1r=False),
        )
        d = self._scene(tmp_path, ["x_L2R.nc", "x_L2W_Rrs_665.tif"])
        assert is_scene_processed(d, cfg)

    def test_not_processed_when_tif_missing(self, tmp_path):
        cfg = _cfg(tmp_path, output_format=OutputConfig(formats=["netcdf", "geotiff"]))
        d = self._scene(tmp_path, ["x_L1R.nc", "x_L2R.nc", "x_L2W.nc"])
        assert not is_scene_processed(d, cfg)


# ---------------------------------------------------------------------------
# ACOLITE exits 0 without writing products
# ---------------------------------------------------------------------------


class TestNoOutputIsError:
    """ACOLITE returns 0 when it does not recognize the input (e.g. a .SAFE
    without MTD_MSIL1C.xml); the scene must not be recorded as ok."""

    def _execute(self, tmp_path, files):
        cfg = _cfg(tmp_path)
        cfg.io = IOConfig(inputfile=str(tmp_path / _SAFE_NAME), output=str(tmp_path / "out"))
        out = Path(cfg.io.output)
        out.mkdir(parents=True)
        for f in files:
            (out / f).write_bytes(b"")
        done = type("P", (), {"returncode": 0, "stdout": "", "stderr": ""})()
        with patch("aquamatch.acolite_spec.subprocess.run", return_value=done):
            return cfg, cfg._execute(out / "acolite_settings.txt")

    def test_no_products_is_error(self, tmp_path):
        cfg, r = self._execute(tmp_path, [])
        assert r["returncode"] == NO_OUTPUT_RETURNCODE
        assert r["acolite_returncode"] == 0
        assert "l2w" in r["error"]
        write_scenes_index(tmp_path, [r], cfg)
        with open(tmp_path / SCENES_INDEX) as fh:
            assert next(csv.DictReader(fh))["status"] == "error"

    def test_products_present_is_ok(self, tmp_path):
        _, r = self._execute(tmp_path, ["x_L1R.nc", "x_L2R.nc", "x_L2W.nc"])
        assert r["returncode"] == 0
        assert r["error"] is None


# ---------------------------------------------------------------------------
# Multi-resolution
# ---------------------------------------------------------------------------


class TestMultiResolution:
    def test_validate(self):
        S2Config(s2_target_res=[10, 20]).validate()
        with pytest.raises(ValueError):
            S2Config(s2_target_res=[10, 15]).validate()
        with pytest.raises(ValueError):
            S2Config(s2_target_res=[20, 20]).validate()
        with pytest.raises(ValueError):
            S2Config(s2_target_res=[]).validate()

    def test_settings_dict_requires_single_resolution(self, tmp_path):
        cfg = _cfg(tmp_path, s2=S2Config(s2_target_res=[10, 20]))
        with pytest.raises(ValueError, match="for_resolution"):
            cfg.to_settings_dict()
        assert cfg.for_resolution(20).to_settings_dict()["s2_target_res"] == "20"
        assert "10,20" in repr(cfg)

    def _run(self, tmp_path, s2_target_res, existing=()):
        safe = tmp_path / "safe" / _SAFE_NAME
        safe.mkdir(parents=True)
        out = tmp_path / "out"
        stem = Path(_SAFE_NAME).stem
        for r in existing:
            d = out / f"res{r}" / stem
            d.mkdir(parents=True)
            for f in ("x_L1R.nc", "x_L2R.nc", "x_L2W.nc"):
                (d / f).write_bytes(b"")
        cfg = _cfg(tmp_path, s2=S2Config(s2_target_res=s2_target_res))
        seen = []

        def fake_execute(self_cfg, settings_path):
            text = Path(settings_path).read_text()
            seen.append((Path(settings_path).parent, text))
            return {
                "returncode": 0, "log_file": None, "l2w_file": None,
                "l2w_not_computed": ["slh"], "stdout": "", "stderr": "",
                "inputfile": self_cfg.io.inputfile,
                "output_dir": Path(self_cfg.io.output),
            }

        with patch.object(AcoliteConfig, "_execute", fake_execute):
            results = cfg.run_batch([safe], base_output=out, skip_existing=True)
        return out, stem, results, seen

    def test_one_run_per_resolution_in_res_folders(self, tmp_path):
        out, stem, results, seen = self._run(tmp_path, [10, 20])
        assert [r["s2_target_res"] for r in results] == [10, 20]
        assert [p for p, _ in seen] == [out / "res10" / stem, out / "res20" / stem]
        assert "s2_target_res=10\n" in seen[0][1]
        assert "s2_target_res=20\n" in seen[1][1]

    def test_skip_existing_is_per_resolution(self, tmp_path):
        out, stem, results, seen = self._run(tmp_path, [10, 20], existing=(10,))
        assert results[0]["skipped_existing"] is True
        assert [p for p, _ in seen] == [out / "res20" / stem]

    def test_single_int_keeps_flat_layout(self, tmp_path):
        out, stem, results, seen = self._run(tmp_path, 20)
        assert [p for p, _ in seen] == [out / stem]
        assert (out / SCENES_INDEX).exists()

    def test_scenes_index_per_resolution(self, tmp_path):
        out, stem, _, _ = self._run(tmp_path, [10, 20])
        for r in (10, 20):
            with (out / f"res{r}" / SCENES_INDEX).open() as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 1
            row = rows[0]
            assert row["scene"] == stem
            assert row["s2_target_res"] == str(r)
            assert row["tile"] == "21HUD"
            assert row["acquisition_date"] == "2025-08-01"
            assert row["status"] == "ok"
            assert row["l2w_not_computed"] == "slh"

    def test_invalid_l2w_parameter_stops_batch(self, tmp_path):
        cfg = _cfg(tmp_path, l2w=L2WConfig(l2w_parameters=["chl_re"]))
        with pytest.raises(InvalidL2WParameterError):
            cfg.run_batch([], base_output=tmp_path / "out")


# ---------------------------------------------------------------------------
# PipelineConfig (YAML)
# ---------------------------------------------------------------------------


def _yaml(tmp_path, acolite_block: str) -> Path:
    p = tmp_path / "c.yaml"
    p.write_text("acolite:\n  enabled: true\n  acolite_executable: /x/acolite\n" + acolite_block)
    return p


class TestPipelineYaml:
    def test_invalid_parameter_fails_on_load(self, tmp_path):
        p = _yaml(tmp_path, "  l2w:\n    l2w_parameters: [ndci, aphy_443]\n")
        with pytest.raises(InvalidL2WParameterError, match="aphy_443"):
            PipelineConfig.from_yaml(p)

    def test_disabled_acolite_not_validated(self, tmp_path):
        p = tmp_path / "c.yaml"
        p.write_text("acolite:\n  enabled: false\n  l2w:\n    l2w_parameters: [chl_re]\n")
        PipelineConfig.from_yaml(p)

    def test_resolution_list_and_formats(self, tmp_path):
        p = _yaml(
            tmp_path,
            "  s2:\n    s2_target_res: [10, 20]\n"
            "  output_format:\n    formats: [netcdf, geotiff]\n",
        )
        cfg = PipelineConfig.from_yaml(p)
        ac = cfg.to_acolite_config()
        assert ac.s2.resolutions == [10, 20]
        assert ac.output_format.formats == ["netcdf", "geotiff"]

    def test_invalid_format_fails_on_load(self, tmp_path):
        p = _yaml(tmp_path, "  output_format:\n    formats: [tif]\n")
        with pytest.raises(ValueError, match="format"):
            PipelineConfig.from_yaml(p)

    def test_datacube_needs_netcdf(self, tmp_path):
        p = _yaml(
            tmp_path,
            "  output_format:\n    formats: [geotiff]\n"
            "  datacube:\n    enabled: true\n",
        )
        with pytest.raises(ValueError, match="netcdf"):
            PipelineConfig.from_yaml(p)

    def test_deprecated_keys_warn_and_map(self, tmp_path, caplog):
        p = _yaml(
            tmp_path,
            "  glint:\n    glint_method: vanhellemont2019\n    glint_threshold: 0.01\n"
            "  l2w:\n    l2w_mask_negative_rhos: false\n    output_rhos: true\n"
            "  output_format:\n    export_geotiff: true\n    l2w_export_geotiff: true\n"
            "  radcor:\n    dsf_path_reflectance: tiled\n",
        )
        with caplog.at_level("WARNING"):
            cfg = PipelineConfig.from_yaml(p)
        assert cfg.acolite.l2w.l2w_mask_negative_rhow is False
        assert cfg.acolite.output_format.formats == ["netcdf", "geotiff"]
        ac = cfg.to_acolite_config()
        assert ac.glint.glint_method.value == "default"
        assert "deprecated" in caplog.text

    def test_low_memory_key_is_deprecated(self, tmp_path, caplog):
        p = _yaml(tmp_path, "  low_memory: true\n")
        with caplog.at_level("WARNING"):
            cfg = PipelineConfig.from_yaml(p)
        assert not hasattr(cfg.acolite, "low_memory")
        assert "low_memory" in caplog.text and "deprecated" in caplog.text

    def test_dsf_write_aot_550_reaches_settings(self, tmp_path):
        p = _yaml(tmp_path, "  dsf:\n    dsf_write_aot_550: true\n")
        ac = PipelineConfig.from_yaml(p).to_acolite_config()
        assert ac.to_settings_dict()["dsf_write_aot_550"] == "true"
        p2 = _yaml(tmp_path, "")
        ac2 = PipelineConfig.from_yaml(p2).to_acolite_config()
        assert ac2.to_settings_dict()["dsf_write_aot_550"] == "false"

    def test_datacube_jobs_per_resolution(self, tmp_path):
        p = _yaml(tmp_path, "  s2:\n    s2_target_res: [10, 20]\n")
        cfg = PipelineConfig.from_yaml(p)
        jobs = cfg._datacube_jobs()
        assert [j[0] for j in jobs] == [10, 20]
        assert jobs[1][1] == Path("data/acolite_output/res20")
        assert cfg._datacube_path("21HVD", 20) == Path(
            "data/l2w_datacube_21HVD_res20.zarr"
        )

    def test_derived_datacube_resolution(self):
        assert derived_resolution("EPSG:32721", 20) == 20.0
        deg = derived_resolution("EPSG:4326", 20)
        assert 0.00017 < deg < 0.00019

    def test_template_products_all_valid(self, tmp_path):
        out = PipelineConfig.generate(tmp_path / "t.yaml")
        cfg = PipelineConfig.from_yaml(out)
        params = cfg.acolite.l2w.l2w_parameters
        assert {"Rrs_*", "rhow_*", "ndci"} <= set(params)
