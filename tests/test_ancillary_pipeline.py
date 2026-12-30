"""The MERRA-2 download inside the pipeline: YAML, batch and ACOLITE."""

from __future__ import annotations

import pytest

from aquamatch.acolite_spec import AcoliteConfig, IOConfig, RadCorConfig
from aquamatch.pipeline_config import PipelineConfig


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
