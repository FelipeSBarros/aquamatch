"""
pipeline_config.py
==================
YAML-driven pipeline configuration for the aquamatch workflow.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field, fields, asdict
from importlib import resources
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

VALID_DOWNLOAD_STRATEGIES = {"best", "all", "same_day", "previous", "posterior"}

# YAML keys of AquaMatch <= 0.1.7 that never reached ACOLITE (they were
# written to the settings file under names ACOLITE does not know, so ACOLITE
# ignored them). They are accepted with a warning and either renamed or
# dropped. ``None`` = dropped.
_DEPRECATED_KEYS: dict[str, dict[str, Optional[str]]] = {
    "acolite": {
        # Never had an effect; removed in 0.2.0 (no ACOLITE memory saving).
        "low_memory": None,
    },
    "acolite.radcor": {
        "dsf_path_reflectance": None,  # same role as acolite.dsf.dsf_aot_estimate
    },
    "acolite.glint": {
        "glint_threshold": None,
        "glint_mask_rhos": None,
    },
    "acolite.l2w": {
        "l2w_mask_negative_rhos": "l2w_mask_negative_rhow",
        "l2w_mask_water_expr": None,
        "output_rhos": None,  # request rhos_* in l2w_parameters instead
    },
    "acolite.output_format": {
        "export_geotiff": None,  # use l2r_export_geotiff
        "map_rgb_maxrange": None,
        "l2w_export_geotiff": "formats",  # true -> 'geotiff' in formats
    },
}


def _apply_deprecations(raw: dict, context: str) -> dict:
    rules = _DEPRECATED_KEYS.get(context, {})
    if not raw or not rules:
        return raw
    raw = dict(raw)
    for old, new in rules.items():
        if old not in raw:
            continue
        value = raw.pop(old)
        if new is None:
            logger.warning(
                f"[{context}] '{old}' is deprecated and ignored: ACOLITE has no "
                "such setting (it never had an effect). Remove it from the YAML."
            )
        elif new == "formats":
            formats = list(raw.get("formats") or ["netcdf"])
            if value and "geotiff" not in formats:
                formats.append("geotiff")
            raw["formats"] = formats
            logger.warning(
                f"[{context}] 'l2w_export_geotiff' is deprecated; use "
                f"formats: {formats}."
            )
        else:
            raw.setdefault(new, value)
            logger.warning(f"[{context}] '{old}' is deprecated; renamed to '{new}'.")
    return raw


@dataclass
class InsituSection:
    enabled: bool = True
    stations_path: str = "data/original_data/estaciones-seleccionadas.xlsx"
    campaigns_path: str = "data/original_data/campaigns_sample.xlsx"
    output_campaigns_csv: str = "data/monitoring_data/campaigns_organized.csv"
    output_unique_csv: str = "data/monitoring_data/campaigns_unique_data.csv"
    skip_clean: bool = False


@dataclass
class SentinelSection:
    enabled: bool = True
    catalog_json: str = "data/sentinel_downloads/sentinel_catalog.json"
    csv: str = "data/monitoring_data/campaigns_unique_data.csv"
    time_delta: int = 1
    cloud_cover: int = 10


@dataclass
class DownloadSection:
    enabled: bool = True
    output_dir: str = "data/sentinel_downloads"
    catalog_json: str = "data/sentinel_downloads/sentinel_catalog.json"
    strategy: str = "best"
    max_per_date: int = 1
    max_cloud_cover: Optional[int] = None
    download_scl: bool = True


@dataclass
class SclSection:
    use_scl: bool = True
    min_area_m2: float = 5_000.0
    simplify_tolerance: float = 20.0
    buffer_m: float = 0.0
    build_polygon_datacube: bool = False
    polygon_datacube_path: str = "data/water_polygons.gpkg"
    polygon_datacube_overwrite: bool = False


@dataclass
class AcoliteIOSection:
    output: str = "data/acolite_output"
    safe_dir: str = "data/sentinel_downloads"
    scl_dir: str = "data/sentinel_downloads/scl"
    limit: Optional[list[float]] = None


@dataclass
class AcoliteRadCorSection:
    aerosol_correction: str = "dsf"
    dsf_tile_dimensions: list[int] = field(default_factory=lambda: [120, 120])
    dsf_minimum_tile_cover: float = 0.10
    ancillary_data: bool = True
    uoz: float = 0.3
    uwv: float = 1.5
    pressure: float = 1013.25
    ancillary_download: bool = True
    ancillary_on_failure: str = "warn"


@dataclass
class AcoliteGlintSection:
    glint_correction: bool = True
    glint_method: str = "default"
    glint_mask_rhos_wave: int = 1600
    glint_mask_rhos_threshold: float = 0.05


@dataclass
class AcoliteL2WSection:
    l2w_parameters: list[str] = field(
        default_factory=lambda: [
            "Rrs_*",
            "rhow_*",
            "t_nechad",
            "spm_nechad",
            "chl_oc3",
            "chl_re_mishra",
            "ndci",
            "fai",
            "ndvi",
        ]
    )
    l2w_mask: bool = True
    l2w_mask_negative_rhow: bool = True
    l2w_mask_cirrus: bool = True
    l2w_mask_high_toa: bool = True
    l2w_mask_high_toa_threshold: float = 0.3
    output_rhorc: bool = False
    l2w_mask_wave: int = 1600
    l2w_mask_threshold: float = 0.0215
    l2w_mask_cirrus_threshold: float = 0.005
    l2w_mask_smooth: bool = True
    l2w_mask_smooth_sigma: int = 3


@dataclass
class AcoliteOutputSection:
    formats: list[str] = field(default_factory=lambda: ["netcdf"])
    keep_l1r: bool = True
    keep_l2r: bool = True
    l2r_export_geotiff: bool = False
    export_geotiff_coordinates: bool = False
    export_cloud_optimized_geotiff: bool = False
    netcdf_compression: bool = True
    netcdf_compression_level: int = 4
    map_rgb: bool = False
    output_xy: bool = False
    output_geometry: bool = True
    copy_datasets: str = "lon,lat,rhot_*"


@dataclass
class AcoliteS2Section:
    s2_target_res: Any = 10  # int, or a list such as [10, 20]
    merge_tiles: bool = False
    merge_full_tiles: bool = False
    extend_region: bool = False
    geometry_type: str = "grids_footprint"
    geometry_res: int = 60
    blackfill_skip: bool = True
    blackfill_max: float = 1.0
    blackfill_wave: int = 1600


@dataclass
class AcoliteDsfSection:
    dsf_aot_estimate: str = "tiled"
    dsf_spectrum_option: str = "intercept"
    dsf_nbands: int = 2
    dsf_nbands_fit: int = 2
    dsf_filter_rhot: bool = False
    dsf_filter_percentile: int = 50
    dsf_smooth_aot: bool = False
    dsf_write_aot_550: bool = False
    dsf_fixed_aot: Optional[float] = None
    dsf_aot_most_common_model: bool = True
    dsf_allow_lut_boundaries: bool = False
    dsf_min_tile_aot: float = 0.01
    dsf_max_tile_aot: float = 1.20


@dataclass
class AcoliteReprojectSection:
    reproject_outputs: bool = False
    output_projection_epsg: Optional[int] = None
    output_projection_resolution: Optional[float] = None
    output_projection_resampling_method: str = "bilinear"


@dataclass
class DatacubeSection:
    enabled: bool = False
    output_path: str = "data/l2w_datacube.zarr"
    variables: Optional[list[str]] = None
    # None = native UTM grid of each tile, without resampling.
    target_crs: Optional[str] = None
    # None = pixel size of the scenes (converted to degrees for a geographic
    # target_crs); a number forces that grid spacing.
    target_resolution: Optional[float] = None
    overwrite_date: bool = False
    zarr_chunks: dict = field(default_factory=lambda: {"time": 1, "y": 512, "x": 512})


@dataclass
class AcoliteSection:
    enabled: bool = True
    acolite_executable: str = "/path/to/acolite/acolite.py"
    continue_on_error: bool = True
    skip_existing: bool = True
    io: AcoliteIOSection = field(default_factory=AcoliteIOSection)
    radcor: AcoliteRadCorSection = field(default_factory=AcoliteRadCorSection)
    glint: AcoliteGlintSection = field(default_factory=AcoliteGlintSection)
    l2w: AcoliteL2WSection = field(default_factory=AcoliteL2WSection)
    output_format: AcoliteOutputSection = field(default_factory=AcoliteOutputSection)
    scl: SclSection = field(default_factory=SclSection)
    s2: AcoliteS2Section = field(default_factory=AcoliteS2Section)
    dsf: AcoliteDsfSection = field(default_factory=AcoliteDsfSection)
    reproject: AcoliteReprojectSection = field(default_factory=AcoliteReprojectSection)
    datacube: DatacubeSection = field(default_factory=DatacubeSection)


@dataclass
class AuditSection:
    enabled: bool = False
    output_dir: str = "data/audit"
    # None = sentinel.time_delta (no scene was searched beyond it)
    max_delta_days: Optional[int] = None
    verify_checksum: bool = False


@dataclass
class TileEntry:
    polygon: Optional[str] = None
    limit: Optional[list[float]] = None

    def validate(self, tile_id: str = "") -> None:
        context = f" (tile {tile_id!r})" if tile_id else ""

        if self.polygon is not None and self.limit is not None:
            raise ValueError(
                f"TileEntry{context}: specify either 'polygon' or 'limit', not both."
            )

        if self.limit is not None:
            if len(self.limit) != 4:
                raise ValueError(
                    f"TileEntry{context}: 'limit' must contain exactly 4 values "
                    f"[south, west, north, east], got {len(self.limit)}."
                )
            s, w, n, e = self.limit
            if s >= n:
                raise ValueError(
                    f"TileEntry{context}: limit south ({s}) must be < north ({n})."
                )
            if w >= e:
                raise ValueError(
                    f"TileEntry{context}: limit west ({w}) must be < east ({e})."
                )
            if not (-90 <= s <= 90 and -90 <= n <= 90):
                raise ValueError(
                    f"TileEntry{context}: latitude values must be in [-90, 90]."
                )
            if not (-180 <= w <= 180 and -180 <= e <= 180):
                raise ValueError(
                    f"TileEntry{context}: longitude values must be in [-180, 180]."
                )


@dataclass
class TilesSection:
    entries: dict[str, TileEntry] = field(default_factory=dict)

    def get(self, tile_id: str) -> Optional[TileEntry]:
        return self.entries.get(tile_id)

    def validate(self) -> None:
        for tile_id, entry in self.entries.items():
            entry.validate(tile_id=tile_id)

    @classmethod
    def from_dict(cls, raw: dict) -> "TilesSection":
        entries: dict[str, TileEntry] = {}
        known_tile_keys = {f.name for f in fields(TileEntry)}

        for tile_id, tile_raw in raw.items():
            if tile_raw is None:
                entries[tile_id] = TileEntry()
                continue

            unknown = set(tile_raw.keys()) - known_tile_keys
            if unknown:
                raise ValueError(
                    f"Unknown key(s) in tiles.{tile_id}: {sorted(unknown)}. "
                    f"Valid keys: {sorted(known_tile_keys)}"
                )

            entry = TileEntry(
                polygon=tile_raw.get("polygon"),
                limit=tile_raw.get("limit"),
            )
            entry.validate(tile_id=tile_id)
            entries[tile_id] = entry

        return cls(entries=entries)


@dataclass
class PipelineConfig:
    """Master pipeline configuration for aquamatch."""

    campaign_name: str = "rio_negro_2025"
    description: str = "Sentinel-2 / in situ water quality matchup"

    insitu: InsituSection = field(default_factory=InsituSection)
    sentinel: SentinelSection = field(default_factory=SentinelSection)
    download: DownloadSection = field(default_factory=DownloadSection)
    acolite: AcoliteSection = field(default_factory=AcoliteSection)
    tiles: TilesSection = field(default_factory=TilesSection)
    audit: AuditSection = field(default_factory=AuditSection)

    @classmethod
    def generate(cls, output_path: Path | str) -> Path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        template = (
            resources.files("aquamatch")
            .joinpath("templates", "pipeline_config_template.yaml")
            .read_text()
        )
        output_path.write_text(template)
        logger.info(f"Pipeline template written to {output_path}")
        return output_path

    @classmethod
    def from_yaml(cls, path: Path | str) -> "PipelineConfig":
        try:
            import yaml
        except ImportError as exc:
            raise ImportError(
                "PipelineConfig.from_yaml requires PyYAML. "
                "Install it with: pip install pyyaml"
            ) from exc

        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Pipeline config not found: {path}")

        with path.open() as f:
            raw: dict = yaml.safe_load(f) or {}

        return cls._from_dict(raw)

    @classmethod
    def _from_dict(cls, raw: dict) -> "PipelineConfig":
        _check_keys(raw, cls, context="pipeline root")

        insitu_raw = raw.get("insitu", {})
        sentinel_raw = raw.get("sentinel", {})
        download_raw = raw.get("download", {})
        acolite_raw = raw.get("acolite", {})
        tiles_raw = raw.get("tiles", {})

        _check_keys(insitu_raw, InsituSection, context="insitu")
        _check_keys(sentinel_raw, SentinelSection, context="sentinel")
        _check_keys(download_raw, DownloadSection, context="download")

        audit_raw = raw.get("audit") or {}
        _check_keys(audit_raw, AuditSection, context="audit")

        _ACOLITE_SUBSECTIONS = {
            "io",
            "radcor",
            "glint",
            "l2w",
            "output_format",
            "scl",
            "s2",
            "dsf",
            "reproject",
            "datacube",
        }
        acolite_sub = {
            k: v for k, v in acolite_raw.items() if k not in _ACOLITE_SUBSECTIONS
        }
        acolite_sub = _apply_deprecations(acolite_sub, "acolite")
        _check_keys(acolite_sub, AcoliteSection, context="acolite")

        io_raw = acolite_raw.get("io", {})
        radcor_raw = acolite_raw.get("radcor", {})
        glint_raw = acolite_raw.get("glint", {})
        l2w_raw = acolite_raw.get("l2w", {})
        output_raw = acolite_raw.get("output_format", {})
        scl_raw = acolite_raw.get("scl", {})
        s2_raw = acolite_raw.get("s2", {})
        dsf_raw = acolite_raw.get("dsf", {})
        reproject_raw = acolite_raw.get("reproject", {})
        datacube_raw = acolite_raw.get("datacube", {})

        radcor_raw = _apply_deprecations(radcor_raw, "acolite.radcor")
        glint_raw = _apply_deprecations(glint_raw, "acolite.glint")
        l2w_raw = _apply_deprecations(l2w_raw, "acolite.l2w")
        output_raw = _apply_deprecations(output_raw, "acolite.output_format")

        _check_keys(io_raw, AcoliteIOSection, context="acolite.io")
        _check_keys(radcor_raw, AcoliteRadCorSection, context="acolite.radcor")
        _check_keys(glint_raw, AcoliteGlintSection, context="acolite.glint")
        _check_keys(l2w_raw, AcoliteL2WSection, context="acolite.l2w")
        _check_keys(output_raw, AcoliteOutputSection, context="acolite.output_format")
        _check_keys(scl_raw, SclSection, context="acolite.scl")
        _check_keys(s2_raw, AcoliteS2Section, context="acolite.s2")
        _check_keys(dsf_raw, AcoliteDsfSection, context="acolite.dsf")
        _check_keys(reproject_raw, AcoliteReprojectSection, context="acolite.reproject")
        _check_keys(datacube_raw, DatacubeSection, context="acolite.datacube")

        if "strategy" in download_raw:
            strategy = download_raw["strategy"]
            if strategy not in VALID_DOWNLOAD_STRATEGIES:
                raise ValueError(
                    f"Unknown download strategy '{strategy}' in [download]. "
                    f"Valid values: {sorted(VALID_DOWNLOAD_STRATEGIES)}"
                )

        if "dsf_tile_dimensions" in radcor_raw:
            val = radcor_raw["dsf_tile_dimensions"]
            radcor_raw = {**radcor_raw, "dsf_tile_dimensions": list(val)}

        acolite = AcoliteSection(
            **{k: v for k, v in acolite_sub.items()},
            io=AcoliteIOSection(**io_raw),
            radcor=AcoliteRadCorSection(**radcor_raw),
            glint=AcoliteGlintSection(**glint_raw),
            l2w=AcoliteL2WSection(**l2w_raw),
            output_format=AcoliteOutputSection(**output_raw),
            scl=SclSection(**scl_raw),
            s2=AcoliteS2Section(**s2_raw),
            dsf=AcoliteDsfSection(**dsf_raw),
            reproject=AcoliteReprojectSection(**reproject_raw),
            datacube=DatacubeSection(**datacube_raw),
        )

        tiles = TilesSection.from_dict(tiles_raw or {})

        if acolite.enabled:
            # Fail early on L2W names ACOLITE would silently skip.
            from aquamatch.l2w_products import validate_l2w_parameters
            from aquamatch.acolite_spec import OutputConfig, RadCorConfig, S2Config

            validate_l2w_parameters(
                acolite.l2w.l2w_parameters, acolite.acolite_executable
            )
            OutputConfig(formats=list(acolite.output_format.formats)).validate()
            S2Config(s2_target_res=acolite.s2.s2_target_res).validate()
            RadCorConfig(
                ancillary_on_failure=acolite.radcor.ancillary_on_failure
            ).validate()
            if acolite.datacube.enabled and "netcdf" not in acolite.output_format.formats:
                raise ValueError(
                    "acolite.datacube.enabled requires 'netcdf' in "
                    "acolite.output_format.formats (the datacube is built from "
                    "the *_L2W.nc files)."
                )

        return cls(
            campaign_name=raw.get("campaign_name", "rio_negro_2025"),
            description=raw.get("description", ""),
            insitu=InsituSection(**insitu_raw),
            sentinel=SentinelSection(**sentinel_raw),
            download=DownloadSection(**download_raw),
            acolite=acolite,
            tiles=tiles,
            audit=AuditSection(**audit_raw),
        )

    def to_dict(self) -> dict:
        """Configuration as a dict that :meth:`from_yaml` can read back."""
        raw = asdict(self)
        raw["tiles"] = raw["tiles"]["entries"]
        return raw

    def to_acolite_config(self):
        """Convert the acolite section to an ``AcoliteConfig`` instance."""
        from aquamatch.acolite_spec import (
            AcoliteConfig,
            IOConfig,
            RadCorConfig,
            GlintConfig,
            L2WConfig,
            OutputConfig,
            S2Config,
            DsfConfig,
            ReprojectConfig,
            AcoliteAtmosphericProcessor,
        )

        a = self.acolite

        limit = tuple(a.io.limit) if a.io.limit is not None else None

        io = IOConfig(
            inputfile="",
            output=a.io.output,
            limit=limit,
        )

        radcor = RadCorConfig(
            aerosol_correction=AcoliteAtmosphericProcessor(a.radcor.aerosol_correction),
            dsf_tile_dimensions=tuple(a.radcor.dsf_tile_dimensions),
            dsf_minimum_tile_cover=a.radcor.dsf_minimum_tile_cover,
            ancillary_data=a.radcor.ancillary_data,
            uoz=a.radcor.uoz,
            uwv=a.radcor.uwv,
            pressure=a.radcor.pressure,
            ancillary_download=a.radcor.ancillary_download,
            ancillary_on_failure=a.radcor.ancillary_on_failure,
        )

        glint = GlintConfig(
            glint_correction=a.glint.glint_correction,
            glint_method=a.glint.glint_method,
            glint_mask_rhos_wave=a.glint.glint_mask_rhos_wave,
            glint_mask_rhos_threshold=a.glint.glint_mask_rhos_threshold,
        )

        l2w = L2WConfig(
            l2w_parameters=list(a.l2w.l2w_parameters),
            l2w_mask=a.l2w.l2w_mask,
            l2w_mask_negative_rhow=a.l2w.l2w_mask_negative_rhow,
            l2w_mask_cirrus=a.l2w.l2w_mask_cirrus,
            l2w_mask_high_toa=a.l2w.l2w_mask_high_toa,
            l2w_mask_high_toa_threshold=a.l2w.l2w_mask_high_toa_threshold,
            output_rhorc=a.l2w.output_rhorc,
            l2w_mask_wave=a.l2w.l2w_mask_wave,
            l2w_mask_threshold=a.l2w.l2w_mask_threshold,
            l2w_mask_cirrus_threshold=a.l2w.l2w_mask_cirrus_threshold,
            l2w_mask_smooth=a.l2w.l2w_mask_smooth,
            l2w_mask_smooth_sigma=a.l2w.l2w_mask_smooth_sigma,
        )

        output_format = OutputConfig(
            formats=list(a.output_format.formats),
            keep_l1r=a.output_format.keep_l1r,
            keep_l2r=a.output_format.keep_l2r,
            l2r_export_geotiff=a.output_format.l2r_export_geotiff,
            export_geotiff_coordinates=a.output_format.export_geotiff_coordinates,
            export_cloud_optimized_geotiff=a.output_format.export_cloud_optimized_geotiff,
            netcdf_compression=a.output_format.netcdf_compression,
            netcdf_compression_level=a.output_format.netcdf_compression_level,
            map_rgb=a.output_format.map_rgb,
            output_xy=a.output_format.output_xy,
            output_geometry=a.output_format.output_geometry,
            copy_datasets=a.output_format.copy_datasets,
        )

        s2 = S2Config(
            s2_target_res=(
                list(a.s2.s2_target_res)
                if isinstance(a.s2.s2_target_res, (list, tuple))
                else a.s2.s2_target_res
            ),
            merge_tiles=a.s2.merge_tiles,
            merge_full_tiles=a.s2.merge_full_tiles,
            extend_region=a.s2.extend_region,
            geometry_type=a.s2.geometry_type,
            geometry_res=a.s2.geometry_res,
            blackfill_skip=a.s2.blackfill_skip,
            blackfill_max=a.s2.blackfill_max,
            blackfill_wave=a.s2.blackfill_wave,
        )

        dsf = DsfConfig(
            dsf_aot_estimate=a.dsf.dsf_aot_estimate,
            dsf_spectrum_option=a.dsf.dsf_spectrum_option,
            dsf_nbands=a.dsf.dsf_nbands,
            dsf_nbands_fit=a.dsf.dsf_nbands_fit,
            dsf_filter_rhot=a.dsf.dsf_filter_rhot,
            dsf_filter_percentile=a.dsf.dsf_filter_percentile,
            dsf_write_aot_550=a.dsf.dsf_write_aot_550,
            dsf_smooth_aot=a.dsf.dsf_smooth_aot,
            dsf_fixed_aot=a.dsf.dsf_fixed_aot,
            dsf_aot_most_common_model=a.dsf.dsf_aot_most_common_model,
            dsf_allow_lut_boundaries=a.dsf.dsf_allow_lut_boundaries,
            dsf_min_tile_aot=a.dsf.dsf_min_tile_aot,
            dsf_max_tile_aot=a.dsf.dsf_max_tile_aot,
        )

        reproject = ReprojectConfig(
            reproject_outputs=a.reproject.reproject_outputs,
            output_projection_epsg=a.reproject.output_projection_epsg,
            output_projection_resolution=a.reproject.output_projection_resolution,
            output_projection_resampling_method=(
                a.reproject.output_projection_resampling_method
            ),
        )

        # NOTE: AcoliteSection.datacube (DatacubeSection) is intentionally NOT
        # mapped here. It has no counterpart in AcoliteConfig by design: the
        # L2W datacube step runs *after* ACOLITE finishes, aggregating the
        # *_L2W.nc files ACOLITE produces — it is not an ACOLITE processing
        # setting itself. See PipelineConfig._run_l2w_datacube() and
        # aquamatch.acolite_spec.append_l2w_to_datacube(). Do not add a
        # `datacube=` kwarg to AcoliteConfig() below.
        cfg = AcoliteConfig(
            acolite_executable=a.acolite_executable,
            io=io,
            radcor=radcor,
            glint=glint,
            l2w=l2w,
            output_format=output_format,
            s2=s2,
            dsf=dsf,
            reproject=reproject,
        )
        return cfg

    def to_tile_config(self) -> TilesSection:
        return self.tiles

    def to_scl_kwargs(self) -> dict:
        s = self.acolite.scl
        return {
            "min_area_m2": s.min_area_m2,
            "simplify_tolerance": s.simplify_tolerance,
            "buffer_m": s.buffer_m,
        }

    def to_insitu_args(self) -> dict:
        s = self.insitu
        return {
            "stations_path": Path(s.stations_path),
            "campaigns_path": Path(s.campaigns_path),
            "output_campaigns_csv": Path(s.output_campaigns_csv),
            "output_unique_csv": Path(s.output_unique_csv),
            "skip_clean": s.skip_clean,
        }

    def to_sentinel_args(self) -> dict:
        return {
            "csv": Path(self.sentinel.csv),
            "catalog_json": Path(self.sentinel.catalog_json),
            "time_delta": self.sentinel.time_delta,
            "cloud_cover": self.sentinel.cloud_cover,
            "output_dir": Path(self.download.output_dir),
            "strategy": self.download.strategy,
            "max_per_date": self.download.max_per_date,
            "max_cloud_cover": self.download.max_cloud_cover,
            "download_scl": self.download.download_scl,
        }

    def run(self, dry_run: bool = False) -> dict:
        summary: dict[str, Any] = {}
        logger.info(
            f"=== Pipeline: {self.campaign_name} ==="
            + (" [DRY RUN]" if dry_run else "")
        )

        if not self.insitu.enabled:
            logger.info("[Step 1/5] in situ — SKIPPED (enabled: false)")
            summary["insitu"] = {"status": "skipped"}
        else:
            logger.info("[Step 1/5] In situ data preparation")
            if dry_run:
                summary["insitu"] = {"status": "dry_run"}
            else:
                try:
                    summary["insitu"] = self._run_insitu()
                except Exception as exc:
                    logger.error(f"  In situ step failed: {exc}")
                    summary["insitu"] = {"status": "error", "error": str(exc)}

        if not self.sentinel.enabled:
            logger.info("[Step 2/5] Sentinel catalog — SKIPPED (enabled: false)")
            summary["sentinel"] = {"status": "skipped"}
        else:
            logger.info("[Step 2/5] Sentinel-2 catalog search")
            if dry_run:
                summary["sentinel"] = {"status": "dry_run"}
            else:
                try:
                    summary["sentinel"] = self._run_sentinel_catalog()
                except Exception as exc:
                    logger.error(f"  Sentinel catalog step failed: {exc}")
                    summary["sentinel"] = {"status": "error", "error": str(exc)}

        if not self.download.enabled:
            logger.info("[Step 3/5] Download — SKIPPED (enabled: false)")
            summary["download"] = {"status": "skipped"}
        else:
            logger.info("[Step 3/5] Sentinel-2 image download")
            if dry_run:
                summary["download"] = {"status": "dry_run"}
            else:
                try:
                    summary["download"] = self._run_download()
                except Exception as exc:
                    logger.error(f"  Download step failed: {exc}")
                    summary["download"] = {"status": "error", "error": str(exc)}

        if not self.audit.enabled:
            summary["audit"] = {"status": "skipped"}
        elif dry_run:
            summary["audit"] = {"status": "dry_run"}
        else:
            logger.info("[Step 3b] Audit of catalog and downloads")
            summary["audit"] = self._run_audit()

        if not self.acolite.enabled:
            logger.info("[Step 4/5] ACOLITE — SKIPPED (enabled: false)")
            summary["acolite"] = {"status": "skipped"}
        else:
            logger.info("[Step 4/5] ACOLITE atmospheric correction")
            if dry_run:
                summary["acolite"] = {"status": "dry_run"}
            else:
                try:
                    summary["acolite"] = self._run_acolite()
                except Exception as exc:
                    logger.error(f"  ACOLITE step failed: {exc}")
                    summary["acolite"] = {"status": "error", "error": str(exc)}

        if not self.acolite.datacube.enabled:
            logger.info("[Step 5/5] L2W datacube — SKIPPED (enabled: false)")
            summary["datacube"] = {"status": "skipped"}
        else:
            logger.info("[Step 5/5] L2W product datacube")
            if dry_run:
                summary["datacube"] = {"status": "dry_run"}
            else:
                try:
                    summary["datacube"] = self._run_l2w_datacube()
                except Exception as exc:
                    logger.error(f"  L2W datacube step failed: {exc}")
                    summary["datacube"] = {"status": "error", "error": str(exc)}

        logger.info(f"=== Pipeline complete: {self.campaign_name} ===")
        return summary

    def _run_insitu(self) -> dict:
        from aquamatch.insitu_data import (
            read_stations,
            read_campaigns,
            clean_campaigns,
            merge_stations_campaigns,
            remove_duplicate_records,
        )
        import pandas as pd

        args = self.to_insitu_args()
        stations_df = read_stations(args["stations_path"])
        campaigns_df = read_campaigns(args["campaigns_path"])

        if stations_df.empty or campaigns_df.empty:
            raise RuntimeError("Empty stations or campaigns DataFrame — check inputs.")

        if not args["skip_clean"]:
            campaigns_df = clean_campaigns(campaigns_df)
        else:
            if (
                "fecha_muestra" in campaigns_df.columns
                and "date" not in campaigns_df.columns
            ):
                campaigns_df["fecha_muestra"] = pd.to_datetime(
                    campaigns_df["fecha_muestra"], errors="coerce"
                )
                campaigns_df = campaigns_df.rename(columns={"fecha_muestra": "date"})

        merged_df = merge_stations_campaigns(stations_df, campaigns_df)

        out_campaigns = args["output_campaigns_csv"]
        out_campaigns.parent.mkdir(parents=True, exist_ok=True)
        merged_df.drop(columns="observaciones", errors="ignore").to_csv(
            out_campaigns, index=False
        )

        df_clean = remove_duplicate_records(merged_df)
        df_clean = pd.DataFrame(
            df_clean, columns=["date", "latitud", "longitud", "s2_tile"]
        )
        out_unique = args["output_unique_csv"]
        out_unique.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(out_unique, index=False)

        logger.info(f"  Campaigns saved: {out_campaigns}")
        logger.info(f"  Unique records saved: {out_unique}")
        return {"status": "ok", "n_unique": len(df_clean)}

    def _run_sentinel_catalog(self) -> dict:
        from aquamatch.sentinel_data import build_catalog

        args = self.to_sentinel_args()
        build_catalog(
            csv_file=args["csv"],
            output_json=args["catalog_json"],
            time_delta=args["time_delta"],
            cloud_cover=args["cloud_cover"],
        )
        return {"status": "ok", "catalog_json": str(args["catalog_json"])}

    def _run_download(self) -> dict:
        from aquamatch.sentinel_data import run_download

        args = self.to_sentinel_args()
        run_download(
            catalog_json=args["catalog_json"],
            output_dir=args["output_dir"],
            strategy=args["strategy"],
            max_per_date=args["max_per_date"],
            max_cloud_cover=args["max_cloud_cover"],
            download_scl=args["download_scl"],
        )
        return {"status": "ok"}

    def _run_audit(self) -> dict:
        """Write the availability and integrity reports to ``audit.output_dir``
        together with the configuration and the versions that produced them.

        A report that fails is recorded and does not stop the pipeline."""
        import json
        import platform
        from datetime import datetime, timezone

        import yaml

        from aquamatch.acolite_spec import _acolite_version, _aquamatch_version

        out = Path(self.audit.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        result: dict[str, Any] = {"status": "ok", "output_dir": str(out)}
        for name, report in (
            ("availability", self._audit_availability),
            ("downloads", self._audit_downloads),
        ):
            try:
                result[name] = report(out)
            except Exception as exc:
                logger.error(f"  Audit '{name}' failed: {exc}")
                result[name] = {"status": "error", "error": str(exc)}
                result["status"] = "error"

        (out / "run_config.yaml").write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        )
        info = {
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "campaign_name": self.campaign_name,
            "aquamatch_version": _aquamatch_version(),
            "acolite_version": _acolite_version(self.acolite.acolite_executable),
            "python_version": platform.python_version(),
            "audit": result,
        }
        (out / "run_info.json").write_text(json.dumps(info, indent=2))
        logger.info(f"  Audit reports written: {out}")
        return result

    def _audit_availability(self, out: Path) -> dict:
        from aquamatch.utils import analyze_temporal_opportunity

        max_delta = self.audit.max_delta_days
        df = analyze_temporal_opportunity(
            self.sentinel.catalog_json,
            out / "temporal_opportunity.png",
            max_delta_days=self.sentinel.time_delta if max_delta is None else max_delta,
        )
        df.to_csv(out / "temporal_opportunity.csv", index=False)
        last = df.iloc[-1]
        return {
            "status": "ok",
            "n_dates": int(last["n_dates"]),
            "max_delta_days": int(last["delta_days"]),
            "availability": float(last["availability"]),
        }

    def _audit_downloads(self, out: Path) -> dict:
        """Integrity of every cataloged scene. ``selected`` marks those that
        ``download.strategy`` asks for: only they are expected on disk."""
        import json

        from aquamatch.sentinel_data import _select_scenes
        from aquamatch.utils import audit_downloads

        d = self.download
        df = audit_downloads(
            d.catalog_json,
            d.output_dir,
            download_scl=d.download_scl,
            verify_checksum=self.audit.verify_checksum,
        )
        selected = {
            (entry["field_date"], img["id"])
            for entry in json.loads(Path(d.catalog_json).read_text())
            for img in _select_scenes(
                entry["images_found"], d.strategy, d.max_per_date, d.max_cloud_cover
            )
        }
        df["selected"] = [
            key in selected for key in zip(df["field_date"], df["scene_id"])
        ]
        df.to_csv(out / "downloads_audit.csv", index=False)

        scenes = df[df["selected"]].drop_duplicates("scene_id")
        incomplete = scenes[~scenes["safe_exists"].astype(bool)]
        if len(incomplete):
            logger.warning(
                f"  {len(incomplete)}/{len(scenes)} selected scene(s) missing or "
                f"incomplete: {', '.join(incomplete['scene_id'])}"
            )
        return {
            "status": "ok",
            "n_selected": len(scenes),
            "n_selected_incomplete": len(incomplete),
            "n_selected_without_scl": int(scenes["scl_issue"].notna().sum()),
        }

    def _run_acolite(self) -> dict:
        safe_dir = Path(self.acolite.io.safe_dir)
        scl_dir = Path(self.acolite.io.scl_dir)

        safe_list = sorted(safe_dir.rglob("*.SAFE"))
        if not safe_list:
            logger.warning(f"  No .SAFE folders found in {safe_dir}")
            acolite_result = {"status": "ok", "n_scenes": 0, "scenes": []}
        else:
            cfg = self.to_acolite_config()
            results = cfg.run_batch(
                safe_list=safe_list,
                base_output=self.acolite.io.output,
                use_scl=self.acolite.scl.use_scl,
                scl_dir=scl_dir if self.acolite.scl.use_scl else None,
                scl_kwargs=self.to_scl_kwargs(),
                continue_on_error=self.acolite.continue_on_error,
                tile_config=self.to_tile_config(),
                skip_existing=self.acolite.skip_existing,
            )

            n_ok = sum(1 for r in results if r.get("returncode") == 0)
            n_err = sum(1 for r in results if r.get("returncode") not in (0, None))
            n_skip = sum(
                1 for r in results if r.get("skipped") or r.get("skipped_existing")
            )

            acolite_result = {
                "status": "ok",
                "n_scenes": len(safe_list),
                "n_success": n_ok,
                "n_error": n_err,
                "n_skipped": n_skip,
                "scenes": results,
            }

        if self.acolite.scl.build_polygon_datacube:
            logger.info("  [Sub-step 4b] Building water polygon datacube...")
            polygon_result = self._run_polygon_datacube()
            acolite_result["polygon_datacube"] = polygon_result
        else:
            logger.info(
                "  [Sub-step 4b] Water polygon datacube — SKIPPED "
                "(build_polygon_datacube: false)"
            )
            acolite_result["polygon_datacube"] = {"status": "skipped"}

        return acolite_result

    def _run_polygon_datacube(self) -> dict:
        """
        Build (or update) the water polygon GeoPackage datacube from all
        SCL GeoTIFF files found in ``scl_dir``.

        Delegates to the shared implementation in
        ``aquamatch.acolite_spec._run_polygon_datacube_step`` so this
        pipeline entry point and ``run_acolite_pipeline()`` never drift
        out of sync.
        """
        from aquamatch.acolite_spec import _run_polygon_datacube_step

        return _run_polygon_datacube_step(
            scl_dir=self.acolite.io.scl_dir,
            output_path=self.acolite.scl.polygon_datacube_path,
            overwrite=self.acolite.scl.polygon_datacube_overwrite,
            scl_kwargs=self.to_scl_kwargs(),
        )

    def _datacube_jobs(self) -> list[tuple[int, Path]]:
        """``(resolution, l2w_root)`` for each resolution processed. A list
        ``s2_target_res`` reads ``{io.output}/res{r}``; an integer reads
        ``{io.output}``."""
        output_dir = Path(self.acolite.io.output)
        res = self.acolite.s2.s2_target_res
        if isinstance(res, (list, tuple)):
            return [(int(r), output_dir / f"res{int(r)}") for r in res]
        return [(int(res), output_dir)]

    def _datacube_path(self, tile: Optional[str], res: int) -> Path:
        """``{stem}_{tile}_res{r}.zarr``: one datacube per tile and resolution."""
        base = Path(self.acolite.datacube.output_path)
        parts = [base.stem, tile, f"res{res}"]
        return base.with_name("_".join(p for p in parts if p) + base.suffix)

    @staticmethod
    def _failed_scenes(l2w_root: Path) -> set[str]:
        """Scenes that ``scenes_index.csv`` marks as failed."""
        import csv

        from aquamatch.acolite_spec import SCENES_INDEX

        index = l2w_root / SCENES_INDEX
        if not index.is_file():
            return set()
        with index.open(newline="") as f:
            return {
                row["scene"] for row in csv.DictReader(f) if row["status"] == "error"
            }

    def _run_l2w_datacube(self) -> dict:
        from aquamatch.datacube import add_scene
        from aquamatch.scenes import _tile_from_scene_id

        dc = self.acolite.datacube
        jobs = self._datacube_jobs()
        per_res = {}

        for res, l2w_root in jobs:
            l2w_files = sorted(l2w_root.rglob("*_L2W.nc"))
            if not l2w_files:
                logger.warning(
                    f"  No L2W NetCDF files found under {l2w_root} — "
                    "datacube not built."
                )
                per_res[res] = {
                    "status": "skipped",
                    "reason": f"No *_L2W.nc files under {l2w_root}",
                }
                continue

            logger.info(f"  Building L2W datacubes ({res} m), {len(l2w_files)} files")
            failed = self._failed_scenes(l2w_root)
            count = {"added": 0, "replaced": 0, "skipped": 0}
            n_error = n_excluded = 0
            output_paths = set()
            for l2w_nc in l2w_files:
                if l2w_nc.parent.name in failed:
                    logger.warning(
                        f"  Left out (error in scenes_index.csv): {l2w_nc.name}"
                    )
                    n_excluded += 1
                    continue
                output_path = self._datacube_path(_tile_from_scene_id(l2w_nc.stem), res)
                try:
                    status = add_scene(
                        l2w_nc,
                        output_path,
                        target_crs=dc.target_crs,
                        target_resolution=dc.target_resolution,
                        variables=dc.variables,
                        zarr_chunks=dc.zarr_chunks,
                        overwrite_date=dc.overwrite_date,
                    )
                    count[status] += 1
                    output_paths.add(str(output_path))
                except Exception as exc:
                    logger.error(f"  Error adding {l2w_nc.name}: {exc}")
                    n_error += 1

            per_res[res] = {
                "status": "ok",
                "output_paths": sorted(output_paths),
                "n_processed": count["added"] + count["replaced"],
                "n_replaced": count["replaced"],
                "n_skipped": count["skipped"],
                "n_excluded": n_excluded,
                "n_error": n_error,
            }
            logger.info(
                f"  L2W datacubes ({res} m) complete — added: {count['added']}, "
                f"replaced: {count['replaced']}, already there: {count['skipped']}, "
                f"left out: {n_excluded}, errors: {n_error}"
            )

        if len(jobs) == 1:
            return per_res[jobs[0][0]]
        return {"status": "ok", "resolutions": per_res}


_KNOWN_TOP_LEVEL = {
    "campaign_name",
    "description",
    "insitu",
    "sentinel",
    "download",
    "acolite",
    "tiles",
    "audit",
}


def _check_keys(raw: dict, dataclass_type, context: str) -> None:
    if not raw:
        return

    if dataclass_type is PipelineConfig:
        known = _KNOWN_TOP_LEVEL
    else:
        known = {f.name for f in fields(dataclass_type)}

    unknown = set(raw.keys()) - known
    if unknown:
        raise ValueError(
            f"Unknown configuration key(s) in [{context}]: {sorted(unknown)}. "
            f"Valid keys: {sorted(known)}"
        )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m aquamatch.pipeline_config",
        description="aquamatch — YAML-driven pipeline runner",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--generate",
        metavar="OUTPUT_YAML",
        help="Write a fully-commented YAML template to OUTPUT_YAML and exit.",
    )
    group.add_argument(
        "--run",
        metavar="CONFIG_YAML",
        help="Load CONFIG_YAML and run the full pipeline.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Log pipeline steps without executing them (only valid with --run).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        default=False,
        help=(
            "Reprocess all scenes, even those whose output files already exist. "
            "Overrides skip_existing in the YAML config (only valid with --run)."
        ),
    )
    return parser


def main(argv=None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.generate:
        out = PipelineConfig.generate(args.generate)
        print(f"Template written to: {out}")

    elif args.run:
        cfg = PipelineConfig.from_yaml(args.run)
        if args.force:
            cfg.acolite.skip_existing = False
        cfg.run(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
