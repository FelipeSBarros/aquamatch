"""
datacube.py
===========
L2W datacube: ACOLITE L2W scenes of one Sentinel-2 tile stacked in time in a
Zarr store.

The spatial grid is fixed when the store is created and never changes. By
default it is the native UTM grid of the whole tile, of which every scene (or
crop of it) is an exact subset, so scenes are placed without resampling.
Blocks without data take no disk space.

Layout: ``time``, ``y``, ``x`` and ``scene(time)`` coordinates plus one
``(time, y, x)`` float32 array per L2W variable. A step whose ``scene`` is
empty was interrupted while being written, and is reused by the next scene.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from aquamatch.scenes import _tile_from_scene_id

if TYPE_CHECKING:
    import pandas as pd
    from rasterio.crs import CRS

logger = logging.getLogger(__name__)

FORMAT_ATTR = "aquamatch_datacube"
FORMAT_VERSION = 1
TILE_SIZE_M = 109_800

GRID_MAPPING_NAMES = {
    "transverse_mercator",
    "polar_stereographic",
    "lambert_conformal_conic",
    "spatial_ref",
    "crs",
    "grid_mapping",
}
# Constant in time, so not stored unless requested.
_COORDINATE_VARIABLES = {"lon", "lat"}


@dataclass(frozen=True)
class Grid:
    """North-up grid given by its upper-left corner."""

    crs: "CRS"
    left: float
    top: float
    resolution: float
    ny: int
    nx: int

    def window(self, left: float, top: float) -> Optional[tuple[int, int]]:
        """``(row, col)`` of a corner, ``None`` if it is not on the grid lines."""
        row = (self.top - top) / self.resolution
        col = (left - self.left) / self.resolution
        if abs(row - round(row)) > 0.01 or abs(col - round(col)) > 0.01:
            return None
        return round(row), round(col)

    def offset_of(self, other: "Grid") -> Optional[tuple[int, int]]:
        """``(row, col)`` of ``other`` if it is an exact subset of this grid."""
        if self.crs != other.crs or not math.isclose(
            self.resolution, other.resolution, rel_tol=1e-6
        ):
            return None
        corner = self.window(other.left, other.top)
        if corner is None:
            return None
        row, col = corner
        inside = (
            row >= 0
            and col >= 0
            and row + other.ny <= self.ny
            and col + other.nx <= self.nx
        )
        return corner if inside else None

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (
            self.left,
            self.top - self.ny * self.resolution,
            self.left + self.nx * self.resolution,
            self.top,
        )

    def cells(self, bounds) -> tuple[int, int, int, int]:
        """``(row0, row1, col0, col1)`` of the cells that cover ``bounds``."""
        left, bottom, right, top = bounds
        eps = 1e-6
        return (
            math.floor((self.top - top) / self.resolution + eps),
            math.ceil((self.top - bottom) / self.resolution - eps),
            math.floor((left - self.left) / self.resolution + eps),
            math.ceil((right - self.left) / self.resolution - eps),
        )


def tile_grid(tile: str, resolution: float) -> Grid:
    """Native grid of a whole Sentinel-2 tile (109.8 km, UTM).

    The corner follows from the MGRS 100 km square: the easting is rounded
    down and the northing up to the 60 m lattice shared by all the bands
    (in the southern hemisphere, counted from the equator at 10 000 000 m).
    """
    import mgrs
    from rasterio.crs import CRS

    zone, hemisphere, easting, northing = mgrs.MGRS().MGRSToUTM(f"{tile}0000000000")
    if isinstance(hemisphere, bytes):
        hemisphere = hemisphere.decode()
    south = hemisphere == "S"
    left = int(easting) // 60 * 60
    square_top = int(round(northing)) + 100_000
    top = square_top + ((10_000_000 if south else 0) - square_top) % 60
    n = math.ceil(TILE_SIZE_M / resolution)
    epsg = (32700 if south else 32600) + zone
    return Grid(CRS.from_epsg(epsg), left, top, resolution, n, n)


def derived_resolution(target_crs, resolution_m: float) -> float:
    """Grid spacing in the units of ``target_crs`` for a size in metres."""
    from pyproj import CRS

    if CRS.from_user_input(target_crs).is_geographic:
        return resolution_m / 111_320.0  # metres -> degrees (equator)
    return float(resolution_m)


def acquisition_time(l2w_nc: Path) -> "pd.Timestamp":
    """Acquisition date and time (only the date if the name has no time)."""
    import pandas as pd

    name = Path(l2w_nc).name
    match = re.search(r"_(\d{4})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_(\d{2})_", name)
    if match is None:
        match = re.search(r"_(\d{4})(\d{2})(\d{2})T(\d{2})(\d{2})(\d{2})", name)
    if match is None:
        match = re.search(r"_(\d{4})(\d{2})(\d{2})_", name)
    if match is None:
        raise ValueError(f"Could not parse acquisition date from filename '{name}'.")
    return pd.Timestamp(*(int(g) for g in match.groups()))


def _open_scene(ds, variables: Optional[list[str]], name: str):
    """``(Grid, {variable: DataArray(y, x)})`` of an open L2W dataset, y descending."""
    available = [
        v for v in ds.data_vars if v not in GRID_MAPPING_NAMES and ds[v].ndim >= 2
    ]
    if variables is None:
        wanted = [v for v in available if v not in _COORDINATE_VARIABLES]
    else:
        wanted = [v for v in variables if v in available]
    if not wanted:
        raise ValueError(f"No exportable variables found in {name}.")

    grid, arrays = None, {}
    for var in wanted:
        da = ds[var].squeeze(drop=True)
        x_dim = next((d for d in da.dims if d in ("x", "lon", "longitude")), None)
        y_dim = next((d for d in da.dims if d in ("y", "lat", "latitude")), None)
        if x_dim is None or y_dim is None or da.ndim != 2:
            logger.warning(f"{name}: '{var}' is not a (y, x) raster — left out.")
            continue
        da = da.rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim)
        if da.rio.crs is None:
            logger.warning(f"{name}: '{var}' has no CRS — left out.")
            continue
        da = da.transpose(y_dim, x_dim).sortby(y_dim, ascending=False)
        if grid is None:
            res_x, res_y = (abs(r) for r in da.rio.resolution())
            if not math.isclose(res_x, res_y, rel_tol=1e-4):
                raise ValueError(f"{name}: pixels are not square ({res_x}, {res_y}).")
            grid = Grid(
                da.rio.crs,
                float(da[x_dim][0]) - res_x / 2,
                float(da[y_dim][0]) + res_x / 2,
                round(res_x, 9),
                *da.shape,
            )
        elif da.shape != (grid.ny, grid.nx):
            logger.warning(f"{name}: '{var}' has another shape — left out.")
            continue
        arrays[var] = da
    if grid is None:
        raise ValueError(f"No variables with a CRS found in {name}.")
    return grid, arrays


def _new_grid(
    scene: Grid, tile: Optional[str], target_crs, target_resolution, name: str
) -> tuple[Grid, bool]:
    """``(grid, resampled)`` of a new cube whose first scene is ``scene``."""
    from rasterio.crs import CRS
    from rasterio.warp import transform_bounds

    crs = scene.crs if target_crs is None else CRS.from_user_input(target_crs)
    if crs == scene.crs:
        resolution = float(target_resolution or scene.resolution)
    else:
        resolution = float(
            target_resolution or derived_resolution(target_crs, scene.resolution)
        )

    full = tile_grid(tile, scene.resolution) if tile else None
    in_tile = full is not None and full.offset_of(scene) is not None

    if crs == scene.crs and math.isclose(resolution, scene.resolution, rel_tol=1e-6):
        if in_tile:
            return full, False
        logger.warning(
            f"{name} is not on the native grid of a Sentinel-2 tile: the datacube "
            "takes the grid of this scene, and later scenes must fit in it."
        )
        return scene, False

    # Another CRS or pixel size: a fixed grid over the same footprint, with
    # its lines on multiples of the resolution.
    footprint = full if in_tile else scene
    left, bottom, right, top = transform_bounds(
        footprint.crs, crs, *footprint.bounds, densify_pts=101
    )
    col0, col1 = math.floor(left / resolution), math.ceil(right / resolution)
    row0, row1 = math.floor(bottom / resolution), math.ceil(top / resolution)
    return (
        Grid(crs, col0 * resolution, row1 * resolution, resolution, row1 - row0, col1 - col0),
        True,
    )


def _create(path: Path, grid: Grid, tile: Optional[str], resampled: bool, chunks: dict):
    import numpy as np
    import zarr

    path.parent.mkdir(parents=True, exist_ok=True)
    root = zarr.open_group(str(path), mode="w-")
    half = grid.resolution / 2
    geographic = grid.crs.is_geographic
    axes = {
        "y": (grid.top - half - np.arange(grid.ny) * grid.resolution, "latitude"),
        "x": (grid.left + half + np.arange(grid.nx) * grid.resolution, "longitude"),
    }
    for dim, (values, geo_name) in axes.items():
        array = root.create_array(
            dim, shape=values.shape, dtype="float64", dimension_names=(dim,),
            attributes={
                "axis": dim.upper(),
                "standard_name": (
                    geo_name if geographic else f"projection_{dim}_coordinate"
                ),
                "units": (
                    f"degrees_{'north' if dim == 'y' else 'east'}"
                    if geographic
                    else "m"
                ),
            },
        )
        array[:] = values
    wkt = grid.crs.to_wkt()
    root.create_array(
        "spatial_ref", shape=(), dtype="int64", dimension_names=(),
        attributes={
            "crs_wkt": wkt,
            "spatial_ref": wkt,
            "GeoTransform": (
                f"{grid.left!r} {grid.resolution!r} 0.0 "
                f"{grid.top!r} 0.0 {-grid.resolution!r}"
            ),
        },
    )
    root.create_array(
        "time", shape=(0,), chunks=(1024,), dtype="int64", dimension_names=("time",),
        attributes={
            "units": "seconds since 1970-01-01",
            "calendar": "proleptic_gregorian",
            "standard_name": "time",
        },
    )
    root.create_array(
        "scene", shape=(0,), chunks=(1024,), dtype=str, dimension_names=("time",),
        attributes={"long_name": "L2W product"},
    )
    root.attrs.update(
        {
            "Conventions": "CF-1.8",
            "tile": tile or "",
            "left": float(grid.left),
            "top": float(grid.top),
            "resolution": float(grid.resolution),
            "resampled": resampled,
            "chunks": {d: int(chunks.get(d, c)) for d, c in _DEFAULT_CHUNKS.items()},
            FORMAT_ATTR: FORMAT_VERSION,
        }
    )
    return root


_DEFAULT_CHUNKS = {"time": 1, "y": 512, "x": 512}


def _fits_error(name: str, path: Path, scene: Grid, grid: Grid) -> ValueError:
    def text(g: Grid) -> str:
        return (
            f"{g.crs.to_string()[:40]}, {g.resolution} per pixel, "
            f"bounds {tuple(round(b, 6) for b in g.bounds)}"
        )

    return ValueError(
        f"{name} does not fit the grid of {path.name} and was not added. "
        f"Scene: {text(scene)}. Datacube: {text(grid)}."
    )


def add_scene(
    l2w_nc: "Path | str",
    datacube_path: "Path | str",
    target_crs: Optional[str] = None,
    target_resolution: Optional[float] = None,
    variables: Optional[list[str]] = None,
    zarr_chunks: Optional[dict] = None,
    overwrite_date: bool = False,
) -> str:
    """
    Add one ACOLITE L2W scene to a datacube, creating it if needed.

    Parameters
    ----------
    l2w_nc:
        ACOLITE ``*_L2W.nc``. Its name gives the tile and the acquisition time.
    datacube_path:
        Zarr store of a single tile and resolution.
    target_crs, target_resolution:
        ``None`` (default) keeps the CRS and pixel size of the scene, without
        resampling. Other values resample every scene (nearest neighbour) to
        one fixed grid; for an existing datacube they must match its grid.
    variables:
        L2W variables to store. ``None`` stores all but ``lon``/``lat``. A
        variable that a scene lacks is NaN in its time step.
    zarr_chunks:
        Block sizes ``{"time": 1, "y": 512, "x": 512}``, used on creation.
    overwrite_date:
        Replace the time step of an acquisition already stored instead of
        skipping it.

    Returns
    -------
    str
        ``"added"``, ``"replaced"`` or ``"skipped"``.

    Raises
    ------
    ValueError
        If the scene is from another tile or does not fit the grid of the
        datacube, or if the store was not built by this version. The store
        is not modified.
    """
    import numpy as np
    import rioxarray  # noqa: F401 - registers the .rio accessor
    import xarray as xr
    import zarr
    from rasterio.crs import CRS
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds

    l2w_nc, datacube_path = Path(l2w_nc), Path(datacube_path)
    if not l2w_nc.exists():
        raise FileNotFoundError(f"L2W NetCDF not found: {l2w_nc}")
    when = acquisition_time(l2w_nc)
    seconds = int(when.timestamp())
    tile = _tile_from_scene_id(l2w_nc.stem)

    with xr.open_dataset(l2w_nc, decode_coords="all") as ds:
        scene, arrays = _open_scene(ds, variables, l2w_nc.name)

        if datacube_path.exists():
            root = zarr.open_group(str(datacube_path), mode="r+")
            if root.attrs.get(FORMAT_ATTR) != FORMAT_VERSION:
                raise ValueError(
                    f"{datacube_path} was not built by this version (AquaMatch "
                    "<= 0.2.0 did not keep a fixed grid). It is left untouched: "
                    "build a new datacube at another path."
                )
            grid = Grid(
                CRS.from_wkt(root["spatial_ref"].attrs["crs_wkt"]),
                root.attrs["left"],
                root.attrs["top"],
                root.attrs["resolution"],
                root["y"].shape[0],
                root["x"].shape[0],
            )
            resampled = root.attrs["resampled"]
            if (root.attrs["tile"] or None) != tile:
                raise ValueError(
                    f"{l2w_nc.name} is from tile {tile} and {datacube_path.name} "
                    f"is of tile {root.attrs['tile'] or None}: use one datacube "
                    "per tile."
                )
            if (
                target_crs is not None and CRS.from_user_input(target_crs) != grid.crs
            ) or (
                target_resolution is not None
                and not math.isclose(target_resolution, grid.resolution, rel_tol=1e-6)
            ):
                raise ValueError(
                    f"The requested grid ({target_crs}, {target_resolution}) is not "
                    f"that of {datacube_path.name} ({grid.crs.to_string()[:40]}, "
                    f"{grid.resolution})."
                )
        else:
            root = None
            grid, resampled = _new_grid(
                scene, tile, target_crs, target_resolution, l2w_nc.name
            )

        # --- Position of the scene in the grid (before writing anything) ---
        if resampled:
            row0, row1, col0, col1 = grid.cells(
                transform_bounds(scene.crs, grid.crs, *scene.bounds, densify_pts=21)
            )
            if min(row0, col0) < -2 or row1 > grid.ny + 2 or col1 > grid.nx + 2:
                raise _fits_error(l2w_nc.name, datacube_path, scene, grid)
            row0, col0 = max(row0, 0), max(col0, 0)
            row1, col1 = min(row1, grid.ny), min(col1, grid.nx)
        else:
            offset = grid.offset_of(scene)
            if offset is None:
                raise _fits_error(l2w_nc.name, datacube_path, scene, grid)
            row0, col0 = offset
            row1, col1 = row0 + scene.ny, col0 + scene.nx

        if root is None:
            root = _create(datacube_path, grid, tile, resampled, zarr_chunks or {})

        # --- Time step ---
        scenes = [str(s) for s in root["scene"][:]]
        n_times = root["time"].shape[0]
        times = root["time"][:].tolist() + [None] * (len(scenes) - n_times)
        stored = [i for i, s in enumerate(scenes) if s and times[i] == seconds]
        interrupted = [i for i, s in enumerate(scenes) if not s]
        if stored and not overwrite_date:
            logger.warning(f"{l2w_nc.stem} already in {datacube_path.name} — skipping.")
            return "skipped"
        reused = stored or interrupted
        step = reused[0] if reused else len(scenes)
        n_steps = max(len(scenes), step + 1)

        cubes = {
            name: array
            for name, array in root.arrays()
            if array.metadata.dimension_names == ("time", "y", "x")
        }
        root["scene"].resize((n_steps,))
        root["scene"][step] = ""  # incomplete until the last line below
        root["time"].resize((n_steps,))
        root["time"][step] = seconds
        for array in cubes.values():
            array.resize((n_steps, grid.ny, grid.nx))
            if reused:
                array[step] = np.nan

        chunks = root.attrs["chunks"]
        for var, da in arrays.items():
            if resampled:
                da = da.astype("float32").rio.reproject(
                    grid.crs,
                    shape=(row1 - row0, col1 - col0),
                    transform=from_origin(
                        grid.left + col0 * grid.resolution,
                        grid.top - row0 * grid.resolution,
                        grid.resolution,
                        grid.resolution,
                    ),
                    nodata=np.nan,
                )
            if var not in cubes:
                cubes[var] = root.create_array(
                    var,
                    shape=(n_steps, grid.ny, grid.nx),
                    chunks=(
                        chunks["time"],
                        min(chunks["y"], grid.ny),
                        min(chunks["x"], grid.nx),
                    ),
                    dtype="float32",
                    fill_value=np.nan,
                    dimension_names=("time", "y", "x"),
                    attributes={
                        "grid_mapping": "spatial_ref",
                        **{
                            k: v
                            for k, v in ds[var].attrs.items()
                            if isinstance(v, str) and k != "grid_mapping"
                        },
                    },
                )
            cubes[var][step, row0:row1, col0:col1] = da.values.astype("float32")
        root["scene"][step] = l2w_nc.stem

    status = "replaced" if stored else "added"
    logger.info(f"{l2w_nc.stem} {status} in {datacube_path.name}")
    return status


def append_l2w_to_datacube(
    l2w_nc,
    datacube_path,
    target_crs=None,
    target_resolution=None,
    variables=None,
    zarr_chunks=None,
    overwrite_date=False,
) -> Path:
    """:func:`add_scene`, returning the path of the datacube."""
    add_scene(
        l2w_nc,
        datacube_path,
        target_crs=target_crs,
        target_resolution=target_resolution,
        variables=variables,
        zarr_chunks=zarr_chunks,
        overwrite_date=overwrite_date,
    )
    return Path(datacube_path)
