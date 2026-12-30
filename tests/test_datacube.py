"""L2W datacube: one Zarr per tile and resolution on a fixed grid."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import rasterio.warp
import rioxarray  # noqa: F401
import xarray as xr

from aquamatch.acolite_spec import append_l2w_to_datacube
from aquamatch.datacube import tile_grid
from aquamatch.pipeline_config import PipelineConfig
from aquamatch.utils import extract_datacube_pixel_values, extract_l2w_pixel_values

RES = 60  # coarse pixels keep the full-tile grid small (1830 x 1830)
UL = {"21HVD": (399960, 6400000), "21HWD": (499980, 6400000)}


def _l2w(
    folder: Path, tile="21HWD", when="2024_01_15_13_51_35", row=100, col=200,
    shape=(20, 30), value=1.0, var="chl_oc3", sensor="S2A", res=RES, shift=0.0,
):
    """L2W NetCDF of ``shape`` pixels cropped at (row, col) of the tile grid.
    Pixel values are ``value`` + a unique fraction."""
    x0, y0 = UL[tile]
    x = x0 + (col + np.arange(shape[1]) + 0.5) * res + shift
    y = y0 - (row + np.arange(shape[0]) + 0.5) * res
    data = value + np.arange(shape[0] * shape[1]).reshape(shape) / 1000
    da = xr.DataArray(
        data.astype("float32"), dims=("y", "x"), coords={"y": y, "x": x}, name=var
    ).rio.write_crs("EPSG:32721")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sensor}_MSI_{when}_T{tile}_L2W.nc"
    da.to_dataset().to_netcdf(path)
    return path


def _open(path):
    return xr.open_zarr(path, consolidated=False, decode_coords="all")


def _scene_values(cube_path, nc, step, var="chl_oc3"):
    """Values of the cube at the coordinates of a scene, and the scene."""
    with xr.open_dataset(nc) as ds, _open(cube_path) as cube:
        got = cube[var].isel(time=step).sel(x=ds.x, y=ds.y).values
        return got, ds[var].values


class TestGrid:
    @pytest.mark.parametrize(
        "tile, epsg, ulx, uly",
        [  # ULX/ULY of MTD_TL.xml of real products
            ("21HUD", 32721, 300000, 6400000),
            ("21HVD", 32721, 399960, 6400000),
            ("21HWD", 32721, 499980, 6400000),
            ("21HXE", 32721, 600000, 6500020),
            ("21HYE", 32721, 699960, 6500020),
        ],
    )
    def test_matches_product_metadata(self, tile, epsg, ulx, uly):
        grid = tile_grid(tile, 10)
        assert grid.crs.to_epsg() == epsg
        assert (grid.left, grid.top) == (ulx, uly)
        assert (grid.ny, grid.nx) == (10980, 10980)

    def test_cube_covers_the_whole_tile(self, tmp_path):
        append_l2w_to_datacube(_l2w(tmp_path), tmp_path / "c.zarr")
        with _open(tmp_path / "c.zarr") as cube:
            assert (cube.sizes["y"], cube.sizes["x"]) == (1830, 1830)
            assert cube.rio.crs.to_epsg() == 32721
            assert cube.attrs["tile"] == "21HWD"
            assert cube["chl_oc3"].dtype == "float32"


class TestAppend:
    def test_scene_with_another_extent_does_not_move_the_first(self, tmp_path):
        cube = tmp_path / "c.zarr"
        a = _l2w(tmp_path)
        same_shape = _l2w(tmp_path, when="2024_01_20_13_51_35", row=700, col=900, value=5)
        other_shape = _l2w(
            tmp_path, when="2024_01_25_13_51_35", row=90, col=190, shape=(50, 70), value=9
        )
        for nc in (a, same_shape, other_shape):
            append_l2w_to_datacube(nc, cube)
        for step, nc in enumerate((a, same_shape, other_shape)):
            got, expected = _scene_values(cube, nc, step)
            np.testing.assert_array_equal(got, expected)
        with _open(cube) as ds:  # nothing outside each scene
            assert ds["chl_oc3"].notnull().sum(("y", "x")).values.tolist() == [
                600, 600, 3500,
            ]
            assert ds["scene"].values.tolist() == [
                p.stem for p in (a, same_shape, other_shape)
            ]
            assert str(ds.time.values[0])[:19] == "2024-01-15T13:51:35"

    def test_scene_of_another_tile_is_rejected(self, tmp_path):
        cube = tmp_path / "c.zarr"
        append_l2w_to_datacube(_l2w(tmp_path), cube)
        with pytest.raises(ValueError, match="21HVD"):
            append_l2w_to_datacube(_l2w(tmp_path, tile="21HVD"), cube)

    def test_misaligned_scene_is_rejected(self, tmp_path):
        cube = tmp_path / "c.zarr"
        a = _l2w(tmp_path)
        append_l2w_to_datacube(a, cube)
        with pytest.raises(ValueError, match="grid"):
            append_l2w_to_datacube(
                _l2w(tmp_path, when="2024_01_20_13_51_35", shift=17.0), cube
            )
        with _open(cube) as ds:
            assert ds.sizes["time"] == 1
        np.testing.assert_array_equal(*_scene_values(cube, a, 0))

    def test_scene_of_another_resolution_is_rejected(self, tmp_path):
        cube = tmp_path / "c.zarr"
        append_l2w_to_datacube(_l2w(tmp_path), cube)
        with pytest.raises(ValueError, match="grid"):
            append_l2w_to_datacube(
                _l2w(tmp_path, when="2024_01_20_13_51_35", res=20), cube
            )

    def test_two_passes_on_one_day(self, tmp_path):
        cube = tmp_path / "c.zarr"
        for when in ("2024_01_15_13_51_35", "2024_01_15_14_01_35"):
            append_l2w_to_datacube(_l2w(tmp_path, when=when), cube)
        with _open(cube) as ds:
            assert ds.sizes["time"] == 2

    def test_same_scene_is_skipped(self, tmp_path):
        cube, nc = tmp_path / "c.zarr", _l2w(tmp_path)
        append_l2w_to_datacube(nc, cube)
        append_l2w_to_datacube(nc, cube)
        with _open(cube) as ds:
            assert ds.sizes["time"] == 1

    def test_overwrite_date_replaces(self, tmp_path):
        cube = tmp_path / "c.zarr"
        append_l2w_to_datacube(_l2w(tmp_path), cube)
        nc = _l2w(tmp_path, row=300, value=7)  # same scene, reprocessed
        append_l2w_to_datacube(nc, cube, overwrite_date=True)
        with _open(cube) as ds:
            assert ds.sizes["time"] == 1
            assert int(ds["chl_oc3"].notnull().sum()) == 600
        np.testing.assert_array_equal(*_scene_values(cube, nc, 0))

    def test_interrupted_scene_is_written_again(self, tmp_path):
        import zarr

        cube = tmp_path / "c.zarr"
        a, b = _l2w(tmp_path), _l2w(tmp_path, when="2024_01_20_13_51_35", value=5)
        append_l2w_to_datacube(a, cube)
        with patch.object(zarr.Array, "__setitem__", side_effect=KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                append_l2w_to_datacube(b, cube)
        append_l2w_to_datacube(b, cube)
        with _open(cube) as ds:
            assert ds.sizes["time"] == 2
        for step, nc in enumerate((a, b)):
            np.testing.assert_array_equal(*_scene_values(cube, nc, step))

    def test_variables_that_differ_between_scenes(self, tmp_path):
        """S2A and S2B name some products after different wavelengths."""
        cube = tmp_path / "c.zarr"
        a = _l2w(tmp_path, var="Rrs_443")
        b = _l2w(tmp_path, var="Rrs_442", when="2024_01_20_13_51_35", sensor="S2B")
        append_l2w_to_datacube(a, cube)
        append_l2w_to_datacube(b, cube)
        np.testing.assert_array_equal(*_scene_values(cube, a, 0, "Rrs_443"))
        np.testing.assert_array_equal(*_scene_values(cube, b, 1, "Rrs_442"))
        with _open(cube) as ds:
            assert bool(ds["Rrs_442"].isel(time=0).isnull().all())
            assert bool(ds["Rrs_443"].isel(time=1).isnull().all())

    def test_cube_of_an_older_version_is_not_touched(self, tmp_path):
        cube = tmp_path / "old.zarr"
        xr.Dataset(
            {"chl_oc3": (("time", "y", "x"), np.ones((1, 2, 2), "float32"))},
            coords={"time": pd.to_datetime(["2024-01-01"]), "y": [1.0, 0], "x": [0, 1.0]},
        ).to_zarr(cube, consolidated=False)
        with pytest.raises(ValueError, match="0.2.0"):
            append_l2w_to_datacube(_l2w(tmp_path), cube)
        with _open(cube) as ds:
            assert ds.sizes == {"time": 1, "y": 2, "x": 2}

    def test_other_crs_uses_one_fixed_grid(self, tmp_path):
        cube = tmp_path / "c.zarr"
        kwargs = {"target_crs": "EPSG:4326", "target_resolution": 0.0006}
        a = _l2w(tmp_path, shape=(60, 60))
        append_l2w_to_datacube(a, cube, **kwargs)
        with _open(cube) as ds:
            before = ds.load().copy(deep=True)
        append_l2w_to_datacube(
            _l2w(tmp_path, when="2024_01_20_13_51_35", row=900, col=40), cube, **kwargs
        )
        with _open(cube) as ds:
            assert ds.rio.crs.to_epsg() == 4326
            xr.testing.assert_equal(
                ds["chl_oc3"].isel(time=0, drop=True),
                before["chl_oc3"].isel(time=0, drop=True),
            )
            assert int(ds["chl_oc3"].isel(time=1).notnull().sum()) > 0


def _station(tile, row, col, **extra):
    x0, y0 = UL[tile]
    lon, lat = rasterio.warp.transform(
        "EPSG:32721", "EPSG:4326", [x0 + (col + 0.5) * RES], [y0 - (row + 0.5) * RES]
    )
    return {"longitud": lon[0], "latitud": lat[0], **extra}


class TestExtraction:
    def test_two_tiles_on_one_day(self, tmp_path):
        """Acceptance of problem 4, compared with the scene-by-scene route."""
        cubes, expected = [], []
        stations = pd.DataFrame(
            [
                _station("21HVD", 110, 215, date="2024-01-15", s2_tile="21HVD"),
                _station("21HWD", 110, 215, date="2024-01-15", s2_tile="21HWD"),
            ]
        )
        for i, (tile, value) in enumerate((("21HVD", 3), ("21HWD", 8))):
            nc = _l2w(tmp_path, tile=tile, value=value)
            cubes.append(append_l2w_to_datacube(nc, tmp_path / f"c_{tile}.zarr"))
            row = extract_l2w_pixel_values(nc, stations.iloc[[i]])
            expected.append(row["chl_oc3_mean"].item())
        out = extract_datacube_pixel_values(cubes, stations)
        np.testing.assert_allclose(out["chl_oc3_mean"], expected, rtol=1e-6)
        assert out["in_bounds"].tolist() == [True, True]
        assert out["chl_oc3_n_valid_px"].tolist() == [9, 9]

    def test_crs_is_read_from_the_cube(self, tmp_path):
        cube = append_l2w_to_datacube(_l2w(tmp_path), tmp_path / "c.zarr")
        stations = pd.DataFrame([_station("21HWD", 110, 215, date="2024-01-15")])
        out = extract_datacube_pixel_values(cube, stations)
        assert out["chl_oc3_mean"].item() == pytest.approx(1.315, abs=1e-5)

    def test_station_without_tile_uses_any_cube(self, tmp_path):
        cube = append_l2w_to_datacube(_l2w(tmp_path), tmp_path / "c.zarr")
        stations = pd.DataFrame(
            [_station("21HWD", 110, 215, date="2024-01-15", s2_tile=None)]
        )
        out = extract_datacube_pixel_values(cube, stations)
        assert out["in_bounds"].tolist() == [True]

    def test_overlap_without_tile_column_uses_the_cube_with_data(self, tmp_path):
        """21HVD and 21HWD overlap: column 1700 of the first is in both."""
        empty = append_l2w_to_datacube(_l2w(tmp_path, tile="21HWD"), tmp_path / "w.zarr")
        data = append_l2w_to_datacube(
            _l2w(tmp_path, tile="21HVD", col=1700), tmp_path / "v.zarr"
        )
        stations = pd.DataFrame([_station("21HVD", 110, 1710, date="2024-01-15")])
        out = extract_datacube_pixel_values([empty, data], stations)
        assert out["chl_oc3_n_valid_px"].item() == 9

    def test_two_passes_on_one_day_use_the_one_with_data(self, tmp_path):
        cube = tmp_path / "c.zarr"
        append_l2w_to_datacube(_l2w(tmp_path, row=900), cube)
        append_l2w_to_datacube(_l2w(tmp_path, when="2024_01_15_14_01_35"), cube)
        stations = pd.DataFrame([_station("21HWD", 110, 215, date="2024-01-15")])
        out = extract_datacube_pixel_values(cube, stations)
        assert out["chl_oc3_n_valid_px"].item() == 9

    def test_cubes_of_different_resolution_are_rejected(self, tmp_path):
        a = append_l2w_to_datacube(_l2w(tmp_path), tmp_path / "a.zarr")
        b = append_l2w_to_datacube(
            _l2w(tmp_path, tile="21HVD", res=20), tmp_path / "b.zarr"
        )
        stations = pd.DataFrame([_station("21HWD", 110, 215, date="2024-01-15")])
        with pytest.raises(ValueError, match="resolution"):
            extract_datacube_pixel_values([a, b], stations)

    def test_index_and_order_of_stations_are_kept(self, tmp_path):
        cubes = [
            append_l2w_to_datacube(_l2w(tmp_path, tile=t), tmp_path / f"{t}.zarr")
            for t in ("21HVD", "21HWD")
        ]
        stations = pd.DataFrame(
            [
                _station("21HWD", 110, 215, date="2024-01-15", s2_tile="21HWD"),
                _station("21HVD", 110, 215, date="2023-01-15", s2_tile="21HVD"),
                _station("21HVD", 110, 215, date="2024-01-15", s2_tile="21HVD"),
            ],
            index=[7, 7, 3],
        )
        out = extract_datacube_pixel_values(cubes, stations)
        assert out.index.tolist() == [7, 7, 3]
        assert out["s2_tile"].tolist() == stations["s2_tile"].tolist()
        assert out["in_bounds"].tolist() == [True, False, True]
        assert np.isnan(out["chl_oc3_mean"].iloc[1])


class TestPipeline:
    def _cfg(self, tmp_path, res):
        return PipelineConfig._from_dict(
            {
                "acolite": {
                    "io": {"output": str(tmp_path / "out")},
                    "s2": {"s2_target_res": res},
                    "datacube": {
                        "enabled": True,
                        "output_path": str(tmp_path / "cube" / "l2w.zarr"),
                    },
                }
            }
        )

    def test_one_cube_per_tile_and_honest_counts(self, tmp_path):
        out = tmp_path / "out"
        _l2w(out / "scene_v", tile="21HVD")
        _l2w(out / "scene_w", tile="21HWD")
        (out / "scene_bad").mkdir()
        (out / "scene_bad" / "S2A_MSI_2024_02_01_13_51_35_T21HWD_L2W.nc").write_text("x")
        cfg = self._cfg(tmp_path, 60)
        result = cfg._run_l2w_datacube()
        cube = tmp_path / "cube"
        assert result["output_paths"] == [
            str(cube / "l2w_21HVD_res60.zarr"), str(cube / "l2w_21HWD_res60.zarr"),
        ]
        assert (result["n_processed"], result["n_skipped"], result["n_error"]) == (2, 0, 1)
        again = cfg._run_l2w_datacube()
        assert (again["n_processed"], again["n_skipped"], again["n_error"]) == (0, 2, 1)

    def test_scenes_marked_as_error_are_left_out(self, tmp_path):
        out = tmp_path / "out"
        _l2w(out / "good")
        _l2w(out / "bad", when="2024_01_20_13_51_35")
        (out / "scenes_index.csv").write_text("scene,status\ngood,ok\nbad,error\n")
        result = self._cfg(tmp_path, 60)._run_l2w_datacube()
        assert (result["n_processed"], result["n_excluded"]) == (1, 1)
        with _open(result["output_paths"][0]) as ds:
            assert ds.sizes["time"] == 1

    def test_one_cube_per_resolution(self, tmp_path):
        out = tmp_path / "out"
        _l2w(out / "res20" / "s", res=20)
        _l2w(out / "res60" / "s", res=60)
        result = self._cfg(tmp_path, [20, 60])._run_l2w_datacube()
        assert result["resolutions"][20]["output_paths"][0].endswith("l2w_21HWD_res20.zarr")
        assert result["resolutions"][60]["output_paths"][0].endswith("l2w_21HWD_res60.zarr")

    def test_native_crs_is_the_default(self, tmp_path):
        assert self._cfg(tmp_path, 60).acolite.datacube.target_crs is None
