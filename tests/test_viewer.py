"""Tests for the forecast viewer (reader, derived fields, HTTP API, CLI wiring). Synthetic data only."""

import base64

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from credit.viewer import derived
from credit.viewer.reader import ForecastStore, parse_run_init

LAT = np.array([90.0, 45.0, 0.0, -45.0, -90.0])  # north-to-south, as the writers emit it
LON = np.array([0.0, 90.0, 180.0, 270.0])  # 0-360


def _dataset(n_time=3, start="2026-01-01T06"):
    t = pd.date_range(start, periods=n_time, freq="6h")
    shape3 = (n_time, 2, len(LAT), len(LON))
    # T encodes row index so orientation can be checked: value = 250 + row
    rows = np.broadcast_to(np.arange(len(LAT), dtype="f4")[None, None, :, None], shape3)
    return xr.Dataset(
        {
            "T": (("time", "level", "latitude", "longitude"), rows + 250, {"units": "K"}),
            "U": (("time", "level", "latitude", "longitude"), np.full(shape3, 3.0, "f4"), {"units": "m s**-1"}),
            "V": (("time", "level", "latitude", "longitude"), np.full(shape3, 4.0, "f4"), {"units": "m s**-1"}),
            "SP": (
                ("time", "latitude", "longitude"),
                np.full((n_time, len(LAT), len(LON)), 1e5, "f4"),
                {"units": "Pa"},
            ),
        },
        coords={"time": t, "level": [10, 20], "latitude": LAT, "longitude": LON},
    )


@pytest.fixture
def gen2_root(tmp_path):
    run = tmp_path / "20260101_0000Z"
    run.mkdir()
    _dataset().to_netcdf(run / "full.nc")
    return tmp_path


@pytest.fixture
def realtime_root(tmp_path):
    run = tmp_path / "2026-01-01T00Z"
    run.mkdir()
    ds = _dataset()
    for i, fhr in enumerate((6, 12, 18)):
        ds.isel(time=[i]).to_netcdf(run / f"pred_2026-01-01T00Z_{fhr:03d}.nc")
    return tmp_path


def test_parse_run_init():
    assert parse_run_init("20260101_0600Z") == pd.Timestamp("2026-01-01T06")
    assert parse_run_init("2026-01-01T12Z") == pd.Timestamp("2026-01-01T12")
    assert parse_run_init("notes") is None


def test_gen2_index_and_variables(gen2_root):
    s = ForecastStore(gen2_root)
    assert s.runs() == ["20260101_0000Z"]
    assert s.forecast_hours("20260101_0000Z") == [6, 12, 18]
    v = {x["name"]: x for x in s.variables("20260101_0000Z")}
    assert v["T"]["levels"] == [10, 20] and v["SP"]["levels"] is None
    assert v["T"]["units"] == "K"


def test_realtime_index(realtime_root):
    s = ForecastStore(realtime_root)
    assert s.forecast_hours("2026-01-01T00Z") == [6, 12, 18]


def test_single_run_dir_as_root(gen2_root):
    s = ForecastStore(gen2_root / "20260101_0000Z")
    assert s.forecast_hours("20260101_0000Z") == [6, 12, 18]


def test_field_orientation_and_lon_wrap(gen2_root):
    f = ForecastStore(gen2_root).get_field("20260101_0000Z", 12, "T", 20)
    assert f.data.shape == (5, 4) and f.data.dtype == np.float32
    # input was north-to-south (row 0 = 90N); output must be south-to-north (row 0 = 90S)
    assert list(f.lat) == sorted(f.lat)
    assert f.data[0, 0] == 254.0 and f.data[-1, 0] == 250.0
    assert list(f.lon) == [-180.0, -90.0, 0.0, 90.0]
    assert f.bounds == {"lon_min": -180.0, "lon_max": 90.0, "lat_min": -90.0, "lat_max": 90.0}


def test_field_errors(gen2_root):
    s = ForecastStore(gen2_root)
    run = "20260101_0000Z"
    with pytest.raises(KeyError):
        s.get_field(run, 99, "T", 10)  # hour
    with pytest.raises(KeyError):
        s.get_field(run, 6, "NOPE")  # variable
    with pytest.raises(KeyError):
        s.get_field(run, 6, "T", 99)  # level
    with pytest.raises(KeyError):
        s.get_field(run, 6, "T")  # 3-D needs a level
    with pytest.raises(KeyError):
        s.get_field("nope", 6, "SP")  # run


def test_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        ForecastStore(tmp_path / "does-not-exist")


def test_rescan_picks_up_new_hour(realtime_root):
    s = ForecastStore(realtime_root)
    run_dir = realtime_root / "2026-01-01T00Z"
    _dataset().isel(time=[0]).to_netcdf(run_dir / "pred_2026-01-01T00Z_024.nc")
    # a cache miss on the new hour triggers a rescan, so the lookup succeeds without a manual refresh()
    assert s.get_field("2026-01-01T00Z", 24, "SP").data.shape == (5, 4)
    assert 24 in s.forecast_hours("2026-01-01T00Z")


def test_derived_wind_speed_and_units(gen2_root):
    s = ForecastStore(gen2_root)
    run = "20260101_0000Z"
    assert "wind_speed" in [v["name"] for v in derived.derived_variables(s.variables(run))]
    w = derived.get_field(s, run, 6, "wind_speed", 10)
    assert np.allclose(w.data, 5.0)
    t = derived.convert_units(s.get_field(run, 6, "T", 10), "T")
    assert t.units == "degC" and np.isclose(t.data.min(), 250 - 273.15)
    sp = derived.convert_units(s.get_field(run, 6, "SP"), "SP")
    assert sp.units == "hPa" and np.allclose(sp.data, 1000.0)


def test_zarr_roundtrip(tmp_path):
    pytest.importorskip("zarr")
    run = tmp_path / "20260101_0000Z"
    run.mkdir()
    _dataset().to_zarr(run / "full.zarr", zarr_format=2)
    s = ForecastStore(tmp_path)
    assert s.forecast_hours("20260101_0000Z") == [6, 12, 18]
    assert s.get_field("20260101_0000Z", 6, "SP").data.shape == (5, 4)


# ---------------------------------------------------------------- HTTP API
@pytest.fixture
def client(gen2_root):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from credit.viewer.server import create_app

    return TestClient(create_app(gen2_root))


def test_api_runs_meta(client):
    assert client.get("/api/runs").json() == {"runs": ["20260101_0000Z"]}
    m = client.get("/api/meta", params={"run": "20260101_0000Z"}).json()
    assert m["forecast_hours"] == [6, 12, 18]
    assert {"T", "SP", "wind_speed"} <= {v["name"] for v in m["variables"]}
    assert client.get("/api/meta", params={"run": "nope"}).status_code == 404


def test_api_field_roundtrip(client):
    r = client.get("/api/field", params={"run": "20260101_0000Z", "fhr": 6, "var": "T", "level": 10, "convert": True})
    assert r.status_code == 200
    j = r.json()
    arr = np.frombuffer(base64.b64decode(j["data"]), dtype="<f4").reshape(j["shape"])
    assert j["shape"] == [5, 4] and j["units"] == "degC"
    assert np.isclose(arr[0, 0], 254 - 273.15, atol=1e-4)
    assert np.isclose(j["min"], arr.min()) and np.isclose(j["max"], arr.max())
    assert j["bounds"]["lat_min"] == -90.0


def test_api_field_errors(client):
    base = {"run": "20260101_0000Z", "fhr": 6, "var": "T"}
    assert client.get("/api/field", params=base).status_code == 404  # level required
    assert client.get("/api/field", params={**base, "var": "NOPE"}).status_code == 404
    assert client.get("/api/field", params={**base, "run": "../../etc"}).status_code == 404


def test_api_serves_index(client):
    r = client.get("/")
    assert r.status_code == 200 and "CREDIT forecast viewer" in r.text
    assert client.get("/vendor/autumnplot-gl/marchingsquares.wasm").status_code == 200


# ---------------------------------------------------------------- CLI
def test_cli_viewer_parses():
    from credit.cli import _build_parser

    args = _build_parser().parse_args(["viewer", "/some/dir", "--port", "8123"])
    assert args.command == "viewer" and args.path == "/some/dir" and args.port == 8123 and args.host == "127.0.0.1"
