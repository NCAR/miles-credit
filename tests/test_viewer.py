"""Tests for the forecast viewer (reader, derived fields, HTTP API, CLI wiring). Synthetic data only."""

import base64
import logging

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
    assert f.data.shape == (5, 5) and f.data.dtype == np.float32  # 4 input columns + 1 wrapped (global grid)
    # input was north-to-south (row 0 = 90N); output must be south-to-north (row 0 = 90S)
    assert list(f.lat) == sorted(f.lat)
    assert f.data[0, 0] == 254.0 and f.data[-1, 0] == 250.0
    # 0-360 input wraps to -180..90, plus the closing column at +180 (a copy of the first)
    assert list(f.lon) == [-180.0, -90.0, 0.0, 90.0, 180.0]
    assert f.bounds == {"lon_min": -180.0, "lon_max": 180.0, "lat_min": -90.0, "lat_max": 90.0}


def test_global_grid_closes_at_dateline(tmp_path):
    """The last column repeats the first, so there is no hairline gap where the map wraps at 180 degrees."""
    lon = np.arange(0, 360, 45.0)
    ds = xr.Dataset(
        {"SP": (("time", "latitude", "longitude"), np.arange(3 * 8, dtype="f4").reshape(1, 3, 8))},
        coords={"time": pd.date_range("2026-01-01T06", periods=1), "latitude": [-45.0, 0.0, 45.0], "longitude": lon},
    )
    f = ForecastStore(_write_single(tmp_path, ds)).get_field(RUN, 6, "SP")
    assert f.data.shape == (3, 9) and f.lon[0] == -180.0 and f.lon[-1] == 180.0
    assert np.array_equal(f.data[:, 0], f.data[:, -1])


def test_longitude_values_follow_their_columns(tmp_path):
    """Data that varies with longitude stays attached to the right longitude after the 0-360 -> -180..180 shift."""
    lon = np.arange(0, 360, 90.0)  # 0, 90, 180, 270
    data = np.broadcast_to(lon.astype("f4")[None, None, :], (1, 3, 4)).copy()  # value == its input longitude
    ds = xr.Dataset(
        {"SP": (("time", "latitude", "longitude"), data)},
        coords={"time": pd.date_range("2026-01-01T06", periods=1), "latitude": [-45.0, 0.0, 45.0], "longitude": lon},
    )
    f = ForecastStore(_write_single(tmp_path, ds)).get_field(RUN, 6, "SP")
    assert list(f.lon) == [-180.0, -90.0, 0.0, 90.0, 180.0]
    assert list(f.data[0]) == [180.0, 270.0, 0.0, 90.0, 180.0]


def test_grid_already_repeating_360_is_not_double_wrapped(tmp_path):
    lon = np.arange(0, 361, 90.0)  # 0..360 inclusive: first and last are the same meridian
    ds = xr.Dataset(
        {"SP": (("time", "latitude", "longitude"), np.ones((1, 3, 5), "f4"))},
        coords={"time": pd.date_range("2026-01-01T06", periods=1), "latitude": [-45.0, 0.0, 45.0], "longitude": lon},
    )
    f = ForecastStore(_write_single(tmp_path, ds)).get_field(RUN, 6, "SP")
    assert f.data.shape == (3, 5) and list(f.lon) == [-180.0, -90.0, 0.0, 90.0, 180.0]


def test_stray_data_file_in_root_does_not_hide_runs(gen2_root):
    """CREDIT writes ``<source>_grid_schema.nc`` into save_loc, which can be the directory the runs live in."""
    _dataset(n_time=1).to_netcdf(gen2_root / "ERA5_grid_schema.nc")
    s = ForecastStore(gen2_root)
    assert s.runs() == ["20260101_0000Z"]
    assert s.forecast_hours("20260101_0000Z") == [6, 12, 18]


def test_variables_with_extra_dimensions_are_not_offered(tmp_path):
    ds = _dataset(n_time=1)
    ds["P"] = (("time", "pressure", "latitude", "longitude"), np.ones((1, 3, 5, 4), "f4"))
    ds["E"] = (("time", "member", "latitude", "longitude"), np.ones((1, 1, 5, 4), "f4"))  # size-1: squeezable
    ds = ds.assign_coords(pressure=[500, 700, 850], member=[0])
    s = ForecastStore(_write_single(tmp_path, ds))
    names = {v["name"] for v in s.variables(RUN)}
    assert "P" not in names and {"T", "SP", "E"} <= names
    assert s.get_field(RUN, 6, "E").data.shape == (5, 5)


def test_partial_realtime_file_does_not_break_the_run(realtime_root):
    run = realtime_root / "2026-01-01T00Z"
    (run / "pred_2026-01-01T00Z_000.nc").write_bytes(b"half written")  # sorts first, indexed by name only
    s = ForecastStore(realtime_root)
    assert {v["name"] for v in s.variables("2026-01-01T00Z")} >= {"T", "SP"}  # read from a good file
    with pytest.raises(KeyError, match="cannot read"):
        s.get_field("2026-01-01T00Z", 0, "SP")


def test_concurrent_reads_and_refreshes(gen2_root):
    """The API runs handlers in threads; refresh and file reads must not trip over each other."""
    from concurrent.futures import ThreadPoolExecutor

    s = ForecastStore(gen2_root)

    def work(i):
        if i % 3 == 0:
            s.refresh()
        s.variables(RUN)
        return s.get_field(RUN, 6 * (1 + i % 3), "T", 10).data.shape

    with ThreadPoolExecutor(8) as ex:
        shapes = list(ex.map(work, range(60)))
    assert set(shapes) == {(5, 5)}


def test_regional_grid_is_not_wrapped(tmp_path):
    ds = xr.Dataset(
        {"SP": (("time", "latitude", "longitude"), np.ones((1, 3, 5), "f4"))},
        coords={
            "time": pd.date_range("2026-01-01T06", periods=1),
            "latitude": [30.0, 35.0, 40.0],
            "longitude": [-100.0, -95.0, -90.0, -85.0, -80.0],
        },
    )
    f = ForecastStore(_write_single(tmp_path, ds)).get_field(RUN, 6, "SP")
    assert f.data.shape == (3, 5) and f.bounds["lon_min"] == -100.0 and f.bounds["lon_max"] == -80.0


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
    assert s.get_field("2026-01-01T00Z", 24, "SP").data.shape == (5, 5)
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


def _wind_root(tmp_path, u3, v3, u2=None, v2=None, u3_val=3.0, v3_val=4.0):
    """A run with 3-D wind components named u3/v3 (and optional 2-D ones), valued u3_val/v3_val."""
    shape3 = (1, 2, len(LAT), len(LON))
    d3 = ("time", "level", "latitude", "longitude")
    d2 = ("time", "latitude", "longitude")
    vars_ = {u3: (d3, np.full(shape3, u3_val, "f4"), {"units": "m s**-1"}), v3: (d3, np.full(shape3, v3_val, "f4"))}
    if u2:
        shape2 = (1, len(LAT), len(LON))
        vars_[u2] = (d2, np.full(shape2, 6.0, "f4"), {"units": "m s**-1"})
        vars_[v2] = (d2, np.full(shape2, 8.0, "f4"))
    ds = xr.Dataset(
        vars_,
        coords={
            "time": pd.date_range("2026-01-01T06", periods=1),
            "level": [10, 20],
            "latitude": LAT,
            "longitude": LON,
        },
    )
    return _write_single(tmp_path, ds)


def test_wind_speed_from_era5_style_names(tmp_path):
    """Configs that keep the long ERA5 names (u_component_of_wind, VAR_10U, ...) still get wind speed."""
    root = _wind_root(tmp_path, "u_component_of_wind", "v_component_of_wind", "VAR_10U", "VAR_10V")
    s = ForecastStore(root)
    names = {v["name"]: v for v in derived.derived_variables(s.variables(RUN))}
    assert names["wind_speed"]["levels"] == [10, 20]  # 3-D pair
    assert names["wind_speed_10m"]["levels"] is None  # 2-D 10 m pair
    assert np.allclose(derived.get_field(s, RUN, 6, "wind_speed", 10).data, 5.0)  # hypot(3, 4)
    assert np.allclose(derived.get_field(s, RUN, 6, "wind_speed_10m").data, 10.0)  # hypot(6, 8)


def test_wind_speed_short_names_win_when_both_exist(tmp_path):
    root = _wind_root(tmp_path, "U", "V")
    ds = xr.open_dataset(root / RUN / "full.nc").load()
    ds = ds.assign(
        u_component_of_wind=ds["U"] * 0 + 30.0,
        v_component_of_wind=ds["V"] * 0 + 40.0,
    )
    ds.to_netcdf(root / RUN / "full2.nc")
    (root / RUN / "full.nc").unlink()
    s = ForecastStore(root)
    assert np.allclose(derived.get_field(s, RUN, 6, "wind_speed", 10).data, 5.0)  # U/V (3, 4), not (30, 40)
    assert len([v for v in derived.derived_variables(s.variables(RUN)) if v["name"] == "wind_speed"]) == 1


def test_wind_speed_not_offered_without_components(gen2_root):
    s = ForecastStore(gen2_root)
    out = derived.derived_variables([v for v in s.variables(RUN) if v["name"] not in ("U", "V")])
    assert [v["name"] for v in out] == []
    with pytest.raises(KeyError, match="needs"):
        derived.get_field(
            ForecastStore(
                _write_single(
                    gen2_root / "x",
                    xr.Dataset(
                        {"SP": (("time", "latitude", "longitude"), np.ones((1, 5, 4), "f4"))},
                        coords={"time": pd.date_range("2026-01-01T06", periods=1), "latitude": LAT, "longitude": LON},
                    ),
                )
            ),
            RUN,
            6,
            "wind_speed",
            10,
        )


def _no_units_root(tmp_path):
    """Output like `output.metadata: null` produces: well-known names, but no `units` attributes at all."""
    d3 = ("time", "level", "latitude", "longitude")
    d2 = ("time", "latitude", "longitude")
    s3, s2 = (1, 2, len(LAT), len(LON)), (1, len(LAT), len(LON))
    ds = xr.Dataset(
        {
            "temperature": (d3, np.full(s3, 250.0, "f4")),
            "specific_humidity": (d3, np.full(s3, 0.002, "f4")),
            "u_component_of_wind": (d3, np.full(s3, 3.0, "f4")),
            "v_component_of_wind": (d3, np.full(s3, 4.0, "f4")),
            "surface_pressure": (d2, np.full(s2, 1e5, "f4")),
            "mystery": (d2, np.ones(s2, "f4")),
        },
        coords={
            "time": pd.date_range("2026-01-01T06", periods=1),
            "level": [500, 850],
            "latitude": LAT,
            "longitude": LON,
        },
    )
    return _write_single(tmp_path, ds)


def test_fallback_units_fill_in_known_names_only(tmp_path):
    s = ForecastStore(_no_units_root(tmp_path))
    t = derived.get_field(s, RUN, 6, "temperature", 500)
    assert t.units == "K" and t.units_inferred is True
    assert derived.get_field(s, RUN, 6, "surface_pressure").units == "Pa"
    unknown = derived.get_field(s, RUN, 6, "mystery")
    assert unknown.units is None and unknown.units_inferred is False  # never guess for unlisted names
    w = derived.get_field(s, RUN, 6, "wind_speed", 500)
    assert w.units == "m s**-1" and w.units_inferred is True and np.allclose(w.data, 5.0)


def test_file_units_are_never_overridden(tmp_path):
    """The file's own units must win even when they CONTRADICT the fallback table.

    (Matching units would not prove anything: the fallback gives T=K, so a file that also says K passes either way.)
    """
    d2 = ("time", "latitude", "longitude")
    vals = np.full((1, len(LAT), len(LON)), 20.0, "f4")
    ds = xr.Dataset(
        {
            "T": (d2, vals, {"units": "degC"}),  # table says K
            "SP": (d2, vals, {"units": "hPa"}),  # table says Pa
            "Q": (d2, vals, {"units": ""}),  # explicit but empty: still stated by the file, so not replaced
            "U": (d2, vals),  # no attribute at all: the one case the fallback applies to
        },
        coords={"time": pd.date_range("2026-01-01T06", periods=1), "latitude": LAT, "longitude": LON},
    )
    s = ForecastStore(_write_single(tmp_path, ds))
    got = {n: derived.get_field(s, RUN, 6, n) for n in ("T", "SP", "Q", "U")}
    assert (got["T"].units, got["T"].units_inferred) == ("degC", False)
    assert (got["SP"].units, got["SP"].units_inferred) == ("hPa", False)
    assert (got["Q"].units, got["Q"].units_inferred) == ("", False)
    assert (got["U"].units, got["U"].units_inferred) == ("m s**-1", True)
    # the variable list used by /api/meta follows the same rule
    listed = {v["name"]: (v["units"], v["units_inferred"]) for v in derived.fill_default_units(s.variables(RUN))}
    assert listed == {"T": ("degC", False), "SP": ("hPa", False), "Q": ("", False), "U": ("m s**-1", True)}
    # and the toggle must not convert a field already in degC / hPa as if it were K / Pa
    assert derived.convert_units(got["T"], "T").units == "degC" and not derived.is_convertible("degC", "T")
    assert np.allclose(derived.convert_units(got["T"], "T").data, 20.0)


def test_fill_default_units_in_variable_list(tmp_path):
    s = ForecastStore(_no_units_root(tmp_path))
    by_name = {v["name"]: v for v in derived.fill_default_units(s.variables(RUN))}
    assert by_name["temperature"]["units"] == "K" and by_name["temperature"]["units_inferred"] is True
    assert by_name["mystery"]["units"] is None and by_name["mystery"]["units_inferred"] is False


def test_convert_keeps_inferred_flag(tmp_path):
    s = ForecastStore(_no_units_root(tmp_path))
    c = derived.convert_units(derived.get_field(s, RUN, 6, "temperature", 500), "temperature")
    assert c.units == "degC" and c.units_inferred is True and np.isclose(c.data[0, 0], 250 - 273.15)


def test_is_convertible():
    assert derived.is_convertible("K", "T") and derived.is_convertible("Pa", "SP")
    assert derived.is_convertible("m**2 s**-2", "Z500") and not derived.is_convertible("m**2 s**-2", "T")
    assert not derived.is_convertible("m s**-1", "U")
    assert not derived.is_convertible(None, "temperature")  # no units attribute, as with metadata: null


def test_convert_units_leaves_unconvertible_field_untouched(gen2_root):
    f = ForecastStore(gen2_root).get_field("20260101_0000Z", 6, "U", 10)
    assert derived.convert_units(f, "U") is f


def test_zarr_roundtrip(tmp_path):
    pytest.importorskip("zarr")
    run = tmp_path / "20260101_0000Z"
    run.mkdir()
    _dataset().to_zarr(run / "full.zarr", zarr_format=2)
    s = ForecastStore(tmp_path)
    assert s.forecast_hours("20260101_0000Z") == [6, 12, 18]
    assert s.get_field("20260101_0000Z", 6, "SP").data.shape == (5, 5)


RUN = "20260101_0000Z"


def _write_single(tmp_path, ds):
    (tmp_path / RUN).mkdir(parents=True)
    ds.to_netcdf(tmp_path / RUN / "full.nc")
    return tmp_path


def _gaussian_like_root(tmp_path):
    lat = np.array([88.0, 60.0, 20.0, -20.0, -60.0, -88.0])
    ds = xr.Dataset(
        {"SP": (("time", "latitude", "longitude"), np.ones((1, 6, 4), "f4"))},
        coords={"time": pd.date_range("2026-01-01T06", periods=1), "latitude": lat, "longitude": LON},
    )
    return _write_single(tmp_path, ds)


def _curvilinear_root(tmp_path):
    ds = xr.Dataset(
        {"T2": (("time", "y", "x"), np.ones((1, 3, 4), "f4"))},
        coords={
            "time": pd.date_range("2026-01-01T06", periods=1),
            "latitude": (("y", "x"), np.zeros((3, 4))),
            "longitude": (("y", "x"), np.zeros((3, 4))),
        },
    )
    return _write_single(tmp_path, ds)


def test_non_uniform_latitude_rejected(tmp_path):
    store = ForecastStore(_gaussian_like_root(tmp_path))
    with pytest.raises(ValueError, match="not evenly spaced"):
        store.get_field(RUN, 6, "SP")


def test_float32_quarter_degree_grid_is_accepted(tmp_path):
    """Real 0.25-degree coordinates stored as float32 carry rounding noise; that must not trip the check."""
    lat = np.linspace(90, -90, 721).astype("f4")
    lon = np.arange(0, 360, 0.25).astype("f4")
    ds = xr.Dataset(
        {"SP": (("time", "latitude", "longitude"), np.ones((1, 721, 1440), "f4"))},
        coords={"time": pd.date_range("2026-01-01T06", periods=1), "latitude": lat, "longitude": lon},
    )
    f = ForecastStore(_write_single(tmp_path, ds)).get_field(RUN, 6, "SP")
    assert f.data.shape == (721, 1441)  # 1440 columns + the wrapped closing column


def test_curvilinear_grid_rejected_with_clear_error(tmp_path):
    store = ForecastStore(_curvilinear_root(tmp_path))
    with pytest.raises(ValueError, match="curvilinear"):
        store.variables(RUN)
    with pytest.raises(ValueError, match="curvilinear"):
        store.get_field(RUN, 6, "T2")


def test_noleap_calendar_forecast_hours(tmp_path):
    pytest.importorskip("cftime")
    t = xr.date_range("2026-01-02T06", periods=3, freq="6h", calendar="noleap", use_cftime=True)
    run = "20260102_0000Z"
    (tmp_path / run).mkdir()
    _dataset().assign_coords(time=t).to_netcdf(tmp_path / run / "full.nc")
    s = ForecastStore(tmp_path)
    assert s.forecast_hours(run) == [6, 12, 18]
    assert s.get_field(run, 12, "SP").data.shape == (5, 5)


def test_refresh_reopens_only_changed_files(gen2_root, monkeypatch):
    import credit.viewer.reader as reader

    s = ForecastStore(gen2_root)
    opened = []
    real_open = reader._open
    monkeypatch.setattr(reader, "_open", lambda p: (opened.append(p), real_open(p))[1])

    s.refresh()
    s.refresh()
    assert opened == []  # nothing changed, so no file is re-opened

    _dataset(n_time=4).to_netcdf(gen2_root / RUN / "full.nc")  # file grows by one step
    s.refresh()
    assert len(opened) == 1
    assert s.forecast_hours(RUN) == [6, 12, 18, 24]


def test_unreadable_file_is_skipped_with_a_single_warning(gen2_root, caplog):
    (gen2_root / RUN / "bad.nc").write_bytes(b"this is not netcdf")
    with caplog.at_level(logging.WARNING, logger="credit.viewer.reader"):
        s = ForecastStore(gen2_root)
        s.refresh()
        s.refresh()
    assert s.forecast_hours(RUN) == [6, 12, 18]  # the good file is still served
    assert caplog.text.count("skipping") == 1  # warned once, not on every refresh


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
    assert j["shape"] == [5, 5] and j["units"] == "degC"
    assert j["bounds"]["lon_min"] == -180.0 and j["bounds"]["lon_max"] == 180.0
    assert j["convertible"] is True  # K can be shown as degC
    assert np.isclose(arr[0, 0], 254 - 273.15, atol=1e-4)
    assert np.isclose(j["min"], arr.min()) and np.isclose(j["max"], arr.max())
    assert j["bounds"]["lat_min"] == -90.0


def test_api_convertible_flag_does_not_depend_on_the_toggle(client):
    """The page uses `convertible` to skip a re-fetch, so it must describe the field, not the request."""
    base = {"run": "20260101_0000Z", "fhr": 6}
    for convert in (False, True):
        t = client.get("/api/field", params={**base, "var": "T", "level": 10, "convert": convert}).json()
        u = client.get("/api/field", params={**base, "var": "U", "level": 10, "convert": convert}).json()
        assert t["convertible"] is True
        assert u["convertible"] is False and u["units"] == "m s**-1"  # m/s: nothing to convert either way
    # and unconvertible data is identical whichever way the toggle is set
    a = client.get("/api/field", params={**base, "var": "U", "level": 10, "convert": False}).json()["data"]
    b = client.get("/api/field", params={**base, "var": "U", "level": 10, "convert": True}).json()["data"]
    assert a == b


def test_api_reports_inferred_units(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from credit.viewer.server import create_app

    c = TestClient(create_app(_no_units_root(tmp_path)))
    meta = {v["name"]: v for v in c.get("/api/meta", params={"run": RUN}).json()["variables"]}
    assert meta["temperature"]["units"] == "K" and meta["wind_speed"]["units"] == "m s**-1"
    assert meta["mystery"]["units"] is None
    q = {"run": RUN, "fhr": 6, "var": "temperature", "level": 500}
    raw = c.get("/api/field", params=q).json()
    assert raw["units"] == "K" and raw["units_inferred"] is True and raw["convertible"] is True
    conv = c.get("/api/field", params={**q, "convert": True}).json()
    assert conv["units"] == "degC" and conv["units_inferred"] is True
    # a variable the table does not know stays unlabelled and unconvertible
    mystery = c.get("/api/field", params={"run": RUN, "fhr": 6, "var": "mystery"}).json()
    assert mystery["units"] is None and mystery["units_inferred"] is False and mystery["convertible"] is False


def test_api_field_is_gzip_compressed(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from credit.viewer.server import create_app

    lat = np.linspace(90, -90, 91).astype("f4")
    lon = np.arange(0, 360, 2.0).astype("f4")
    ds = xr.Dataset(
        {"SP": (("time", "latitude", "longitude"), np.ones((1, 91, 180), "f4"))},
        coords={"time": pd.date_range("2026-01-01T06", periods=1), "latitude": lat, "longitude": lon},
    )
    c = TestClient(create_app(_write_single(tmp_path, ds)))
    r = c.get("/api/field", params={"run": RUN, "fhr": 6, "var": "SP"}, headers={"Accept-Encoding": "gzip"})
    assert r.status_code == 200 and r.headers.get("content-encoding") == "gzip"
    j = r.json()  # httpx decompresses transparently; the payload must still decode to the full field
    arr = np.frombuffer(base64.b64decode(j["data"]), dtype="<f4").reshape(j["shape"])
    assert arr.shape == (91, 181) and np.all(arr == 1.0)


def test_api_field_errors(client):
    base = {"run": "20260101_0000Z", "fhr": 6, "var": "T"}
    assert client.get("/api/field", params=base).status_code == 404  # level required
    assert client.get("/api/field", params={**base, "var": "NOPE"}).status_code == 404
    assert client.get("/api/field", params={**base, "run": "../../etc"}).status_code == 404


def test_api_unsupported_grids_return_422(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from credit.viewer.server import create_app

    gaussian = TestClient(create_app(_gaussian_like_root(tmp_path / "g")))
    r = gaussian.get("/api/field", params={"run": RUN, "fhr": 6, "var": "SP"})
    assert r.status_code == 422 and "evenly spaced" in r.json()["detail"]

    curvi = TestClient(create_app(_curvilinear_root(tmp_path / "c")))
    r = curvi.get("/api/meta", params={"run": RUN})
    assert r.status_code == 422 and "curvilinear" in r.json()["detail"]


def test_api_serves_index(client):
    r = client.get("/")
    assert r.status_code == 200 and "CREDIT Viewer" in r.text
    assert client.get("/vendor/autumnplot-gl/marchingsquares.wasm").status_code == 200


# ---------------------------------------------------------------- CLI
def test_cli_viewer_parses():
    from credit.cli import _build_parser

    args = _build_parser().parse_args(["viewer", "/some/dir", "--port", "8123"])
    assert args.command == "viewer" and args.path == "/some/dir" and args.port == 8123 and args.host == "127.0.0.1"


# ---------------------------------------------------------------- review follow-ups
def test_geopotential_long_name_converts_to_dam():
    assert derived.is_convertible("m**2 s**-2", "geopotential")
    assert derived.is_convertible("m**2 s**-2", "Z500")
    assert not derived.is_convertible("m**2 s**-2", "temperature")


def test_wind_speed_falls_through_when_a_component_is_missing(tmp_path):
    """U exists without V, but the ERA5-named pair is complete: wind_speed must use the second pair."""
    ds = _dataset(n_time=1).drop_vars(["V"])  # short names U (no V) ...
    ds["u_component_of_wind"] = ds["U"] * 0 + 3.0
    ds["v_component_of_wind"] = ds["U"] * 0 + 4.0
    store = ForecastStore(_write_single(tmp_path, ds))
    f = derived.get_field(store, RUN, 6, "wind_speed", 10)
    assert np.allclose(f.data, 5.0)


def test_regional_grid_ending_at_180_is_not_wrapped_to_the_west(tmp_path):
    lon = np.array([150.0, 160.0, 170.0, 180.0])
    ds = xr.Dataset(
        {"SP": (("time", "latitude", "longitude"), np.arange(12, dtype="f4").reshape(1, 3, 4))},
        coords={"time": pd.date_range("2026-01-01T06", periods=1), "latitude": [30.0, 35.0, 40.0], "longitude": lon},
    )
    f = ForecastStore(_write_single(tmp_path, ds)).get_field(RUN, 6, "SP")
    assert list(f.lon) == [150.0, 160.0, 170.0, 180.0] and f.data.shape == (3, 4)


def _client_for(root, host):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from credit.viewer.server import create_app

    return TestClient(create_app(root, host=host))


@pytest.mark.parametrize("header", ["localhost:8000", "127.0.0.1:8000", "[::1]:8000", "LOCALHOST"])
def test_loopback_server_accepts_loopback_host_headers(gen2_root, header):
    r = _client_for(gen2_root, "127.0.0.1").get("/api/runs", headers={"Host": header})
    assert r.status_code == 200


@pytest.mark.parametrize("header", ["evil.example", "evil.example:8000", "localhost.evil.example", ""])
def test_loopback_server_rejects_other_host_headers(gen2_root, header):
    """A web page reaching the server through a rebinding hostname must get a 400, not data."""
    r = _client_for(gen2_root, "127.0.0.1").get("/api/runs", headers={"Host": header})
    assert r.status_code == 400


def test_non_loopback_bind_does_not_filter_host_headers(gen2_root):
    r = _client_for(gen2_root, "0.0.0.0").get("/api/runs", headers={"Host": "casper-login.example"})
    assert r.status_code == 200


def _viewer_args(path, host="127.0.0.1", port=8123):
    import argparse

    return argparse.Namespace(path=str(path), host=host, port=port)


def test_cli_viewer_reports_missing_uvicorn(monkeypatch, gen2_root):
    import sys

    from credit.cli._viewer import _viewer

    monkeypatch.setitem(sys.modules, "uvicorn", None)  # makes `import uvicorn` raise ImportError
    with pytest.raises(SystemExit, match="pip install"):
        _viewer(_viewer_args(gen2_root))


def test_cli_viewer_reports_missing_directory(tmp_path):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")  # noqa: F841
    from credit.cli._viewer import _viewer

    with pytest.raises(SystemExit, match="not found"):
        _viewer(_viewer_args(tmp_path / "nope"))


def test_cli_viewer_starts_uvicorn_with_the_bind_address(monkeypatch, gen2_root, capsys):
    pytest.importorskip("fastapi")
    uvicorn = pytest.importorskip("uvicorn")
    from credit.cli._viewer import _viewer

    calls = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.update(app=app, **kw))
    _viewer(_viewer_args(gen2_root, port=8123))
    assert calls["host"] == "127.0.0.1" and calls["port"] == 8123
    out = capsys.readouterr().out
    assert "1 run(s)" in out and "ssh -L 8123:localhost:8123" in out


# ---------------------------------------------------------------- styles, units, valid times
def test_unit_options_and_convert_to():
    assert derived.unit_options("K", "T") == ["K", "degC", "degF"]
    assert derived.unit_options("m s**-1", "U") == ["m s**-1", "kt", "mph", "km/h"]
    assert derived.unit_options("m**2 s**-2", "Z500")[1] == "dam"
    assert derived.unit_options("m**2 s**-2", "T") == [] and derived.unit_options(None, "T") == []
    f = derived.Field(np.array([[273.15, 373.15]], "f4"), np.array([0.0]), np.array([0.0, 1.0]), "K")
    assert np.allclose(derived.convert_to(f, "T", "degC").data, [[0.0, 100.0]], atol=1e-4)
    assert np.allclose(derived.convert_to(f, "T", "degF").data, [[32.0, 212.0]], atol=1e-3)
    assert derived.convert_to(f, "T", "K") is f
    with pytest.raises(ValueError, match="cannot show"):
        derived.convert_to(f, "T", "hPa")
    wind = derived.Field(np.array([[10.0]], "f4"), np.array([0.0]), np.array([0.0]), "m s**-1")
    assert np.allclose(derived.convert_to(wind, "U", "kt").data, 19.43844, atol=1e-4)
    assert not derived.is_convertible("m s**-1", "U")  # no *default* conversion for wind


def test_load_styles_defaults_resolve_and_match():
    from credit.viewer.styles import load_styles, style_name

    s = load_styles()
    assert s["default_basemap"] in s["basemaps"] and "plain" in s["basemaps"]
    t = s["variable_types"]["temperature"]
    assert t["colormap"] == "rdylbu_r" and t["units"] == "degC" and t["range"] == [-40, 40]
    assert s["variable_types"]["geopotential"]["range"] is None  # falls back to default_style
    assert style_name(s, "T", "K") == "temperature"  # by name
    assert style_name(s, "anything", "Pa") == "pressure"  # by units
    assert style_name(s, "anything", "furlongs") == "default"


def test_user_styles_are_merged_and_validated(tmp_path):
    from credit.viewer.styles import load_styles

    user = tmp_path / "mine.yaml"
    user.write_text(
        "colormaps:\n  mine: ['#000000', '#ffffff']\n"
        "variable_types:\n  temperature:\n    colormap: mine\n    range: [-10, 10]\n"
        "  radar:\n    names: [refc]\n    colormap: mine\n"
    )
    s = load_styles(user)
    assert s["variable_types"]["temperature"]["colormap"] == "mine"
    assert s["variable_types"]["temperature"]["units"] == "degC"  # untouched keys survive the merge
    assert s["variable_types"]["temperature"]["names"][0] == "T"
    assert "radar" in s["variable_types"] and "ncar" in s["colormaps"]

    bad = tmp_path / "bad.yaml"
    for text, msg in [
        ("variable_types:\n  temperature:\n    colormap: nope\n", "unknown colormap"),
        ("variable_types:\n  temperature:\n    range: [5, 1]\n", "range must be"),
        ("variable_types:\n  temperature:\n    contour_interval: -2\n", "contour_interval"),
        ("colormaps:\n  x: ['red']\n", "colormaps.x"),
        ("default_basemap: nowhere\n", "default_basemap"),
        ("surprise: 1\n", "unknown top-level"),
        ("- just\n- a list\n", "mapping"),
    ]:
        bad.write_text(text)
        with pytest.raises(ValueError, match=msg):
            load_styles(bad)
    with pytest.raises(FileNotFoundError):
        load_styles(tmp_path / "missing.yaml")


def test_api_styles_meta_and_units(client):
    styles = client.get("/api/styles").json()
    assert "temperature" in styles["variable_types"] and styles["basemaps"]
    meta = client.get("/api/meta", params={"run": RUN}).json()
    assert meta["init"] == "2026-01-01T00:00Z"
    assert meta["valid_times"] == ["2026-01-01T06:00Z", "2026-01-01T12:00Z", "2026-01-01T18:00Z"]
    v = {x["name"]: x for x in meta["variables"]}
    assert v["T"]["unit_options"] == ["K", "degC", "degF"] and v["T"]["style"] == "temperature"
    assert v["wind_speed"]["unit_options"][1] == "kt" and v["SP"]["style"] == "pressure"
    base = {"run": RUN, "fhr": 6, "var": "T", "level": 10}
    k = client.get("/api/field", params=base).json()
    f = client.get("/api/field", params={**base, "units": "degF"}).json()
    assert f["units"] == "degF" and f["unit_options"] == ["K", "degC", "degF"]
    arr_k = np.frombuffer(base64.b64decode(k["data"]), "<f4")
    arr_f = np.frombuffer(base64.b64decode(f["data"]), "<f4")
    assert np.allclose(arr_f, (arr_k - 273.15) * 1.8 + 32, atol=1e-2)
    assert client.get("/api/field", params={**base, "units": "hPa"}).status_code == 422


def test_meta_without_init_time_has_no_valid_times(tmp_path):
    ds = _dataset(n_time=1)
    (tmp_path / "scratch_run").mkdir()
    ds.to_netcdf(tmp_path / "scratch_run" / "full.nc")
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from credit.viewer.server import create_app

    c = TestClient(create_app(tmp_path / "scratch_run"))
    meta = c.get("/api/meta", params={"run": "scratch_run"}).json()
    assert meta["init"] is None and meta["valid_times"] is None


def test_cli_viewer_rejects_bad_styles_file(gen2_root, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from credit.cli._viewer import _viewer

    bad = tmp_path / "bad.yaml"
    bad.write_text("default_basemap: nowhere\n")
    args = _viewer_args(gen2_root)
    args.styles = str(bad)
    with pytest.raises(SystemExit, match="default_basemap"):
        _viewer(args)


def test_page_assets_are_served_and_branded(client):
    """Every local file the page references exists, and the NSF NCAR logo and acknowledgment are present."""
    import re

    html = client.get("/").text
    for src in re.findall(r'(?:src|href)="((?!https?:|data:|#)[^"]+)"', html):
        assert client.get("/" + src).status_code == 200, src
    assert "NSF-NCAR_Logo_Color_RGB.png" in html and "NSF NCAR, operated by UCAR" in html
    assert "managed by the University Corporation for Atmospheric Research" in " ".join(
        html.split()
    )  # required NSF statement
    assert "NSF-NCAR" not in html.replace("NSF-NCAR_Logo", "")  # naming: "NSF NCAR", never "NSF-NCAR"


def test_page_has_time_bar_above_map_and_share_controls(client):
    """The time bar sits between the header and the map, and the page offers Copy link, Preload and overlays."""
    html = client.get("/").text
    assert html.index("</header>") < html.index('id="timebar"') < html.index("<main>")
    for marker in (
        'id="copyBtn"',
        'id="preloadChk"',
        'id="bdStates"',
        'id="bdCoast"',
        'id="basemapSel"',
        'id="aboutBox"',
        "img/favicon.svg",
        'id="opacity"',
        "ScaleControl",
    ):
        assert marker in html, marker
