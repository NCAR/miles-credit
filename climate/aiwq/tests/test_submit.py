"""aiwq.submit: window, token file, product checks, pre-flight, and the upload calls (with a stand-in package)."""

import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from aiwq import submit
from aiwq.products import QUINTILES, VARIABLES, product_name

INIT = "2026-12-10"  # a Thursday
TOKEN = "not-a-real-token-123"


def test_window():
    opens, closes = submit.window(INIT)
    assert opens == pd.Timestamp("2026-12-10 00:00")
    assert closes == pd.Timestamp("2026-12-13 23:59:59")
    with pytest.raises(submit.SubmitError, match="Thursdays"):
        submit.window("2026-12-08")


@pytest.fixture
def token_file(tmp_path):
    path = tmp_path / "token"
    path.write_text(TOKEN + "\n")
    path.chmod(0o600)
    return path


def test_read_token(tmp_path, token_file):
    assert submit.read_token(token_file) == TOKEN
    with pytest.raises(submit.SubmitError, match="no token file"):
        submit.read_token(tmp_path / "missing")
    token_file.chmod(0o640)
    with pytest.raises(submit.SubmitError, match="chmod 600") as err:
        submit.read_token(token_file)
    assert TOKEN not in str(err.value)
    empty = tmp_path / "empty"
    empty.write_text("\n")
    empty.chmod(0o600)
    with pytest.raises(submit.SubmitError, match="empty"):
        submit.read_token(empty)


def _product(values=None):
    """A product as aiwq.products writes it: latitude ascending -90..90."""
    lat, lon = np.arange(-90, 91.5, 1.5), np.arange(0, 360, 1.5)
    if values is None:
        rng = np.random.default_rng(0)
        values = rng.dirichlet(np.ones(5), size=(lat.size, lon.size)).transpose(2, 0, 1)
    return xr.DataArray(
        values,
        dims=("quintile", "latitude", "longitude"),
        coords={"quintile": QUINTILES, "latitude": lat, "longitude": lon},
    )


def _write_products(directory, weeks=(3, 4)):
    directory.mkdir(parents=True, exist_ok=True)
    originals = {}
    for week in weeks:
        for variable in VARIABLES:
            da = _product().rename(variable)
            da.to_netcdf(directory / product_name(variable, INIT, week))
            originals[variable, week] = da
    return originals


def test_load_product_orders_latitude(tmp_path):
    da = _product()
    da.to_netcdf(tmp_path / "p.nc")
    out = submit.load_product(tmp_path / "p.nc")
    assert out.dims == ("quintile", "latitude", "longitude")
    np.testing.assert_array_equal(out["latitude"], submit.LATITUDE)
    np.testing.assert_array_equal(out.sel(latitude=60.0), da.sel(latitude=60.0))  # by value, not position


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda v: v * 0.5, "sum to"),
        (lambda v: np.where(np.arange(v.shape[1])[None, :, None] == 3, np.nan, v), "NaN"),
        (lambda v: v * np.array([2.0, 0, 0, 0, 0])[:, None, None] + 0 * v, "outside"),
    ],
)
def test_load_product_rejects(tmp_path, change, message):
    _product(change(_product().values)).to_netcdf(tmp_path / "p.nc")
    with pytest.raises(submit.SubmitError, match=message):
        submit.load_product(tmp_path / "p.nc")


def test_load_product_rejects_wrong_grid(tmp_path):
    _product().isel(longitude=slice(0, 120)).to_netcdf(tmp_path / "p.nc")
    with pytest.raises(submit.SubmitError, match="shape"):
        submit.load_product(tmp_path / "p.nc")


@pytest.fixture
def fake_package(monkeypatch):
    """A stand-in AI_WQ_package.forecast_submission that records calls and checks the working directory."""
    calls = {"sent": [], "checked": [], "cwd": set()}
    fs = types.ModuleType("AI_WQ_package.forecast_submission")

    def forecast_submission(data, variable, fc_start_date, fc_period, teamname, modelname, password):
        calls["cwd"].add(os.getcwd())
        if variable == "pr" and fc_period == "2" and calls.get("fail_pr2"):
            raise RuntimeError(f"upload refused for token {password}")
        calls["sent"].append((variable, fc_start_date, fc_period, teamname, modelname, password, data))

    def check_submission(variable, fc_start_date, fc_period, teamname, modelname, password):
        calls["checked"].append((variable, fc_period))

    fs.AI_WQ_forecast_submission = forecast_submission
    fs.AI_WQ_check_submission = check_submission
    fs.update_table_unique_identifies = lambda *a: ("ftp", "ftp")
    package = types.ModuleType("AI_WQ_package")
    package.forecast_submission = fs
    monkeypatch.setitem(sys.modules, "AI_WQ_package", package)
    monkeypatch.setitem(sys.modules, "AI_WQ_package.forecast_submission", fs)
    calls["module"] = fs
    return calls


def test_send(tmp_path, token_file, fake_package, monkeypatch):
    monkeypatch.setattr(submit, "_now", lambda: pd.Timestamp("2026-12-10 09:00"))
    products = tmp_path / "products"
    originals = _write_products(products)
    logs = []
    failed = submit.send(INIT, products, [3, 4], "TEAM", "model1", token_file, log=logs.append)
    assert failed == 0
    sent = fake_package["sent"]
    assert [(v, p) for v, _, p, *_ in sent] == [(v, p) for p in "12" for v in VARIABLES]
    assert {s[1:6] for s in sent} == {("20261210", p, "TEAM", "model1", TOKEN) for p in "12"}
    assert fake_package["checked"] == [(v, p) for p in "12" for v in VARIABLES]
    for variable, _, period, *_, data in sent:  # latitude 90..-90, values follow their latitude
        week = 3 if period == "1" else 4
        np.testing.assert_array_equal(data["latitude"], submit.LATITUDE)
        np.testing.assert_allclose(data.sel(latitude=-45.0), originals[variable, week].sel(latitude=-45.0))
    assert str(tmp_path) not in fake_package["cwd"].pop()  # ran in a temporary directory
    assert Path.cwd() != products
    assert fake_package["module"].update_table_unique_identifies is submit._skip_ftp
    receipt = (products / "SUBMITTED_TEAM_model1.txt").read_text()
    assert receipt.count("sent ") == 6 and TOKEN not in receipt
    assert not any(TOKEN in line for line in logs)


def test_send_keeps_going_and_hides_token(tmp_path, token_file, fake_package, monkeypatch):
    monkeypatch.setattr(submit, "_now", lambda: pd.Timestamp("2026-12-12 09:00"))
    fake_package["fail_pr2"] = True
    products = tmp_path / "products"
    _write_products(products)
    logs = []
    assert submit.send(INIT, products, [3, 4], "TEAM", "model1", token_file, log=logs.append) == 1
    assert len(fake_package["sent"]) == 5
    assert any("FAILED pr week 4" in line and "<token>" in line for line in logs)
    assert not any(TOKEN in line for line in logs)
    assert "FAILED  pr week 4" in (products / "SUBMITTED_TEAM_model1.txt").read_text()


def test_send_checks_everything_before_sending(tmp_path, token_file, fake_package, monkeypatch):
    monkeypatch.setattr(submit, "_now", lambda: pd.Timestamp("2026-12-10 09:00"))
    products = tmp_path / "products"
    _write_products(products)
    _product(_product().values * 0.5).rename("mslp").to_netcdf(products / product_name("mslp", INIT, 4))
    with pytest.raises(submit.SubmitError, match="sum to"):
        submit.send(INIT, products, [3, 4], "TEAM", "model1", token_file)
    assert fake_package["sent"] == []
    (products / product_name("tas", INIT, 3)).unlink()
    with pytest.raises(submit.SubmitError, match="missing product"):
        submit.send(INIT, products, [3], "TEAM", "model1", token_file)


def test_send_outside_window_and_dry_run(tmp_path, token_file, fake_package, monkeypatch):
    products = tmp_path / "products"
    _write_products(products, weeks=(3,))
    monkeypatch.setattr(submit, "_now", lambda: pd.Timestamp("2026-12-14 00:00:01"))
    with pytest.raises(submit.SubmitError, match="window"):
        submit.send(INIT, products, [3], "TEAM", "model1", token_file)
    logs = []
    assert submit.send(INIT, products, [3], "TEAM", "model1", tmp_path / "none", dry_run=True, log=logs.append) == 0
    assert any("window is closed" in line for line in logs)
    assert fake_package["sent"] == [] and not list(products.glob("SUBMITTED_*"))


def test_check(token_file, fake_package, monkeypatch):
    monkeypatch.setattr(submit, "registry_status", lambda team, model: "Active")
    assert submit.check(INIT, "TEAM", "model1", token_file, now="2026-12-10 08:00") == []
    with pytest.raises(submit.SubmitError, match="AIWQ_MODEL"):
        submit.check(INIT, "TEAM", "", token_file, now="2026-12-10 08:00")
    with pytest.raises(submit.SubmitError, match="opens"):
        submit.check(INIT, "TEAM", "model1", token_file, now="2026-12-09 23:00")
    with pytest.raises(submit.SubmitError, match="closed"):
        submit.check(INIT, "TEAM", "model1", token_file, now="2026-12-14 01:00")
    warnings = submit.check(INIT, "TEAM", "model1", token_file, now="2026-12-13 23:00")
    assert any("may not finish" in w for w in warnings)
    monkeypatch.setattr(submit, "registry_status", lambda team, model: "Withdrawn")
    with pytest.raises(submit.SubmitError, match="Withdrawn"):
        submit.check(INIT, "TEAM", "model1", token_file, now="2026-12-10 08:00")

    def offline(team, model):
        raise OSError("network unreachable")

    monkeypatch.setattr(submit, "registry_status", offline)
    warnings = submit.check(INIT, "TEAM", "model1", token_file, now="2026-12-10 08:00")
    assert any("could not read" in w for w in warnings)


def test_registry_status(monkeypatch):
    csv = (
        '\ufeff"Team name",Models_model_name,Status\nTEAM,model1,Active\nTEAM,model2,Withdrawn\nOTHER,model3,Active\n'
    ).encode()

    class Response:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return csv

    monkeypatch.setattr(submit.urllib.request, "urlopen", Response)
    assert submit.registry_status("TEAM", "model1") == "Active"
    assert submit.registry_status("TEAM", "model2") == "Withdrawn"
    with pytest.raises(submit.SubmitError, match="its models: model1, model2"):
        submit.registry_status("TEAM", "model3")
    with pytest.raises(submit.SubmitError, match="no team"):
        submit.registry_status("NOBODY", "model1")


def test_main_check_reports_errors(token_file, capsys, monkeypatch):
    monkeypatch.setattr(submit, "_now", lambda: pd.Timestamp("2026-12-10 08:00"))
    assert submit.main(["check", "--init", INIT, "--team", "TEAM", "--token-file", str(token_file)]) == 1
    assert "AIWQ_MODEL" in capsys.readouterr().err
