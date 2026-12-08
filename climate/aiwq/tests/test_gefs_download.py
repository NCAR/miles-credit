"""aiwq.gefs_download against a fake bucket: layout, resume, partial bucket, size check, --check."""

from pathlib import Path

import pytest

from aiwq import gefs_download as gd

INIT = "2026-12-10"


class FakeBucket:
    """The two gcsfs calls the module makes, over an in-memory bucket of ``{path: bytes}``."""

    def __init__(self, members=gd.MEMBERS, short=None):
        base = gd.remote_base(INIT)
        self.objects = {f"{base}/{m}/{f}": (m + f).encode() * 3 for m in members for f in gd.FILES}
        self.objects[f"{base}/c00/extra_file.nc"] = b"not needed"
        self.short = short  # a path whose download comes back truncated
        self.fetched = []

    def ls(self, path, detail=False):
        entries = [{"name": k, "size": len(v)} for k, v in self.objects.items() if k.startswith(path + "/")]
        if not entries:
            raise FileNotFoundError(path)
        return entries

    def get(self, rpaths, lpaths):
        for rpath, lpath in zip(rpaths, lpaths):
            data = self.objects[rpath]
            Path(lpath).write_bytes(data[:-1] if rpath == self.short else data)
            self.fetched.append(rpath)


def test_download_layout_and_resume(tmp_path):
    bucket = FakeBucket()
    logs = []
    gd.download(INIT, tmp_path, fs=bucket, log=logs.append)
    out = tmp_path / "gefs.20261210" / "00"
    assert len(bucket.fetched) == gd.N_FILES  # the extra file is skipped
    assert (out / "p30" / "sfc_data.tile6.nc").read_bytes() == b"p30sfc_data.tile6.nc" * 3
    assert not list(out.rglob("*.part")) and not (out / "c00" / "extra_file.nc").exists()
    assert gd.local_complete(tmp_path, INIT)
    (out / "p07" / "gfs_data.tile3.nc").write_bytes(b"cut")  # an interrupted file from an older run
    bucket.fetched.clear()
    gd.download(INIT, tmp_path, fs=bucket, log=logs.append)
    assert bucket.fetched == [f"{gd.remote_base(INIT)}/p07/gfs_data.tile3.nc"]


def test_download_refuses_a_partial_bucket(tmp_path):
    bucket = FakeBucket(members=gd.MEMBERS[:-2])
    with pytest.raises(gd.DownloadError, match="377 of 403"):
        gd.download(INIT, tmp_path, fs=bucket)
    assert bucket.fetched == []


def test_download_checks_sizes(tmp_path):
    short = f"{gd.remote_base(INIT)}/p02/gfs_ctrl.nc"
    with pytest.raises(gd.DownloadError, match="bytes, expected"):
        gd.download(INIT, tmp_path, fs=FakeBucket(short=short))
    member = tmp_path / "gefs.20261210" / "00" / "p02"
    assert not (member / "gfs_ctrl.nc").exists() and (member / "gfs_ctrl.nc.part").exists()
    assert not gd.local_complete(tmp_path, INIT)


def test_check(tmp_path, monkeypatch, capsys):
    bucket = FakeBucket(members=gd.MEMBERS[:5])
    monkeypatch.setattr(gd, "_fs", lambda: bucket)
    assert gd.main(["--init", INIT, "--gefs-root", str(tmp_path), "--check"]) == 1
    assert "65 of 403 files on the bucket" in capsys.readouterr().out
    bucket = FakeBucket()
    monkeypatch.setattr(gd, "_fs", lambda: bucket)
    assert gd.main(["--init", INIT, "--gefs-root", str(tmp_path), "--check"]) == 0
    gd.download(INIT, tmp_path, fs=bucket)
    monkeypatch.setattr(gd, "_fs", lambda: None)  # complete here: no bucket needed
    assert gd.main(["--init", INIT, "--gefs-root", str(tmp_path), "--check"]) == 0
    assert "complete in" in capsys.readouterr().out
