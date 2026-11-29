"""Environmental-data distribution (manifest, checksums, installer) and v0.3.0 defaults."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest

import foramcalcipy as fc
from foramcalcipy import datasets as ds

REPO = Path(__file__).resolve().parents[1]
REAL = fc.native_product_available()


def _fake_manifest(tmp_path, monkeypatch, payloads: "dict[str, bytes]"):
    """Point the module at a tiny manifest so the installer logic runs without 500 MB files."""
    assets = []
    for i, (name, data) in enumerate(payloads.items()):
        assets.append({
            "id": f"a{i}", "filename": name, "install_dir": "raw" if i % 2 == 0 else "native", "role": "t",
            "env_var": f"FORAMCALCIPY_TEST_{i}", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "derived": False, "release_asset": name, "upstream_url": None, "attribution": "t",
        })
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"release_base_url": "https://invalid.invalid/", "assets": assets}))
    monkeypatch.setattr(ds, "_MANIFEST", manifest)
    monkeypatch.setenv("FORAMCALCIPY_DATA_DIR", str(tmp_path / "data"))
    return assets


# --- manifest ----------------------------------------------------------------------------------------


def test_manifest_lists_the_three_native_products_with_checksums():
    header, assets = ds.load_manifest()
    assert {a.filename for a in assets} == {
        "calculated_d18O_v1_1.nc", "woa23_decav_t_an_0.25deg_giss_levels.nc", "ETOPO_2022_v1_60s_N90W180_bed.nc"}
    for a in assets:
        assert re.fullmatch(r"[0-9a-f]{64}", a.sha256) and a.bytes > 0
        assert a.install_dir in ("raw", "native")
    assert header["release_tag"] == f"v{fc.__version__}" and header["release_base_url"].endswith(f"/v{fc.__version__}/")
    by_id = {a.id: a for a in assets}
    assert by_id["giss_d18o"].sha256 == fc.environment.GISS_V11_SHA256
    assert by_id["etopo2022_60s_bed"].sha256 == fc.environment.ETOPO_2022_SHA256


def test_manifest_matches_the_prepared_native_manifest_when_present():
    local = REPO / "data" / "native" / "MANIFEST.json"
    if not local.exists():
        pytest.skip("data/native/MANIFEST.json not present")
    prod = next(iter(json.loads(local.read_text())["products"].values()))
    a = {x.id: x for x in ds.load_manifest()[1]}["woa23_t_an_025"]
    assert (a.sha256, a.bytes) == (prod["sha256"], prod["bytes"])
    assert a.derived_from["sha256"] == prod["source_sha256"]


# --- installer ---------------------------------------------------------------------------------------


def test_install_from_local_directory_verifies_and_places_files(tmp_path, monkeypatch):
    payloads = {"x.nc": b"alpha" * 100, "y.nc": b"beta" * 100}
    _fake_manifest(tmp_path, monkeypatch, payloads)
    src = tmp_path / "src"
    src.mkdir()
    for n, d in payloads.items():
        (src / n).write_bytes(d)
    recs = ds.install(from_dir=src, say=lambda *_: None)
    assert [r["state"] for r in recs] == ["ok", "ok"]
    assert (tmp_path / "data" / "raw" / "x.nc").read_bytes() == payloads["x.nc"]
    assert (tmp_path / "data" / "native" / "y.nc").read_bytes() == payloads["y.nc"]
    assert not list((tmp_path / "data").rglob("*.part"))
    ds.install(from_dir=tmp_path / "does_not_exist", say=lambda *_: None)  # all verified: nothing to fetch


def test_corrupted_source_is_rejected_and_nothing_is_installed(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, {"x.nc": b"alpha" * 100})
    src = tmp_path / "src"
    src.mkdir()
    (src / "x.nc").write_bytes(b"alpha" * 99 + b"alphb")  # same size, wrong content
    with pytest.raises(ds.DataInstallError, match="checksum_mismatch"):
        ds.install(from_dir=src, say=lambda *_: None)
    assert not (tmp_path / "data" / "raw" / "x.nc").exists()
    assert not list((tmp_path / "data").rglob("*.part"))


def test_existing_corrupted_file_is_never_overwritten_without_force(tmp_path, monkeypatch):
    payload = b"alpha" * 100
    _fake_manifest(tmp_path, monkeypatch, {"x.nc": payload})
    target = tmp_path / "data" / "raw" / "x.nc"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"user file")
    src = tmp_path / "src"
    src.mkdir()
    (src / "x.nc").write_bytes(payload)
    with pytest.raises(ds.DataInstallError, match="NOT overwritten"):
        ds.install(from_dir=src, say=lambda *_: None)
    assert target.read_bytes() == b"user file"
    assert ds.status(full=True)[0]["state"] == "wrong_size"
    ds.install(from_dir=src, force=True, say=lambda *_: None)
    assert target.read_bytes() == payload


def test_unreachable_download_reports_source_and_leaves_no_partial_file(tmp_path, monkeypatch):
    _fake_manifest(tmp_path, monkeypatch, {"x.nc": b"alpha"})
    monkeypatch.setattr(ds, "_download", lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    with pytest.raises(ds.DataInstallError, match="offline"):
        ds.install(say=lambda *_: None)
    assert not list((tmp_path / "data").rglob("x.nc*"))


def test_status_distinguishes_missing_wrong_size_and_corrupt(tmp_path, monkeypatch):
    payload = b"0123456789"
    _fake_manifest(tmp_path, monkeypatch, {"x.nc": payload})
    p = tmp_path / "data" / "raw" / "x.nc"
    assert ds.status()[0]["state"] == "missing"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"short")
    assert ds.status()[0]["state"] == "wrong_size"
    p.write_bytes(b"9876543210")
    assert ds.status()[0]["state"] == "ok"            # size-only check
    assert ds.verify()[0]["state"] == "checksum_mismatch"  # full check
    p.write_bytes(payload)
    assert ds.verify()[0]["state"] == "ok"


def test_upstream_only_source_is_refused_for_a_derived_product():
    _, assets = ds.load_manifest()
    derived = next(a for a in assets if a.derived)
    with pytest.raises(ds.DataInstallError, match="derived product"):
        ds._urls(derived, ds.load_manifest()[0], "upstream")


def test_cli_status_returns_nonzero_when_something_is_missing(tmp_path, monkeypatch, capsys):
    _fake_manifest(tmp_path, monkeypatch, {"x.nc": b"abc"})
    assert ds.main(["status"]) == 1
    assert "missing" in capsys.readouterr().out


# --- locations and overrides -------------------------------------------------------------------------


def test_data_dir_and_per_file_environment_variable_overrides(tmp_path, monkeypatch):
    monkeypatch.setenv("FORAMCALCIPY_DATA_DIR", str(tmp_path))
    assert fc.default_giss_path() == tmp_path / "raw" / "calculated_d18O_v1_1.nc"
    assert fc.environment.default_etopo_path() == tmp_path / "raw" / "ETOPO_2022_v1_60s_N90W180_bed.nc"
    assert fc.environment.default_temperature_product_path().parent == tmp_path / "native"
    monkeypatch.setenv("FORAMCALCIPY_GISS_D18O", str(tmp_path / "elsewhere.nc"))
    assert fc.default_giss_path() == tmp_path / "elsewhere.nc"
    assert ds.asset_path("giss_d18o") == tmp_path / "elsewhere.nc"


def test_missing_products_raise_actionable_errors_and_never_fall_back(tmp_path, monkeypatch):
    monkeypatch.setenv("FORAMCALCIPY_DATA_DIR", str(tmp_path))
    assert not fc.native_product_available()
    for call in (lambda: fc.estimate_calcification_depth(None, 12.0, -61.0, -2.0, "Malevich2019_G_ruber"),
                 lambda: fc.compare_equations(None, 12.0, -61.0, -2.0, ["Malevich2019_G_ruber"]),
                 lambda: fc.estimate_batch(pd.DataFrame({"ID": [1], "Latitude": [12.0], "Longitude": [-61.0],
                                                         "Spp": ["x"], "d18o_c (VPDB)": [-2.0],
                                                         "Calcipy": ["Malevich2019_G_ruber"]}), None)):
        with pytest.raises(FileNotFoundError, match="foramcalcipy-data install"):
            call()


def test_unreadable_file_points_to_verify(tmp_path, monkeypatch):
    bad = tmp_path / "broken.nc"
    bad.write_bytes(b"not a netcdf file")
    monkeypatch.setenv("FORAMCALCIPY_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FORAMCALCIPY_GISS_D18O", str(bad))
    with pytest.raises(fc.RuntimeDatasetError, match="foramcalcipy-data verify"):
        fc.NativeGridSource(bathymetry=False)


# --- version and defaults ----------------------------------------------------------------------------


def test_version_is_consistent():
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "1.0.0"$', text, flags=re.M)
    assert fc.__version__ == "1.0.0"
    assert 'foramcalcipy-data = "foramcalcipy.datasets:main"' in text


def test_library_defaults_are_native_and_depth_ordered():
    import inspect
    assert fc.DEFAULT_ENVIRONMENT == fc.ENV_NATIVE == fc.default_environment()
    for fn in (fc.estimate_calcification_depth, fc.estimate_batch, fc.compare_equations):
        p = inspect.signature(fn).parameters
        assert p["environment"].default is None and p["inversion_method"].default == "depth_ordered"
    assert fc.environment.ENVIRONMENTS[0] == fc.ENV_NATIVE


def test_import_does_not_touch_environmental_data():
    # fresh interpreter, isolated mode, data dir pointing nowhere: import must neither read nor fail
    import subprocess, sys
    code = "import os; os.environ['FORAMCALCIPY_DATA_DIR']='/nonexistent'; import foramcalcipy, sys; print(foramcalcipy.__version__)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO))
    assert out.returncode == 0 and out.stdout.strip() == "1.0.0" and out.stderr == ""


@pytest.mark.skipif(not REAL, reason="native environmental data not installed")
class TestNativeDefaultOnRealData:
    CASE = (12.09, -61.243, -2.17, "Malevich2019_G_ruber")

    def test_default_call_is_native_without_the_hybrid_netcdf(self, monkeypatch):
        monkeypatch.setenv("FORAMCALCIPY_RUNTIME_DATASET", "/nonexistent/hybrid.nc")
        res = fc.estimate_calcification_depth(None, *self.CASE)
        assert res.environmental_profile.environment_source == fc.ENV_NATIVE
        assert res.inversion_method == "depth_ordered"
        with pytest.raises(Exception):
            fc.load_runtime_dataset()  # proves the hybrid file really is unreachable here

    def test_scalar_batch_and_compare_defaults_agree(self):
        lat, lon, obs, eq = self.CASE
        scalar = fc.estimate_calcification_depth(None, lat, lon, obs, eq)
        df = pd.DataFrame({"ID": ["a"], "Latitude": [lat], "Longitude": [lon], "Spp": ["x"],
                           "d18o_c (VPDB)": [obs], "Calcipy": [eq]})
        row = fc.estimate_batch(df, None).iloc[0]
        cmp_ = fc.compare_equations(None, lat, lon, obs, [eq]).outcomes[0].result
        assert row["environment_source"] == scalar.environmental_profile.environment_source == fc.ENV_NATIVE
        assert row["inversion_method"] == scalar.inversion_method == cmp_.inversion_method == "depth_ordered"
        for a in (row["Calcification Depth [m]"], cmp_.estimated_depth):
            assert (a != a and scalar.estimated_depth != scalar.estimated_depth) or a == scalar.estimated_depth

    def test_streamlit_defaults_match_library_defaults(self):
        from streamlit.testing.v1 import AppTest
        lat, lon, obs, eq = self.CASE
        direct = fc.estimate_calcification_depth(None, lat, lon, obs, eq)
        at = AppTest.from_file(str(REPO / "app" / "foramcalcipy_app.py"), default_timeout=180)
        at.run()
        t = at.tabs[0]
        t.number_input[0].set_value(lat)
        t.number_input[1].set_value(lon)
        t.number_input[2].set_value(obs)
        t.selectbox[0].set_value(eq)
        assert at.selectbox(key="interactive_environment").value == fc.ENV_NATIVE
        assert at.selectbox(key="interactive_inv_method").value == "depth_ordered"
        t.button[0].click().run()
        assert not at.exception
        shown = [m.value for m in at.tabs[0].metric if m.label == "Calcification Depth [m]"][0]
        expected = "N/A" if direct.estimated_depth != direct.estimated_depth else f"{direct.estimated_depth:.1f} m"
        assert shown == expected

    @pytest.mark.skipif(not fc.data.default_runtime_dataset_path().exists(),
                        reason="legacy v0.2.1 hybrid runtime dataset not installed (not distributed with v1.0.0)")
    def test_explicit_hybrid_plus_legacy_stays_available(self):
        hybrid = fc.load_runtime_dataset()
        res = fc.estimate_calcification_depth(hybrid, *self.CASE, environment=fc.ENV_HYBRID, inversion_method="legacy")
        assert res.environmental_profile.environment_source == fc.ENV_HYBRID and res.inversion_method == "legacy"

    def test_installed_files_match_the_manifest(self):
        assert [r["state"] for r in ds.verify()] == ["ok"] * 3
