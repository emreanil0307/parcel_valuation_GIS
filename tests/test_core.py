"""Run with:  python -m pytest -q   (or)   python tests/test_core.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import config
from src import build_dataset, geo, listing_prep, modeling, registry, spatial_stats, validation, valuation
from src.features import FEATURES, normalize_imar
from src.layers import load_layers


def test_projection_roundtrip():
    lo, la = geo.xy_to_lonlat(*geo.lonlat_to_xy(32.69, 41.25))
    assert abs(lo - 32.69) < 1e-7 and abs(la - 41.25) < 1e-7
    x, _ = geo.lonlat_to_xy(33.0, 41.0)            # central meridian of UTM 36
    assert abs(x - 500000) < 1e-3


def test_imar_normalisation():
    assert normalize_imar("TİCARİ") == "Ticari" and normalize_imar("Zeytinlik") == "Tarla"
    assert normalize_imar("Turizm + Ticari") == "Turizm"
    assert normalize_imar("???") is None


def test_validation_messages():
    raw = pd.DataFrame({"lat": [41.25, 50.0], "lon": [32.69, 10.0], "m2": [500, -1], "fiyat": [1e6, 1e6],
                        "imar": ["Konut", "Bilinmiyor"]})
    r = validation.validate_listings(raw)
    assert not r.ok and any("Row 3" in e for e in r.errors)
    assert validation.parse_number("1.250.000 TL") == 1250000 and validation.parse_number("2,5") == 2.5


def test_folds_are_spatially_disjoint():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 8000, 300), rng.uniform(0, 8000, 300)
    b = modeling.block_ids(x, y, 1500)
    for tr, te in modeling.make_folds(b, 5):
        assert not set(b[tr]) & set(b[te])


def test_moran_detects_clustering():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 1000, (200, 2))
    smooth = np.sin(xy[:, 0] / 200) + np.cos(xy[:, 1] / 250)
    assert spatial_stats.morans_i(smooth, xy, permutations=199)["I"] > 0.5
    assert abs(spatial_stats.morans_i(rng.normal(size=200), xy, permutations=199)["I"]) < 0.2


def test_features_and_prediction():
    L = load_layers()
    lon, lat = config.CENTER_LATLON[1], config.CENTER_LATLON[0]
    f = L.compute_features([lon], [lat], 800, "Konut", 0.4, 9.5)
    assert list(f[FEATURES].columns) == FEATURES and f[FEATURES].notna().all().all()
    b = registry.load_version()
    p = valuation.predict_point(b, L, lat, lon, {"area_m2": 800, "imar": "Konut", "emsal": 0.4, "gabari": 9.5})
    assert p["pred_tl_m2"] > 0
    # scenario: a new transit stop next to the point must reduce the distance feature
    L2 = L.with_extra_points("transit", [(lon, lat + 0.0001)])
    assert L2.compute_features([lon], [lat], 800, "Konut")["d_transit"][0] < 30


def test_fair_label_and_grid():
    lab, diff = valuation.fair_label(np.array([800.0, 1000.0, 1300.0]), np.array([1000.0] * 3), 0.15)
    assert list(lab) == ["Underpriced", "Fair", "Overpriced"]
    LON, LAT = valuation.make_grid(300)
    assert LON.shape == LAT.shape and LAT[0, 0] > LAT[-1, 0]       # north-up


def test_listing_prep_removes_sellers_and_fills_imar():
    raw = pd.DataFrame({"ilan_no": ["a", "b", "c"], "ilan_tarihi": ["2026-10-01 00:00:00"] * 3, "url": ["u1", "u2", "u3"],
                        "imar_durumu": ["Konut", None, None], "m2": [500, 1000, 1000], "fiyat_tl": [1e6, 2e6, 2e6],
                        "satici_adi": ["X Emlak", None, "Y"], "Area": ["Gazi", "Gazi", "Gazi"],
                        "kaynak_arsa_tipi": ["İmarlı - Konut", "Bahçe", "Muhtelif Arsa"]})
    clean, rep = listing_prep.prepare(raw)
    assert "satici_adi" not in clean.columns and rep["seller_values_removed"] == 2
    assert clean.loc[1, "imar_durumu"] == "Tarla" and clean.loc[2, "exclude"] == 1
    assert clean.loc[0, "mahalle"] == "Gazi" and clean.loc[0, "ilan_tarihi"] == "2026-10-01"


def test_listings_without_coordinates_give_clear_error():
    cleaned = config.RAW_DIR / "listings_hepsiemlak_cleaned.csv"
    if not cleaned.exists():
        return
    try:
        build_dataset.make_value_points(cleaned, allow_partial=True)
    except ValueError as e:
        assert "no rows" in str(e) or "invalid" in str(e)
    else:
        raise AssertionError("expected a ValueError for listings without coordinates")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
