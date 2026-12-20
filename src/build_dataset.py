"""Build value_points + regression_dataset from the listing table and the backend layers.

Privacy rule of the assignment: İlan No and URL stay in data/private (git-ignored). The public
files in data/processed only contain a running point_id and the variables the model needs.
"""
import json
from pathlib import Path

import pandas as pd

import config
from src import validation
from src.features import FEATURES, feature_metadata
from src.layers import BackendLayers, load_layers

VP_PUBLIC_COLS = ["point_id", "latitude", "longitude", "listing_date", "imar", "area_m2", "price_tl",
                  "unit_tl_m2", "emsal", "gabari", "tapu", "kimden", "mahalle", "source"]
MIN_TRAIN_ROWS = 50


def raw_listings_path() -> Path:
    return config.RAW_LISTINGS if config.RAW_LISTINGS.exists() else config.SYNTHETIC_LISTINGS


def make_value_points(raw_csv: Path = None, source: str = None, allow_partial: bool = False):
    """Validate the manually collected table -> (public value_points df, private id/url df).
    Rows with exclude=1 are skipped; with allow_partial, rows without coordinates are skipped too."""
    raw_csv = Path(raw_csv or raw_listings_path())
    raw = pd.read_csv(raw_csv, encoding="utf-8-sig", sep=None, engine="python")
    if "exclude" in raw.columns:
        ex = pd.to_numeric(raw["exclude"], errors="coerce").fillna(0) > 0
        print(f"skipping {int(ex.sum())} rows marked exclude=1")
        raw = raw[~ex].reset_index(drop=True)
    if allow_partial:
        lat_c, lon_c = validation.find_col(raw, "latitude"), validation.find_col(raw, "longitude")
        if lat_c is None or lon_c is None:
            raise ValueError("latitude/longitude columns not found in " + str(raw_csv))
        ok = raw[lat_c].map(validation.parse_number).notna() & raw[lon_c].map(validation.parse_number).notna()
        print(f"allow_partial: {int((~ok).sum())} rows without coordinates skipped, {int(ok.sum())} kept")
        raw = raw[ok].reset_index(drop=True)
    res = validation.validate_listings(raw)
    if not res.ok:
        raise ValueError("Listing table is invalid:\n" + "\n".join(res.errors))
    for w in res.warnings:
        print("warning:", w)
    df = res.df.copy()
    df["point_id"] = range(1, len(df) + 1)
    df["listing_date"] = df.get("ilan_tarihi", "")
    df["source"] = source or ("synthetic" if raw_csv == config.SYNTHETIC_LISTINGS else "collected")
    if "mahalle" not in df:
        df["mahalle"] = ""
    df["mahalle"] = df["mahalle"].fillna("")
    private = df[["point_id"] + [c for c in ("ilan_no", "url", "listing_date", "mahalle") if c in df]].copy()
    return df[VP_PUBLIC_COLS].copy(), private


def build_regression_dataset(vp: pd.DataFrame, layers: BackendLayers) -> pd.DataFrame:
    """One row per listing: id, lat, lon, projected x/y, label and all feature columns."""
    feats = layers.compute_features(vp.longitude.values, vp.latitude.values, vp.area_m2.values,
                                    vp.imar.values, vp.emsal.values, vp.gabari.values,
                                    vp.tapu.values, vp.kimden.values)
    ds = pd.DataFrame({"point_id": vp.point_id.values, "latitude": vp.latitude.values,
                       "longitude": vp.longitude.values, "x": feats["x"].values, "y": feats["y"].values,
                       "unit_tl_m2": vp.unit_tl_m2.values})
    return pd.concat([ds, feats[FEATURES].reset_index(drop=True)], axis=1)


def write_outputs(vp: pd.DataFrame, ds: pd.DataFrame, private: pd.DataFrame = None):
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    config.PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    vp.to_csv(config.PROCESSED_DIR / "value_points.csv", index=False, encoding="utf-8")
    ds.to_csv(config.PROCESSED_DIR / "regression_dataset.csv", index=False, encoding="utf-8")
    write_points_geojson(vp, config.PROCESSED_DIR / "value_points.geojson")
    if private is not None:
        private.to_csv(config.PRIVATE_DIR / "listing_refs_private.csv", index=False, encoding="utf-8")
        priv_ds = private.merge(ds, on="point_id")
        priv_ds.to_csv(config.PRIVATE_DIR / "regression_dataset_with_ilan.csv", index=False, encoding="utf-8")
    write_data_dictionary()


def write_points_geojson(df: pd.DataFrame, path):
    props = [c for c in df.columns if c not in ("latitude", "longitude")]
    feats = []
    for _, r in df.iterrows():
        p = {k: (None if pd.isna(r[k]) else (r[k].item() if hasattr(r[k], "item") else r[k])) for k in props}
        feats.append({"type": "Feature", "properties": p,
                      "geometry": {"type": "Point", "coordinates": [float(r.longitude), float(r.latitude)]}})
    Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": feats}, ensure_ascii=False),
                          encoding="utf-8")


def load_value_points() -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_DIR / "value_points.csv")


def load_regression_dataset() -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_DIR / "regression_dataset.csv")


def write_data_dictionary(path=None):
    path = Path(path or config.ROOT / "docs" / "data_dictionary.md")
    rows = [
        ("point_id", "-", "identifier", "running number (public). İlan No / URL are kept in the private appendix", "-", "-", "listing id"),
        ("latitude", "deg", "location", "map location of the parcel centroid (WGS84)", "collection period", "point", "from the listing map"),
        ("longitude", "deg", "location", "map location of the parcel centroid (WGS84)", "collection period", "point", "from the listing map"),
        ("x", "m", "location", f"projected easting, EPSG:{config.UTM_EPSG}", "-", "-", "UTM x"),
        ("y", "m", "location", f"projected northing, EPSG:{config.UTM_EPSG}", "-", "-", "UTM y"),
        ("unit_tl_m2", "TL/m2", "label", "Fiyat (TL) / m²", "collection period", "parcel", "TARGET of the models"),
    ] + feature_metadata()
    lines = ["# Data dictionary", "",
             f"Study area: {config.STUDY_AREA_NAME}. Generated by `src/build_dataset.py` - do not edit by hand.", "",
             "| column | unit | group | source | date | resolution | description |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in r) + " |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_build(allow_partial: bool = False):
    layers = load_layers()
    vp, private = make_value_points(allow_partial=allow_partial)
    if len(vp) < MIN_TRAIN_ROWS:
        raise ValueError(f"Only {len(vp)} usable listings with coordinates - at least {MIN_TRAIN_ROWS} are needed to "
                         f"train (the assignment needs 300). Add coordinates to data/raw/listings.csv.")
    ds = build_regression_dataset(vp, layers)
    write_outputs(vp, ds, private)
    print(f"value_points: {len(vp)} rows, regression_dataset: {ds.shape}")
    return vp, ds
