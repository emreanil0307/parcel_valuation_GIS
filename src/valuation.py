"""Prediction on points and grids, price index, fair-price labels, map rendering helpers."""
import numpy as np
import pandas as pd

import config
from src import geo


def predict_features(bundle, feats: pd.DataFrame) -> np.ndarray:
    return np.asarray(bundle["model"].predict(feats[bundle["features"]]), float)


def predict_point(bundle, layers, lat, lon, profile: dict) -> dict:
    f = layers.compute_features([lon], [lat], profile["area_m2"], profile["imar"], profile.get("emsal", 0.0),
                                profile.get("gabari", 0.0), profile.get("tapu", config.TAPU_DEFAULT),
                                profile.get("kimden", config.KIMDEN_DEFAULT))
    return {"pred_tl_m2": float(predict_features(bundle, f)[0]), "features": f.iloc[0]}


def fair_label(asking_unit, predicted_unit, band=config.FAIR_BAND):
    """Returns (label, ratio-1). Underpriced if asking < predicted*(1-band), overpriced if > (1+band)."""
    diff = np.asarray(asking_unit, float) / np.asarray(predicted_unit, float) - 1.0
    lab = np.where(diff < -band, "Underpriced", np.where(diff > band, "Overpriced", "Fair"))
    return (lab.item() if lab.ndim == 0 else lab), (diff.item() if diff.ndim == 0 else diff)


def make_grid(cell_m=config.CELL_SIZE_M, bbox=config.BBOX):
    """Regular lon/lat grid whose cells are ~cell_m metres; row 0 = north."""
    w, s, e, n = bbox
    lat0 = (s + n) / 2
    dlat = cell_m / 111320.0
    dlon = cell_m / (111320.0 * np.cos(np.radians(lat0)))
    lons = np.arange(w + dlon / 2, e, dlon)
    lats = np.arange(n - dlat / 2, s, -dlat)
    LON, LAT = np.meshgrid(lons, lats)
    return LON, LAT


def predict_grid(bundle, layers, profile: dict, cell_m=config.CELL_SIZE_M, chunk=60000):
    LON, LAT = make_grid(cell_m)
    lon, lat = LON.ravel(), LAT.ravel()
    out = np.empty(len(lon))
    for i in range(0, len(lon), chunk):
        sl = slice(i, i + chunk)
        f = layers.compute_features(lon[sl], lat[sl], profile["area_m2"], profile["imar"],
                                    profile.get("emsal", 0.0), profile.get("gabari", 0.0),
                                    profile.get("tapu", config.TAPU_DEFAULT),
                                    profile.get("kimden", config.KIMDEN_DEFAULT))
        out[sl] = predict_features(bundle, f)
    return out.reshape(LON.shape), LON, LAT


def price_index(pred):
    """Study-area median = 100."""
    return pred / np.nanmedian(pred) * 100.0


def grid_to_rgba(arr, vmin, vmax, cmap="RdYlGn_r", alpha=0.65):
    import matplotlib
    cm = matplotlib.colormaps[cmap]
    norm = np.clip((arr - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    rgba = (cm(norm) * 255).astype(np.uint8)
    rgba[..., 3] = np.where(np.isfinite(arr), int(alpha * 255), 0)
    return rgba


def default_profile(vp: pd.DataFrame) -> dict:
    """Reference parcel used for maps: the most common non-agricultural listing profile."""
    sub = vp[vp.imar != "Tarla"]
    sub = sub if len(sub) else vp
    return {"area_m2": float(sub.area_m2.median()), "imar": sub.imar.mode().iat[0],
            "emsal": float(sub.emsal.median()), "gabari": float(sub.gabari.median()),
            "tapu": config.TAPU_DEFAULT, "kimden": config.KIMDEN_DEFAULT}
