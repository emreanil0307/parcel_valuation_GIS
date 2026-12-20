"""Backend feature store: vector layers (GeoJSON) + rasters (.npz) + local feature computation.

Everything the web app needs to compute features for ANY location lives in data/backend, so no
Google Earth Engine / Google Maps / OSM call is made while the app is running.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter
from scipy.spatial import cKDTree

import config
from src import geo
from src.features import DIST_FEATURES, FEATURES, RASTER_FEATURES, encode_ad

LAYER_KINDS = {"center": "point", "roads": "line", "water": "line", "parks": "line",
               "transit": "point", "schools": "point", "hospitals": "point"}


# ------------------------------------------------------------------ raster
class Raster:
    """North-up raster in lon/lat. arr[row, col], row 0 = northern edge."""

    def __init__(self, arr, bounds, name=""):
        self.arr = np.asarray(arr, dtype="float32")
        self.bounds = tuple(float(b) for b in bounds)      # west, south, east, north
        self.name = name
        self._smooth = {}

    @property
    def pixel_m(self):
        w, s, e, n = self.bounds
        lat0 = (s + n) / 2
        return (e - w) / self.arr.shape[1] * 111320.0 * np.cos(np.radians(lat0))

    def smoothed(self, buffer_m):
        win = int(round(2 * buffer_m / self.pixel_m))
        win = max(1, win + (1 - win % 2))                   # odd window
        if win not in self._smooth:
            a = np.where(np.isfinite(self.arr), self.arr, np.nanmean(self.arr))
            self._smooth[win] = uniform_filter(a, size=win, mode="nearest")
        return self._smooth[win]

    def sample(self, lon, lat, buffer_m=0.0):
        a = self.smoothed(buffer_m) if buffer_m > 0 else self.arr
        w, s, e, n = self.bounds
        nr, nc = a.shape
        col = np.clip(((np.asarray(lon, float) - w) / (e - w) * nc).astype(int), 0, nc - 1)
        row = np.clip(((n - np.asarray(lat, float)) / (n - s) * nr).astype(int), 0, nr - 1)
        return a[row, col]


# ------------------------------------------------------------------ geojson io
def _geom_to_arrays(g, kind):
    """GeoJSON geometry -> list of (M,2) lon/lat arrays."""
    t, c = g["type"], g["coordinates"]
    if kind == "point":
        if t == "Point":
            return [np.array([c[:2]], float)]
        if t == "MultiPoint":
            return [np.array([p[:2]], float) for p in c]
        rings = _geom_to_arrays(g, "line")             # polygon/line -> vertex mean
        return [np.array([np.vstack(rings).mean(axis=0)])]
    if t == "Point":
        return [np.array([c[:2]], float)]
    if t == "MultiPoint":
        return [np.array([p[:2]], float) for p in c]
    if t == "LineString":
        return [np.array(c, float)[:, :2]]
    if t == "MultiLineString":
        return [np.array(l, float)[:, :2] for l in c]
    if t == "Polygon":
        return [np.array(r, float)[:, :2] for r in c]
    if t == "MultiPolygon":
        return [np.array(r, float)[:, :2] for poly in c for r in poly]
    raise ValueError(f"unsupported geometry type {t}")


def read_geojson(path, kind):
    gj = json.loads(Path(path).read_text(encoding="utf-8"))
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    out = []
    for f in feats:
        geom = f.get("geometry", f)
        if geom:
            out.extend(_geom_to_arrays(geom, kind))
    return out


def write_geojson(path, arrs, kind):
    feats = []
    for a in arrs:
        a = np.asarray(a)
        if kind == "point" or len(a) == 1:
            geom = {"type": "Point", "coordinates": [round(float(a[0, 0]), 7), round(float(a[0, 1]), 7)]}
        else:
            geom = {"type": "LineString", "coordinates": [[round(float(p[0]), 7), round(float(p[1]), 7)] for p in a]}
        feats.append({"type": "Feature", "properties": {}, "geometry": geom})
    Path(path).write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")


def save_raster_npz(path, arr, bounds):
    np.savez_compressed(path, arr=np.asarray(arr, "float32"), bounds=np.asarray(bounds, float))


# ------------------------------------------------------------------ store
class BackendLayers:
    def __init__(self, vector, rasters, raster_buffer_m=config.RASTER_BUFFER_M, meta=None):
        self.vector = vector          # layer -> list of (M,2) lon/lat arrays
        self.rasters = rasters        # name -> Raster
        self.raster_buffer_m = raster_buffer_m
        self.meta = meta or {}
        self._trees = {}

    # ---- distances
    def _tree(self, name):
        if name not in self._trees:
            arrs = self.vector.get(name) or []
            if not arrs:
                raise ValueError(f"backend vector layer '{name}' is empty or missing "
                                 f"(expected data/backend/vector/{name}.geojson)")
            pts = []
            for a in arrs:
                x, y = geo.lonlat_to_xy(a[:, 0], a[:, 1])
                xy = np.column_stack([x, y])
                pts.append(geo.densify(xy, config.DENSIFY_M)
                           if LAYER_KINDS[name] == "line" and len(xy) > 1 else xy)
            self._trees[name] = cKDTree(np.vstack(pts))
        return self._trees[name]

    def dist(self, name, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        d, _ = self._tree(name).query(np.column_stack([x.ravel(), y.ravel()]))
        return d.reshape(x.shape)

    # ---- scenarios
    def with_extra_points(self, name, lonlat):
        """Copy of the store with extra point(s) in a vector layer (e.g. a new metro station)."""
        vec = {k: list(v) for k, v in self.vector.items()}
        vec[name] = vec.get(name, []) + [np.array([[lo, la]], float) for lo, la in lonlat]
        return BackendLayers(vec, self.rasters, self.raster_buffer_m, self.meta)

    # ---- features
    def compute_features(self, lon, lat, area_m2, imar, emsal=0.0, gabari=0.0,
                         tapu=config.TAPU_DEFAULT, kimden=config.KIMDEN_DEFAULT) -> pd.DataFrame:
        lon = np.atleast_1d(np.asarray(lon, float))
        lat = np.atleast_1d(np.asarray(lat, float))
        n = len(lon)
        x, y = geo.lonlat_to_xy(lon, lat)
        cols = encode_ad(n, area_m2, imar, emsal, gabari, tapu, kimden)
        for r in RASTER_FEATURES:
            if r not in self.rasters:
                raise ValueError(f"raster '{r}' missing in data/backend/rasters")
            cols[r] = self.rasters[r].sample(lon, lat, self.raster_buffer_m)
        for f, layer in DIST_FEATURES.items():
            cols[f] = self.dist(layer, x, y)
        df = pd.DataFrame(cols)[FEATURES]
        df["x"], df["y"] = x, y
        return df


def load_layers() -> BackendLayers:
    vector = {}
    for name, kind in LAYER_KINDS.items():
        p = config.VECTOR_DIR / f"{name}.geojson"
        vector[name] = read_geojson(p, kind) if p.exists() else []
    rasters = {}
    for name in RASTER_FEATURES:
        p = config.RASTER_DIR / f"{name}.npz"
        if p.exists():
            z = np.load(p)
            rasters[name] = Raster(z["arr"], z["bounds"], name)
    meta_p = config.BACKEND_DIR / "metadata.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    return BackendLayers(vector, rasters, meta=meta)


def layers_signature() -> float:
    """Changes whenever a backend file changes (used as a cache key by the app)."""
    files = list(config.BACKEND_DIR.rglob("*.*"))
    return max((f.stat().st_mtime for f in files), default=0.0)


def add_points_to_layer(name, geojson: dict):
    """Append points from an uploaded GeoJSON to a backend vector layer (persisted)."""
    if name not in LAYER_KINDS:
        raise ValueError(f"unknown layer '{name}'. Choose one of {list(LAYER_KINDS)}")
    kind = LAYER_KINDS[name]
    p = config.VECTOR_DIR / f"{name}.geojson"
    cur = read_geojson(p, kind) if p.exists() else []
    feats = geojson["features"] if geojson.get("type") == "FeatureCollection" else [geojson]
    new = []
    for f in feats:
        geom = f.get("geometry", f)
        if geom:
            new.extend(_geom_to_arrays(geom, kind))
    if not new:
        raise ValueError("no usable geometries found in the uploaded GeoJSON")
    for a in new:
        if not ((config.BBOX[0] - 0.2 <= a[:, 0]).all() and (a[:, 0] <= config.BBOX[2] + 0.2).all()
                and (config.BBOX[1] - 0.2 <= a[:, 1]).all() and (a[:, 1] <= config.BBOX[3] + 0.2).all()):
            raise ValueError("uploaded geometry lies outside the study area; check lon/lat order")
    write_geojson(p, cur + new, kind)
    return len(new)
