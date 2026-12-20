"""Feature definitions, encoding of ad fields and metadata used for the data dictionary."""
import numpy as np
import config

IMAR_CLASSES = config.IMAR_CLASSES

AD_FEATURES = (["area_m2", "emsal", "gabari", "tapu_hisseli", "kimden_sahibinden"]
               + [f"imar_{c}" for c in IMAR_CLASSES])
RASTER_FEATURES = ["ndvi", "ndbi", "mndwi", "ntl", "elevation", "slope",
                   "builtup_share", "builtup_change"]
# feature name -> vector layer it is measured to
DIST_FEATURES = {"d_center": "center", "d_road": "roads", "d_transit": "transit",
                 "d_school": "schools", "d_hospital": "hospitals", "d_park": "parks",
                 "d_water": "water"}
FEATURES = AD_FEATURES + RASTER_FEATURES + list(DIST_FEATURES)

_FOLD = str.maketrans({"İ": "i", "I": "i", "ı": "i", "ç": "c", "Ç": "c", "ğ": "g", "Ğ": "g",
                       "ö": "o", "Ö": "o", "ş": "s", "Ş": "s", "ü": "u", "Ü": "u", "²": "2"})


def ascii_fold(s) -> str:
    """Lower-case and strip Turkish diacritics so matching is robust."""
    return str(s).translate(_FOLD).lower().strip()


def normalize_imar(v):
    """Map free-text İmar Durumu to one of IMAR_CLASSES (None if unknown).
    Priority when several words appear: Sanayi > Turizm > Ticari > Konut > Tarla."""
    s = ascii_fold(v)
    if "sanayi" in s:
        return "Sanayi"
    if "turizm" in s:
        return "Turizm"
    if "ticari" in s:
        return "Ticari"
    if "konut" in s or "villa" in s:
        return "Konut"
    if any(k in s for k in ("tarla", "zeytin", "bag", "bahce", "tarim")):
        return "Tarla"
    return None


def _bc(v, n, dtype=float):
    a = np.asarray(v)
    if a.ndim == 0:
        return np.full(n, a.item(), dtype=dtype)
    if len(a) != n:
        raise ValueError(f"length mismatch: expected {n}, got {len(a)}")
    return a.astype(dtype)


def encode_ad(n, area_m2, imar, emsal, gabari, tapu, kimden) -> dict:
    """Encode the ad details into numeric model features (scalars are broadcast to n rows)."""
    imar_n = np.array([normalize_imar(v) for v in _bc(imar, n, object)], dtype=object)
    out = {
        "area_m2": _bc(area_m2, n),
        "emsal": np.nan_to_num(_bc(emsal, n)),
        "gabari": np.nan_to_num(_bc(gabari, n)),
        "tapu_hisseli": np.array([1.0 if "hisse" in ascii_fold(v) else 0.0
                                  for v in _bc(tapu, n, object)]),
        "kimden_sahibinden": np.array([1.0 if "sahib" in ascii_fold(v) else 0.0
                                       for v in _bc(kimden, n, object)]),
    }
    for c in IMAR_CLASSES:
        out[f"imar_{c}"] = (imar_n == c).astype(float)
    return out


# (unit, source, date, resolution, description)
_RS_SRC = {
    "ndvi": ("-", "Sentinel-2 SR Harmonized (COPERNICUS/S2_SR_HARMONIZED), GEE", "median composite, see gee/gee_export.js", "10 m", "(B8-B4)/(B8+B4); vegetation greenness"),
    "ndbi": ("-", "Sentinel-2 SR Harmonized, GEE", "median composite", "20 m (B11)", "(B11-B8)/(B11+B8); built-up index"),
    "mndwi": ("-", "Sentinel-2 SR Harmonized, GEE", "median composite", "20 m (B11)", "(B3-B11)/(B3+B11); water index"),
    "ntl": ("nW/cm2/sr", "VIIRS DNB monthly (NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG), GEE", "12-month median", "~500 m", "night-time light radiance (avg_rad)"),
    "elevation": ("m", "SRTM (USGS/SRTMGL1_003), GEE", "2000", "30 m", "elevation above sea level"),
    "slope": ("degrees", "SRTM via ee.Terrain.slope, GEE", "2000", "30 m", "terrain slope"),
    "builtup_share": ("0-1", "ESA WorldCover v200 class 50, GEE", "2021", "10 m", "share of built-up pixels"),
    "builtup_change": ("0-1", "Google Dynamic World 'built' probability, GEE", "latest year minus 2019", "10 m", "increase of built-up probability"),
}
_GIS_SRC = {
    "d_center": "city centre point (digitised / OSM place node)",
    "d_road": "OpenStreetMap highway=trunk|primary|secondary|tertiary",
    "d_transit": "OpenStreetMap bus stops / stations",
    "d_school": "OpenStreetMap amenity=school",
    "d_hospital": "OpenStreetMap amenity=hospital|clinic",
    "d_park": "OpenStreetMap leisure=park outline",
    "d_water": "OpenStreetMap waterway / natural=coastline",
}


def feature_metadata():
    """Rows: (name, unit, group, source, date, resolution, description)."""
    rows = []
    ad = {
        "area_m2": ("m2", "Listing 'm²'"), "emsal": ("ratio", "Listing 'Kaks (Emsal)'"),
        "gabari": ("m", "Listing 'Gabari' (0 if not stated)"),
        "tapu_hisseli": ("0/1", "1 if Tapu Durumu contains 'Hisseli'"),
        "kimden_sahibinden": ("0/1", "1 if Kimden = Sahibinden"),
    }
    for k, (u, d) in ad.items():
        rows.append((k, u, "ad", "Listing (manual collection)", "collection period", "parcel", d))
    for c in IMAR_CLASSES:
        rows.append((f"imar_{c}", "0/1", "ad", "Listing 'İmar Durumu'", "collection period", "parcel",
                     f"one-hot: İmar Durumu = {c}"))
    for k in RASTER_FEATURES:
        u, s, d, r, desc = _RS_SRC[k]
        rows.append((k, u, "remote sensing", s, d, r, f"{desc}; mean within {config.RASTER_BUFFER_M} m of the point"))
    for k in DIST_FEATURES:
        rows.append((k, "m", "accessibility", _GIS_SRC[k], "OSM download date: see README", "vector",
                     f"Euclidean distance (UTM {config.UTM_EPSG}) to nearest '{DIST_FEATURES[k]}' feature"))
    return rows
