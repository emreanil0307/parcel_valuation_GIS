"""Validation + normalisation of listing tables (CSV/GeoJSON) with clear error messages."""
import io
import json
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config
from src.features import IMAR_CLASSES, ascii_fold, normalize_imar

ALIASES = {
    "latitude": ["latitude", "lat", "enlem"],
    "longitude": ["longitude", "lon", "lng", "long", "boylam"],
    "area_m2": ["area_m2", "m2", "metrekare", "alan", "alan_m2"],
    "price_tl": ["price_tl", "fiyat_tl", "fiyat", "price"],
    "imar": ["imar", "imar_durumu", "imar_durum"],
    "emsal": ["emsal", "kaks", "kaks_emsal", "emsal_kaks"],
    "gabari": ["gabari"],
    "tapu": ["tapu", "tapu_durumu"],
    "kimden": ["kimden"],
    "ilan_no": ["ilan_no", "ilanno"],
    "ilan_tarihi": ["ilan_tarihi", "listing_date", "tarih"],
    "url": ["url", "link"],
    "mahalle": ["mahalle"],
}
REQUIRED = ["latitude", "longitude", "area_m2", "price_tl", "imar"]
TEMPLATE_COLUMNS = ["ilan_no", "ilan_tarihi", "url", "imar_durumu", "m2", "fiyat_tl", "kaks_emsal",
                    "gabari", "tapu_durumu", "kimden", "latitude", "longitude", "mahalle"]


@dataclass
class ValidationResult:
    df: pd.DataFrame
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self):
        return not self.errors


def _norm_header(h):
    s = re.sub(r"[^a-z0-9]+", "_", ascii_fold(h)).strip("_")
    return s


def parse_number(v):
    """Parse numbers written Turkish style ('1.250.000', '1.250,50 TL', '750 m2')."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = re.sub(r"[^\d.,\-]", "", str(v))
    if s in ("", "-"):
        return np.nan
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    elif re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def find_col(df: pd.DataFrame, internal: str):
    """Original column name that maps to an internal name (or None)."""
    lookup = {_norm_header(c): c for c in df.columns}
    for n in ALIASES[internal]:
        if n in lookup:
            return lookup[n]
    return None


def read_table(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """Read an uploaded CSV or GeoJSON (points) into a DataFrame."""
    name = filename.lower()
    if name.endswith((".geojson", ".json")):
        gj = json.loads(file_bytes.decode("utf-8-sig"))
        feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
        rows = []
        for f in feats:
            g = f.get("geometry") or {}
            if g.get("type") != "Point":
                raise ValueError("GeoJSON listings must be Point features")
            r = dict(f.get("properties") or {})
            r["longitude"], r["latitude"] = g["coordinates"][:2]
            rows.append(r)
        return pd.DataFrame(rows)
    if name.endswith(".csv"):
        txt = file_bytes.decode("utf-8-sig")
        sep = ";" if txt.split("\n", 1)[0].count(";") > txt.split("\n", 1)[0].count(",") else ","
        return pd.read_csv(io.StringIO(txt), sep=sep)
    raise ValueError("unsupported file type: please upload .csv or .geojson")


def validate_listings(raw: pd.DataFrame, require_price=True) -> ValidationResult:
    res = ValidationResult(df=pd.DataFrame())
    if raw is None or raw.empty:
        res.errors.append("The file contains no rows.")
        return res
    # ---- column mapping
    lookup = {_norm_header(c): c for c in raw.columns}
    mapping = {}
    for internal, names in ALIASES.items():
        for n in names:
            if n in lookup:
                mapping[internal] = lookup[n]
                break
    req = [c for c in REQUIRED if (c != "price_tl" or require_price)]
    missing = [c for c in req if c not in mapping]
    if missing:
        res.errors.append(
            f"Missing required column(s): {', '.join(missing)}. Accepted header names: "
            + "; ".join(f"{m} -> {ALIASES[m]}" for m in missing))
        return res
    df = pd.DataFrame({k: raw[v] for k, v in mapping.items()})
    row_no = np.arange(len(df)) + 2  # spreadsheet row (header = row 1)

    for c in ("latitude", "longitude", "area_m2", "price_tl", "emsal", "gabari"):
        if c in df:
            df[c] = df[c].map(parse_number)
    # ---- optional columns -> defaults
    for c, default in (("emsal", 0.0), ("gabari", 0.0)):
        if c not in df:
            df[c] = default
            res.warnings.append(f"Column '{c}' not found: filled with {default}.")
        df[c] = df[c].fillna(default)
    if "tapu" not in df:
        df["tapu"] = config.TAPU_DEFAULT
        res.warnings.append(f"Column 'tapu_durumu' not found: filled with '{config.TAPU_DEFAULT}'.")
    if "kimden" not in df:
        df["kimden"] = config.KIMDEN_DEFAULT
        res.warnings.append(f"Column 'kimden' not found: filled with '{config.KIMDEN_DEFAULT}'.")
    df["tapu"] = df["tapu"].fillna(config.TAPU_DEFAULT)
    df["kimden"] = df["kimden"].fillna(config.KIMDEN_DEFAULT)

    # ---- checks (row-level)
    def flag(mask, msg):
        for r in row_no[np.asarray(mask)][:10]:
            res.errors.append(f"Row {r}: {msg}")
        k = int(np.asarray(mask).sum())
        if k > 10:
            res.errors.append(f"... and {k - 10} more rows with the same problem: {msg}")

    west, south, east, north = config.BBOX
    pad = 0.05
    flag(df.latitude.isna() | df.longitude.isna(), "latitude/longitude missing or not a number")
    flag(((df.latitude.abs() > 90) | (df.longitude.abs() > 180)) & df.latitude.notna(),
         "coordinates out of range (latitude must be -90..90, longitude -180..180)")
    swapped = (df.latitude.between(west, east)) & (df.longitude.between(south, north)) & ~(
        df.latitude.between(south, north))
    flag(swapped, "latitude and longitude look swapped (lat should be ~"
                  f"{(south + north) / 2:.2f}, lon ~{(west + east) / 2:.2f})")
    outside = ~(df.longitude.between(west - pad, east + pad) & df.latitude.between(south - pad, north + pad))
    flag(outside & ~swapped & df.latitude.notna(),
         f"point is outside the study area bounding box {config.BBOX}")
    flag(~(df.area_m2 > 0), "area (m²) must be a positive number")
    if require_price:
        flag(~(df.price_tl > 0), "price (TL) must be a positive number")
    imar_n = df.imar.map(normalize_imar)
    flag(imar_n.isna(), f"unknown İmar Durumu; use one of {IMAR_CLASSES} (or text containing them)")
    flag((df.emsal < 0) | (df.emsal > 6), "emsal (KAKS) must be between 0 and 6")
    flag((df.gabari < 0) | (df.gabari > 60), "gabari must be between 0 and 60 m")
    if res.errors:
        return res
    df["imar"] = imar_n
    if require_price:
        df["unit_tl_m2"] = df.price_tl / df.area_m2
        q1, q99 = df.unit_tl_m2.quantile([0.01, 0.99])
        out = (df.unit_tl_m2 < q1 / 10) | (df.unit_tl_m2 > q99 * 10)
        for r in row_no[out.values][:5]:
            res.warnings.append(f"Row {r}: unit price {df.unit_tl_m2.iloc[r - 2]:,.0f} TL/m² looks extreme - please check.")
    res.df = df.reset_index(drop=True)
    return res
