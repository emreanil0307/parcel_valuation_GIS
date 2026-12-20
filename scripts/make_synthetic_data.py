"""Create a SYNTHETIC demo dataset (vector layers, rasters, 320 fake listings).

!!! Everything produced here is artificial. It only exists so the pipeline and the web app can be
!!! developed and tested before the real data (manual listings + GEE rasters + OSM layers) is ready.
Run:  python scripts/make_synthetic_data.py
"""
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src import geo
from src.layers import LAYER_KINDS, load_layers, save_raster_npz, write_geojson

rng = np.random.default_rng(7)
W, S, E, N = config.BBOX
cx, cy = geo.lonlat_to_xy(config.CENTER_LATLON[1], config.CENTER_LATLON[0])
cx, cy = float(cx), float(cy)


def to_ll(xy_rel):
    xy_rel = np.asarray(xy_rel, float)
    lo, la = geo.xy_to_lonlat(cx + xy_rel[:, 0], cy + xy_rel[:, 1])
    return np.column_stack([lo, la])


def build_vectors():
    t = np.linspace(-6400, 6400, 60)
    main_ew = np.column_stack([t, 300 * np.sin(t / 2500)])
    main_ns = np.column_stack([400 * np.sin(t / 2000), t])
    diag = np.column_stack([np.linspace(0, 6000, 40), np.linspace(0, 5200, 40) + 250 * np.sin(np.linspace(0, 6, 40))])
    ang = np.radians(np.linspace(20, 340, 80))
    ring = np.column_stack([200 + 3000 * np.cos(ang), -100 + 3000 * np.sin(ang)])
    minor = []
    for a in rng.uniform(0, 2 * np.pi, 8):
        L = rng.uniform(2500, 5000)
        s = np.linspace(0, L, 15)
        minor.append(np.column_stack([s * np.cos(a), s * np.sin(a)]) + rng.normal(0, 25, (15, 2)))
    roads = [main_ew, main_ns, diag, ring] + minor
    xs = np.linspace(-6400, 6400, 80)
    river = np.column_stack([xs, -2200 + 800 * np.sin(xs / 1800)])
    transit = np.vstack([geo.densify(r, 700) for r in (main_ew, main_ns, diag)])
    schools = rng.normal(0, 2200, (10, 2))
    hospitals = np.array([[400, 300], [-1800, 900], [3500, -800]], float)
    parks = []
    for c in rng.normal(0, 2500, (6, 2)):
        h = rng.uniform(75, 150)
        parks.append(np.array([[c[0] - h, c[1] - h], [c[0] + h, c[1] - h], [c[0] + h, c[1] + h],
                               [c[0] - h, c[1] + h], [c[0] - h, c[1] - h]]))
    layers = {
        "center": [np.zeros((1, 2))], "roads": roads, "water": [river],
        "parks": parks, "transit": [p[None, :] for p in transit],
        "schools": [p[None, :] for p in schools], "hospitals": [p[None, :] for p in hospitals],
    }
    config.VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    for name, arrs in layers.items():
        write_geojson(config.VECTOR_DIR / f"{name}.geojson", [to_ll(a) for a in arrs], LAYER_KINDS[name])


def build_rasters(L):
    pix = 60.0
    dlat = pix / 111320.0
    dlon = pix / (111320.0 * np.cos(np.radians(config.CENTER_LATLON[0])))
    nc, nr = int(round((E - W) / dlon)), int(round((N - S) / dlat))
    lon = W + (np.arange(nc) + 0.5) * (E - W) / nc
    lat = N - (np.arange(nr) + 0.5) * (N - S) / nr
    LON, LAT = np.meshgrid(lon, lat)
    X, Y = geo.lonlat_to_xy(LON, LAT)
    dc, dr, dw = L.dist("center", X, Y), L.dist("roads", X, Y), L.dist("water", X, Y)

    def noise(sig, seed):
        z = gaussian_filter(np.random.default_rng(seed).normal(size=(nr, nc)), sig)
        return z / z.std()

    n1, n2, n3 = noise(6, 1), noise(4, 2), noise(15, 3)
    built = np.clip(0.85 * np.exp(-dc / 2200) + 0.35 * np.exp(-dr / 120) * np.exp(-dc / 6000) + 0.05 * n1, 0, 1)
    R = {
        "builtup_share": built,
        "ndvi": np.clip(0.75 - 0.6 * built + 0.06 * n2 + 0.1 * np.exp(-dw / 200), -0.1, 0.9),
        "ndbi": np.clip(-0.25 + 0.6 * built + 0.04 * n2, -0.6, 0.6),
        "mndwi": np.clip(-0.35 + 0.8 * np.exp(-dw / 120) - 0.1 * built + 0.03 * n1, -0.8, 0.9),
        "ntl": np.clip(40 * np.exp(-dc / 1800) + 12 * np.exp(-dr / 150) + 0.8 * n1 + 1, 0, None),
        "builtup_change": np.clip(0.25 * np.exp(-((dc - 2500) / 1200) ** 2) * (1 + 0.4 * n1), 0, 0.5),
    }
    elev = 400 + 0.02 * (Y - cy) + 0.006 * (X - cx) + 45 * n3 - 25 * np.exp(-dw / 300)
    gy, gx = np.gradient(elev, pix)
    R["elevation"] = elev
    R["slope"] = np.degrees(np.arctan(np.hypot(gx, gy)))
    config.RASTER_DIR.mkdir(parents=True, exist_ok=True)
    for k, a in R.items():
        save_raster_npz(config.RASTER_DIR / f"{k}.npz", a, (W, S, E, N))


def price_model(f, rng):
    """Synthetic 'true' land value (TL/m2)."""
    imar_eff = (f.imar_Konut * 0.0 + f.imar_Ticari * 0.45 + f.imar_Sanayi * -0.25
                + f.imar_Turizm * 0.15 + f.imar_Tarla * -1.6)
    lnp = (np.log(2500) + imar_eff + 1.3 * np.exp(-f.d_center / 3000) + 0.5 * np.exp(-f.d_road / 150)
           + 0.25 * np.exp(-f.d_transit / 400) + 0.2 * np.exp(-f.d_school / 600)
           + 0.2 * np.exp(-f.d_park / 500) + 0.35 * np.exp(-f.d_water / 300) + 0.3 * f.builtup_share
           - 0.025 * f.slope + 0.12 * f.emsal * (1 - f.imar_Tarla) - 0.08 * np.log(f.area_m2 / 1000)
           - 0.12 * f.tapu_hisseli - 0.04 * f.kimden_sahibinden + rng.normal(0, 0.12, len(f)))
    return np.exp(lnp)


def build_listings(L, n=320):
    pts = []
    t = np.vstack([geo.densify(np.column_stack(geo.lonlat_to_xy(r[:, 0], r[:, 1])), 50) for r in L.vector["roads"] if len(r) > 1])
    while len(pts) < n:
        u = rng.random()
        if u < 0.45:
            p = rng.normal(0, 1800, 2) + [cx, cy]
        elif u < 0.70:
            p = t[rng.integers(len(t))] + rng.normal(0, 120, 2)
        else:
            p = np.array([cx, cy]) + rng.uniform(-6000, 6000, 2)
        lo, la = geo.xy_to_lonlat(p[0], p[1])
        if not (W + 0.005 < lo < E - 0.005 and S + 0.005 < la < N - 0.005):
            continue
        if L.dist("water", np.array([p[0]]), np.array([p[1]]))[0] < 40:
            continue
        pts.append((float(lo), float(la), float(np.hypot(p[0] - cx, p[1] - cy))))
    lon, lat, dcen = map(np.array, zip(*pts))
    imar = []
    for d in dcen:
        pr = [0.60, 0.30, 0.00, 0.05, 0.05] if d < 1500 else ([0.50, 0.12, 0.10, 0.06, 0.22] if d < 3500 else [0.20, 0.03, 0.10, 0.10, 0.57])
        imar.append(rng.choice(config.IMAR_CLASSES, p=pr))
    imar = np.array(imar)
    emsal_opts = {"Konut": [0.3, 0.4, 0.5, 0.6, 1.0, 1.5], "Ticari": [0.5, 1.0, 1.5, 2.0], "Sanayi": [0.4, 0.6],
                  "Turizm": [0.2, 0.3], "Tarla": [0.0]}
    gab_opts = {"Konut": [6.5, 9.5, 12.5], "Ticari": [9.5, 12.5, 15.5], "Sanayi": [9.5, 12.5], "Turizm": [6.5], "Tarla": [0.0]}
    emsal = np.array([rng.choice(emsal_opts[i]) for i in imar])
    gabari = np.array([rng.choice(gab_opts[i]) for i in imar])
    area = np.where(imar == "Tarla", rng.lognormal(np.log(6000), 0.6, n), rng.lognormal(np.log(700), 0.45, n)).round(0)
    area = np.clip(area, 150, 60000)
    hisse = rng.random(n) < np.where(imar == "Tarla", 0.5, 0.2)
    tapu = np.where(hisse, "Hisseli Tapu", config.TAPU_DEFAULT)
    kimden = np.where(rng.random(n) < 0.6, "Sahibinden", "Emlak Ofisinden")
    f = L.compute_features(lon, lat, area, imar, emsal, gabari, tapu, kimden)
    unit = price_model(f, rng)
    price = (unit * area / 1000).round() * 1000
    days = rng.integers(0, 61, n)
    d0 = dt.date(2026, 9, 20)
    df = pd.DataFrame({
        "ilan_no": [f"SYN-{i + 1:04d}" for i in range(n)],
        "ilan_tarihi": [(d0 + dt.timedelta(days=int(k))).isoformat() for k in days],
        "url": [f"https://example.invalid/synthetic/{i + 1}" for i in range(n)],
        "imar_durumu": imar, "m2": area.astype(int), "fiyat_tl": price.astype(int),
        "kaks_emsal": emsal, "gabari": gabari, "tapu_durumu": tapu, "kimden": kimden,
        "latitude": lat.round(6), "longitude": lon.round(6), "mahalle": "", "notes": "SYNTHETIC",
    })
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.SYNTHETIC_LISTINGS, index=False, encoding="utf-8")
    return df


def main():
    build_vectors()
    L0 = load_layers()
    build_rasters(L0)
    L = load_layers()
    df = build_listings(L)
    meta = {"synthetic": True, "generated": dt.date.today().isoformat(),
            "note": "SYNTHETIC DEMO DATA - replace with real listings, GEE rasters and OSM layers."}
    (config.BACKEND_DIR / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"vector layers: {list(LAYER_KINDS)}; rasters: {sorted(L.rasters)}")
    print(f"listings: {len(df)} -> {config.SYNTHETIC_LISTINGS}")
    print((df.fiyat_tl / df.m2).describe().round(0))


if __name__ == "__main__":
    main()
