"""Download the OpenStreetMap vector layers for config.BBOX once (Overpass API) and store them as
GeoJSON in data/backend/vector.  Run it on YOUR computer (needs internet): python scripts/download_osm.py
Be polite to the public Overpass server (run once, keep the result, cite 'Data (c) OpenStreetMap contributors, ODbL')."""
import datetime as dt
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.layers import LAYER_KINDS, write_geojson

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]
W, S, E, N = config.BBOX
BB = f"({S},{W},{N},{E})"
QUERIES = {   # layer -> (statements, output mode)
    "roads": (['way["highway"~"^(motorway|trunk|primary|secondary|tertiary)$"]'], "geom"),
    "water": (['way["waterway"~"^(river|stream|canal)$"]', 'way["natural"="coastline"]'], "geom"),
    "parks": (['way["leisure"="park"]'], "geom"),
    "transit": (['node["highway"="bus_stop"]', 'node["railway"~"^(station|halt|tram_stop|subway_entrance)$"]',
                 'node["amenity"="bus_station"]'], "center"),
    "schools": (['node["amenity"="school"]', 'way["amenity"="school"]'], "center"),
    "hospitals": (['node["amenity"~"^(hospital|clinic)$"]', 'way["amenity"~"^(hospital|clinic)$"]'], "center"),
}


def fetch(statements, mode):
    import time
    import requests
    body = "".join(f"{s}{BB};" for s in statements)
    q = f"[out:json][timeout:120];({body});out {'geom' if mode == 'geom' else 'center'};"
    last_err = None
    for url in OVERPASS_ENDPOINTS:
        for attempt in range(2):
            try:
                r = requests.post(url, data={"data": q}, timeout=120, headers={"User-Agent": "CME434-parcel-valuation/1.0"})
                r.raise_for_status()
                return r.json()["elements"]
            except Exception as exc:
                last_err = exc
                print(f"  mirror {url} attempt {attempt + 1} failed ({exc}), waiting...")
                time.sleep(5)
    raise last_err


def to_arrays(elements, mode):
    out = []
    for el in elements:
        if mode == "geom" and el.get("geometry"):
            out.append(np.array([[p["lon"], p["lat"]] for p in el["geometry"]]))
        elif mode == "center":
            if el["type"] == "node":
                out.append(np.array([[el["lon"], el["lat"]]]))
            elif "center" in el:
                out.append(np.array([[el["center"]["lon"], el["center"]["lat"]]]))
    return out


def main(only=None):
    import time
    config.VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    targets = {k: v for k, v in QUERIES.items() if not only or k in only}
    for layer, (stm, mode) in targets.items():
        arrs = to_arrays(fetch(stm, mode), mode)
        print(f"{layer}: {len(arrs)} features")
        if arrs:
            write_geojson(config.VECTOR_DIR / f"{layer}.geojson", arrs, LAYER_KINDS[layer])
        time.sleep(3)
    lat, lon = config.CENTER_LATLON      # city centre: edit config.CENTER_LATLON (e.g. the main square / belediye)
    write_geojson(config.VECTOR_DIR / "center.geojson", [np.array([[lon, lat]])], "point")
    (config.VECTOR_DIR / "SOURCE.txt").write_text(
        f"OpenStreetMap via Overpass API, downloaded {dt.date.today()}.\nData (c) OpenStreetMap contributors, ODbL.\n")
    print("Done. Check the layers in QGIS, then re-run: python scripts/run_all.py")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
