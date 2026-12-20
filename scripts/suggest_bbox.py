"""After you have added coordinates: print the study-area box that covers all listings (+ buffer).
Usage: python scripts/suggest_bbox.py [path/to/listings.csv] [buffer_deg=0.03]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

import config
from src import validation


def main(path=None, buf=0.03):
    path = Path(path or config.RAW_LISTINGS)
    raw = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")
    if "exclude" in raw.columns:
        raw = raw[pd.to_numeric(raw["exclude"], errors="coerce").fillna(0) == 0]
    la, lo = validation.find_col(raw, "latitude"), validation.find_col(raw, "longitude")
    lat, lon = raw[la].map(validation.parse_number), raw[lo].map(validation.parse_number)
    ok = lat.notna() & lon.notna()
    if ok.sum() < 5:
        sys.exit(f"only {int(ok.sum())} rows have coordinates - fill latitude/longitude first")
    w, e = lon[ok].min() - buf, lon[ok].max() + buf
    s, n = lat[ok].min() - buf, lat[ok].max() + buf
    print(f"{int(ok.sum())} listings with coordinates")
    print("\nconfig.py:\n  BBOX = (%.3f, %.3f, %.3f, %.3f)\n  CENTER_LATLON = (%.4f, %.4f)" % (w, s, e, n, (s + n) / 2, (w + e) / 2))
    print("\ngee/gee_export.js:\n  var bbox = ee.Geometry.Rectangle([%.3f, %.3f, %.3f, %.3f]);" % (w, s, e, n))
    km = ((e - w) * 85.3, (n - s) * 111.3)
    print("\nbox size: %.0f km x %.0f km" % km)
    if km[0] * km[1] > 2500:
        print("WARNING: very large area; consider restricting the study area or using a coarser grid (--cell 100).")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None, float(sys.argv[2]) if len(sys.argv) > 2 else 0.03)
