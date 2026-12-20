"""Convert the GeoTIFFs exported from GEE into the backend raster store (data/backend/rasters/*.npz).
Usage: python scripts/tif_to_npz.py path/to/folder_with_tifs   (needs: pip install rasterio)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from src.features import RASTER_FEATURES
from src.layers import save_raster_npz


def main(folder):
    try:
        import rasterio
    except ImportError:
        sys.exit("rasterio is required: pip install rasterio")
    config.RASTER_DIR.mkdir(parents=True, exist_ok=True)
    found = []
    for name in RASTER_FEATURES:
        p = Path(folder) / f"{name}.tif"
        if not p.exists():
            print(f"MISSING {p}")
            continue
        with rasterio.open(p) as src:
            arr = src.read(1).astype("float32")
            if src.nodata is not None:
                arr[arr == src.nodata] = np.nan
            b = src.bounds                                      # left, bottom, right, top
            if src.crs and src.crs.to_epsg() != 4326:
                sys.exit(f"{p.name} must be in EPSG:4326 (export from GEE with crs='EPSG:4326')")
        save_raster_npz(config.RASTER_DIR / f"{name}.npz", arr, (b.left, b.bottom, b.right, b.top))
        found.append(name)
        print(f"{name}: {arr.shape}, nan={np.isnan(arr).mean():.1%}")
    if len(found) == len(RASTER_FEATURES):
        print("All rasters converted. Remember to also replace the vector layers (scripts/download_osm.py) and "
              "set 'synthetic': false in data/backend/metadata.json once ALL layers and listings are real.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
