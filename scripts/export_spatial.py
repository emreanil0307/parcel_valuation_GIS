"""Write value_points.gpkg and value_points.shp (points with all attributes). Needs geopandas."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import config


def main():
    try:
        import geopandas as gpd
    except ImportError:
        sys.exit("geopandas is required: pip install geopandas")
    vp = pd.read_csv(config.PROCESSED_DIR / "value_points.csv")
    ds = pd.read_csv(config.PROCESSED_DIR / "regression_dataset.csv")
    df = vp.merge(ds.drop(columns=["latitude", "longitude", "unit_tl_m2"]), on="point_id")
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude), crs="EPSG:4326")
    gdf.to_file(config.PROCESSED_DIR / "value_points.gpkg", layer="value_points", driver="GPKG")
    gdf.to_file(config.PROCESSED_DIR / "value_points.shp")          # column names are truncated to 10 chars
    print("wrote value_points.gpkg and value_points.shp")


if __name__ == "__main__":
    main()
