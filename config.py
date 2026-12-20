"""Project-wide settings.  EDIT THIS FILE FIRST (group members, study area)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ----------------------------------------------------------------- identity
PROJECT_TITLE = "A GIS and ML-Based Land Parcel Valuation System for Decision Support"
COURSE = "CME434 Geographic Information Systems, Karabük University"
SUPERVISOR = "Dr. Öğr. Üyesi Sohaib K. M. Abujayyab"
GROUP_MEMBERS = [
    "Emre Anil (No: 2210213045)",
    "Yasin Mahmut Sarıaslan (No: 2210213015)",
]
GITHUB_URL = "https://github.com/emreanil0307/parcel_valuation_GIS"
ZENODO_DOI = "10.5281/zenodo.25430246"
HOSTED_URL = "https://<your-app>.streamlit.app"                # TODO

DISCLAIMER = ("These results are guidance only and are NOT an official appraisal "
              "by a licensed valuation expert (lisanslı değerleme uzmanı).")

# --------------------------------------------------------------- study area
STUDY_AREA_NAME = "Sincan, Ankara"
BBOX = (32.23, 39.62, 32.66, 40.15)          # west, south, east, north (lon/lat): full Sincan district (incl. Yenikent, İncirlik, Malıköy, Temelli, Alcı OSB, Çokören, Girmeç, İlyakut). After adding real coordinates you can refine with scripts/suggest_bbox.py
CENTER_LATLON = (39.9667, 32.5842)           # Sincan centre (lat, lon) - used for distance-to-centre feature
UTM_EPSG = 32636                             # WGS84 / UTM zone 36N (30-36°E, covers Ankara). West of 30°E use 32635, east of 36°E use 32637

# ----------------------------------------------------------------- modelling
FAIR_BAND = 0.15                 # +/-15 % => "fair"
CELL_SIZE_M = 30                 # grid resolution used for the final maps
APP_CELL_SIZES = (100, 60, 30)   # choices offered in the app
BLOCK_SIZE_M = 1500              # spatial block size for block cross-validation
N_FOLDS = 5
RANDOM_STATE = 42
RASTER_BUFFER_M = 100            # "mean around each point"
DENSIFY_M = 25                   # vertex spacing used for point-to-line distances

IMAR_CLASSES = ["Konut", "Ticari", "Sanayi", "Turizm", "Tarla"]
TAPU_DEFAULT = "Müstakil Parsel"
KIMDEN_DEFAULT = "Sahibinden"

# --------------------------------------------------------------------- paths
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"                       # PRIVATE (git-ignored): real listings with İlan No / URL
PRIVATE_DIR = DATA / "private"               # PRIVATE (git-ignored)
PROCESSED_DIR = DATA / "processed"           # public, no İlan No / URL
BACKEND_DIR = DATA / "backend"
VECTOR_DIR = BACKEND_DIR / "vector"
RASTER_DIR = BACKEND_DIR / "rasters"
MODELS_DIR = ROOT / "models"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
GRID_DIR = OUT_DIR / "grid"

RAW_LISTINGS = RAW_DIR / "listings.csv"                  # your manually collected listings (with coordinates)
SYNTHETIC_LISTINGS = RAW_DIR / "listings_synthetic.csv"  # demo data made by scripts/make_synthetic_data.py
