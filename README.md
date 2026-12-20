# A GIS and ML-Based Land Parcel Valuation System for Decision Support

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25430246.svg)](https://doi.org/10.5281/zenodo.25430246)

*Course:* CPE419 Geographic Information Systems, Karabük University  
*Group members:* Emre Anil (2210213045) · Yasin Mahmut Sarıaslan (2210213015)  
*Supervisor:* Dr. Öğr. Üyesi Sohaib K. M. Abujayyab  
*Study area:* Sincan, Ankara (BBOX: 32.23, 39.62, 32.66, 40.15) 

*Hosted system:* https://sincan-parcel-valuation.streamlit.app/


> ℹ️ *Disclaimer:* Results are guidance only and *not an official appraisal* by a licensed valuation expert.

## Overview
This project is a standalone GIS and machine-learning decision-support system that estimates land value (TL/m² and Price Index) in *Sincan, Ankara. It combines **301* manually collected and geocoded "Satılık Arsa" listings (2026-05-24 to 2026-12-15: 166 Tarla, 115 Konut, 13 Sanayi, 7 Ticari) with *25 local spatial features* across three groups:

1. *Listing attributes (7):* parcel area (m²), emsal (KAKS), gabari (m), title deed type (tapu), seller type (kimden), and zoning class (İmar one-hot: Konut, Ticari, Sanayi, Turizm, Tarla).
2. *Remote sensing (8, 30 m via Google Earth Engine, 100 m mean around each parcel):* Sentinel-2 NDVI, NDBI, MNDWI, VIIRS night-time lights (ntl), SRTM elevation and slope, ESA WorldCover builtup_share, and Dynamic World builtup_change.
3. *Accessibility (7, via OpenStreetMap):* Euclidean distance to Sincan centre (d_center), major roads (d_road, 2,750 features), public transit (d_transit, 673 features), schools (d_school, 232 features), hospitals (d_hospital, 52 features), parks (d_park, 699 features), and waterways (d_water, 73 features).

All feature layers are stored locally in data/backend/, so the web application runs completely standalone without calling external APIs at runtime.

## Key Results (301 Real Listings)
- *Spatial autocorrelation:* Global Moran's I = *0.436* (z = 17.30, p = 0.0010), confirming strong spatial clustering of land prices. LISA identified 21 High-High, 6 Low-Low, and 4 Low-High clusters.
- *Model comparison (5-fold spatial block cross-validation, 1.5 km blocks, 159 blocks):*

| Model             | Block-CV R² | Block-CV RMSE (TL/m²) | Block-CV MAE (TL/m²) |
|-------------------|------------:|----------------------:|---------------------:|
| *LightGBM (Best)* | *0.643*     | *2,879*               | *1,612*              |
| XGBoost           | 0.619       | 2,974                 | 1,614                |
| Random Forest     | 0.614       | 2,993                 | 1,604                |
| Ridge (baseline)  | 0.505       | 3,390                 | 1,822                |

- *Top SHAP predictors:* imar_Tarla, area_m2, d_hospital, ntl (night-time lights), imar_Konut, and d_center.
- *District-wide prediction grid (100 m resolution, 216,530 cells):* median *2,872 TL/m²*.

## Web GIS Application (10 Pages)
The Streamlit + Folium application (app/app.py, Turkish default with an English language switch) provides:
1. *Home dashboard:* KPI metrics, interactive listings map, value-class & zoning charts, price distribution, and collection progress.
2. *Map & click prediction:* Click anywhere in Sincan (or select a listing) to inspect predicted TL/m², total price, price index, nearest listings, and all 25 local feature values.
3. *Fair-price check:* Compare asking price against model prediction (Underpriced, Fair, or Overpriced within ±15% configurable band).
4. *Listing search:* Filter by budget, area (m²), and zoning to rank best-value options on the map.
5. *Filter & visualise:* Filter listings and overlay the predicted value surface.
6. *Scenarios:* Simulate adding a new transit station, adding a park, or changing emsal and visualise percentage value changes.
7. *Price index map:* Interactive spatial price index (study-area median = 100) at 100 m, 60 m, or 30 m grid resolution with CSV export.
8. *Upload & update model:* Upload new CSV/GeoJSON listings or point layers with validation, retrain the model, and compare before/after metrics and versions.
9. *Data readiness:* Validate raw listing CSVs (removing seller names/phones, flagging duplicates and missing fields).
10. *Downloads & about:* Export predictions, value_points.geojson, comparison tables, and figures (lisa_map.png, shap_summary.png, land_value_map.png).

## Quick Start
bash
pip install -r requirements.txt
streamlit run app/app.py


To run the unit tests or re-run the pipeline locally:
bash
python tests/test_core.py
python scripts/run_all.py --partial --cell 100 --iter 12


## Repository Layout
text
config.py                 project metadata, supervisor, Sincan BBOX, model parameters
app/app.py                10-page Streamlit + Folium web GIS (TR/EN)
src/                      geo, layers, validation, listing_prep, build_dataset,
                          spatial_stats (Moran/LISA), modeling (block-CV, SHAP), registry, valuation, retrain
scripts/                  run_all, prepare_listings, suggest_bbox, download_osm, tif_to_npz,
                          export_spatial, data_entry_app, make_synthetic_data
gee/gee_export.js         Google Earth Engine export script (Sentinel-2 RGB + 8 raster layers)
data/backend/             standalone local vector (.geojson) and raster (.npz) feature layers
data/processed/           PUBLIC outputs: value_points (.csv, .geojson, .gpkg, .shp),
                          regression_dataset.csv, listing_predictions.csv, collection_status.json
data/raw, data/private    PRIVATE (git-ignored): raw listings with İlan No / URL
models/, outputs/         trained model registry (model_v1.joblib); figures, tables, grids
docs/                     data_dictionary, data_collection_protocol, deployment_guide,
                          report_template, listing_quality_report
tests/                    unit tests + smoke tests


## Method & Privacy Notes
- *Target:* unit_tl_m2 = Fiyat / m²; trained on log(1 + price), predicted in TL/m².
- *Mixed zoning:* Mapped to a single priority class (Sanayi > Turizm > Ticari > Konut > Tarla).
- *Privacy:* Seller names and phone numbers are never stored. İlan No and listing URLs are kept strictly in data/raw and data/private (git-ignored) for the private report appendix and are not published on GitHub or Zenodo.

## Limitations
Asking prices are not final transaction prices; listing map pins can be approximate; ~301 points yield a block-CV estimate with regional variance; parcel-level cadastral zoning polygons are not included; shared-title (hisse) listings can distort unit prices; results are for decision-support guidance only.

Data sources: Sentinel-2, SRTM, VIIRS, ESA WorldCover, Dynamic World via Google Earth Engine; © OpenStreetMap contributors (ODbL).
