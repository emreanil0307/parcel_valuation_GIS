// ============================================================================
// Google Earth Engine (Code Editor) - remote-sensing features for land valuation
// CME434 final project.  Paste into https://code.earthengine.google.com and press Run,
// then start the 8 exports from the "Tasks" tab. (Not tested by the assistant - no GEE access.)
// Output: 8 GeoTIFFs (EPSG:4326, 30 m) in Drive folder "parcel_valuation_rasters".
// Then:   python scripts/tif_to_npz.py <folder with the tifs>
// ============================================================================

// ---- 1. study area: SAME bbox as config.BBOX  (west, south, east, north) - full Sincan district (incl. Yenikent, İncirlik, Malıköy, Temelli, Alcı OSB, Çokören, Girmeç, İlyakut) ----
var bbox = ee.Geometry.Rectangle([32.23, 39.62, 32.66, 40.15]);
Map.centerObject(bbox, 10);

// ---- 2. dates ----
var START = '2026-09-03';           // start of the 3-month window (adjust to your listing collection period)
var END   = '2026-12-03';
var BASE_YEAR_START = '2019-06-01', BASE_YEAR_END = '2019-09-30';   // for built-up change

// ---- 3. Sentinel-2 RGB image of the study area (+ image date for the report) ----
var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(bbox).filterDate(START, END)
  .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 20));
print('Sentinel-2 images used:', s2.size());
var latest = ee.Image(s2.sort('system:time_start', false).first());
print('Latest S2 image date (annotate this on the figure):',
      ee.Date(latest.get('system:time_start')).format('YYYY-MM-dd'));
Map.addLayer(latest.clip(bbox), {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'Sentinel-2 RGB (latest)');

// ---- 4. indices from the cloud-filtered median composite ----
var comp = s2.median().clip(bbox);
var ndvi  = comp.normalizedDifference(['B8',  'B4' ]).rename('ndvi');
var ndbi  = comp.normalizedDifference(['B11', 'B8' ]).rename('ndbi');
var mndwi = comp.normalizedDifference(['B3',  'B11']).rename('mndwi');

// ---- 5. night lights (VIIRS monthly, median of the 12 latest months available) ----
var ntl = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMCFG').select('avg_rad')
  .sort('system:time_start', false).limit(12).median().rename('ntl');

// ---- 6. terrain ----
var elev  = ee.Image('USGS/SRTMGL1_003').rename('elevation');
var slope = ee.Terrain.slope(elev).rename('slope');

// ---- 7. built-up share (ESA WorldCover 2021, class 50) and built-up change (Dynamic World) ----
var wc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');
var builtShare = wc.eq(50).rename('builtup_share')
  .reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 1024})
  .reproject({crs: 'EPSG:4326', scale: 30});
var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1').filterBounds(bbox).select('built');
var builtNow  = dw.filterDate(START, END).mean();
var built2019 = dw.filterDate(BASE_YEAR_START, BASE_YEAR_END).mean();
var builtChange = builtNow.subtract(built2019).rename('builtup_change');

// ---- 8. quick look ----
Map.addLayer(ndvi,  {min: 0, max: 0.8, palette: ['white', 'green']}, 'NDVI', false);
Map.addLayer(ndbi,  {min: -0.4, max: 0.4, palette: ['green', 'white', 'red']}, 'NDBI', false);
Map.addLayer(mndwi, {min: -0.6, max: 0.6, palette: ['white', 'blue']}, 'MNDWI', false);
Map.addLayer(ntl,   {min: 0, max: 30, palette: ['black', 'yellow']}, 'VIIRS NTL', false);
Map.addLayer(slope, {min: 0, max: 20}, 'Slope', false);

// ---- 9. exports (file names must stay exactly like this: they become the feature names) ----
function exportImg(img, name) {
  Export.image.toDrive({
    image: img.toFloat().clip(bbox), description: name, fileNamePrefix: name,
    folder: 'parcel_valuation_rasters', region: bbox, scale: 30, crs: 'EPSG:4326', maxPixels: 1e9
  });
}
exportImg(ndvi, 'ndvi');           exportImg(ndbi, 'ndbi');         exportImg(mndwi, 'mndwi');
exportImg(ntl, 'ntl');             exportImg(elev, 'elevation');    exportImg(slope, 'slope');
exportImg(builtShare, 'builtup_share');                              exportImg(builtChange, 'builtup_change');

// ---- 10. OPTIONAL: mean within 100 m of every listing point (to cross-check the local rasters) ----
// Upload value_points.csv (point_id, latitude, longitude) as a table asset, then:
// var pts = ee.FeatureCollection('users/<you>/value_points').map(function (f) {
//   return f.setGeometry(ee.Geometry.Point([f.getNumber('longitude'), f.getNumber('latitude')]));
// });
// var stack = ndvi.addBands([ndbi, mndwi, ntl, elev, slope, builtShare, builtChange]);
// var table = stack.reduceRegions({collection: pts.map(function (f) { return f.buffer(100); }),
//                                  reducer: ee.Reducer.mean(), scale: 30});
// Export.table.toDrive({collection: table, description: 'gee_point_features', fileFormat: 'CSV'});
