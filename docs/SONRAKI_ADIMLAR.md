# Proje Durumu ve Sonraki Adımlar (Emre Anil · Yasin Mahmut Sarıaslan)

Durum: sistem **%100 gerçek Sincan verileriyle** çalışıyor (`synthetic: false`). Teslim tarihi: **20 Aralık 2026**.

| # | İş | Durum | Not |
|---|---|---|---|
| 1 | En az 300 kullanılabilir ilan | ✅ 301 / 300 | `Tarla`: 166, `Konut`: 115, `Sanayi`: 13, `Ticari`: 7 |
| 2 | Her ilana koordinat (enlem, boylam) | ✅ 301 / 301 | tüm ilanlar Sincan BBOX (`32.23, 39.62, 32.66, 40.15`) içinde |
| 3 | Satıcı adı sütunu silindi | ✅ temizlendi | rapora/GitHub'a `data/raw` ve `data/private` konmaz |
| 4 | GEE rasterları (8 katman, 30 m) | ✅ tamamlandı | Sentinel-2, SRTM, VIIRS, WorldCover, Dynamic World (`data/backend/rasters/`) |
| 5 | OSM vektör katmanları (6 katman) | ✅ tamamlandı | yol, su, park, toplu taşıma, okul, hastane (`data/backend/vector/`) |
| 6 | Eğitim, harita ve `.gpkg`/`.shp` | ✅ tamamlandı | LightGBM Blok-CV R² = 0.643 · Moran's I = 0.436 · `value_points.gpkg/.shp` hazır |
| 7 | GitHub + Zenodo + yayın | ⬜ kalan | `docs/deployment_guide.md` (`parcel-valuation-gis-github.zip` hazır) |
| 8 | Final Rapor | ⬜ kalan | `docs/report_template.md` + Sentinel-2 RGB ekran görüntüsü + özel URL eki |
