# Listing collection protocol (do this by hand - bots/scrapers are NOT allowed)

1. Study area: Sincan, Ankara (config.py → `STUDY_AREA_NAME`, `BBOX`, `CENTER_LATLON`). It needs ≥300 "Satılık Arsa" listings.
2. Collect **at least 300 listings within ~2 months**; write the first and last collection date in the report.
3. Open each listing in a normal browser, read the ad details and copy them into
   `data/raw/listings.csv` (template: `data/templates/listings_template.csv`). Follow the terms of use of every site.
4. Columns: `ilan_no, ilan_tarihi, url, imar_durumu, m2, fiyat_tl, kaks_emsal, gabari, tapu_durumu, kimden,
   latitude, longitude, mahalle`. **Never record seller names or phone numbers.** Keep the URL of every listing.
5. Coordinates: use the location pin on the listing map (open it in Google/OSM, right-click → copy lat, lon).
   If the ad only shows a mahalle, skip it unless you can really identify the parcel.
6. Numbers may be written Turkish style (`1.250.000`, `750 m²`) - the validator understands them.
7. Quality rules: drop duplicates (same parcel advertised twice), obviously wrong prices (e.g. 1 TL, or per-m² price typed as total,
   or a share/hisse price), and ads outside the study area. Mixed zoning text such as `Turizm + Ticari` is read as one class
   (priority Sanayi > Turizm > Ticari > Konut > Tarla).
8. Run `python scripts/prepare_listings.py your_file.csv` for a quality report, then `python scripts/run_all.py --partial`.

**Privacy / publication:** `data/raw/` and `data/private/` are git-ignored. Only `data/processed/` is published
(coordinates, price, m², imar, date, emsal, gabari, tapu, kimden, mahalle + features). İlan No and URLs go in the private appendix of the report.
