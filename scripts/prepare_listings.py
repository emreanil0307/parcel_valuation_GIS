"""Clean your collected listing CSV.
Usage: python scripts/prepare_listings.py path/to/your_listings.csv
Writes: data/raw/listings_hepsiemlak_cleaned.csv (private), docs/listing_quality_report.md,
        data/processed/collection_status.json (counts only; shown on the app home page)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

import config
from src import listing_prep


def main(path, out=None):
    raw = pd.read_csv(path, encoding="utf-8-sig", sep=None, engine="python")
    clean, rep = listing_prep.prepare(raw)
    out = Path(out or config.RAW_DIR / "listings_hepsiemlak_cleaned.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out, index=False, encoding="utf-8-sig")
    (config.ROOT / "docs").mkdir(exist_ok=True)
    (config.ROOT / "docs" / "listing_quality_report.md").write_text(listing_prep.report_markdown(rep), encoding="utf-8")
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    status = {k: rep[k] for k in ("n_raw", "n_usable", "n_excluded", "n_with_coordinates", "n_ready", "target",
                                  "date_min", "date_max", "by_imar")}
    (config.PROCESSED_DIR / "collection_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=1), encoding="utf-8")
    print(listing_prep.report_markdown(rep)[:1800])
    print(f"cleaned file -> {out}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
