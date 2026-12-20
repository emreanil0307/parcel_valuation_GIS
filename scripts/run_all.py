"""Run the whole pipeline: python scripts/run_all.py [--iter 12] [--cell 30] [--synthetic] [--partial]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import train_pipeline  # noqa: E402
import config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--iter", type=int, default=12, help="random-search trials per model")
    ap.add_argument("--cell", type=int, default=config.CELL_SIZE_M, help="grid cell size in metres")
    ap.add_argument("--partial", action="store_true", help="skip listings that still have no coordinates")
    ap.add_argument("--synthetic", action="store_true", help="(re)generate the synthetic demo data first")
    a = ap.parse_args()
    if a.synthetic:
        import make_synthetic_data
        make_synthetic_data.main()
    train_pipeline.run(n_iter=a.iter, cell_m=a.cell, allow_partial=a.partial)
