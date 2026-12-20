"""Tiny model registry: models/model_vN.joblib + models/registry.json (version, date, metrics)."""
import datetime as dt
import json

import joblib

import config

REG = config.MODELS_DIR / "registry.json"


def _read():
    return json.loads(REG.read_text(encoding="utf-8")) if REG.exists() else []


def list_versions():
    return _read()


def save_model(model, features, meta: dict) -> dict:
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    reg = _read()
    n = len(reg) + 1
    meta = dict(meta)
    meta.update({"version": f"v{n}", "trained_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
                 "features": list(features)})
    joblib.dump({"model": model, "features": list(features), "meta": meta},
                config.MODELS_DIR / f"model_v{n}.joblib", compress=3)
    reg.append(meta)
    REG.write_text(json.dumps(reg, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return meta


def load_version(version=None):
    reg = _read()
    if not reg:
        raise FileNotFoundError("No trained model found. Run: python scripts/run_all.py")
    v = version or reg[-1]["version"]
    return joblib.load(config.MODELS_DIR / f"model_{v}.joblib")


def registry_signature():
    return REG.stat().st_mtime if REG.exists() else 0.0
