"""Upload new listings -> validate -> append -> recompute features -> retrain -> before/after report."""
import numpy as np
import pandas as pd

import config
from src import build_dataset, modeling, registry, validation
from src.features import FEATURES
from src.layers import BackendLayers
from src.train_pipeline import fit_register


def _is_duplicate_location(lat: float, lon: float, existing_lat: np.ndarray, existing_lon: np.ndarray, tol_m: float = 5.0) -> bool:
    """Return True if (lat, lon) is within tol_m meters of any point in existing arrays."""
    if len(existing_lat) == 0:
        return False
    cos_lat = np.cos(np.radians(lat))
    dlat = (existing_lat - lat) * 111_320.0
    dlon = (existing_lon - lon) * 111_320.0 * cos_lat
    return bool(np.any(dlat * dlat + dlon * dlon <= tol_m * tol_m))


def append_listings(clean: pd.DataFrame, tol_m: float = 5.0) -> tuple:
    """Append validated rows (output of validate_listings) to value_points.csv, skipping duplicate locations; returns (vp, new_ids)."""
    vp = build_dataset.load_value_points()
    if "mahalle" not in vp:
        vp["mahalle"] = ""
    if clean is None or len(clean) == 0:
        return vp, []

    # Filter out rows whose location already exists in vp or earlier in clean
    ex_lat = vp["latitude"].to_numpy(dtype=float) if len(vp) else np.array([], dtype=float)
    ex_lon = vp["longitude"].to_numpy(dtype=float) if len(vp) else np.array([], dtype=float)
    keep_mask = []
    kept_lat, kept_lon = list(ex_lat), list(ex_lon)
    for la, lo in zip(clean.latitude.values, clean.longitude.values):
        la_f, lo_f = float(la), float(lo)
        if _is_duplicate_location(la_f, lo_f, np.asarray(kept_lat, dtype=float), np.asarray(kept_lon, dtype=float), tol_m=tol_m):
            keep_mask.append(False)
        else:
            keep_mask.append(True)
            kept_lat.append(la_f)
            kept_lon.append(lo_f)
    clean = clean.loc[keep_mask].reset_index(drop=True)
    if len(clean) == 0:
        return vp, []

    start = int(vp.point_id.max()) + 1 if len(vp) else 1
    new = pd.DataFrame({
        "point_id": range(start, start + len(clean)), "latitude": clean.latitude.values,
        "longitude": clean.longitude.values,
        "listing_date": clean["ilan_tarihi"].values if "ilan_tarihi" in clean else "",
        "imar": clean.imar.values, "area_m2": clean.area_m2.values, "price_tl": clean.price_tl.values,
        "unit_tl_m2": clean.unit_tl_m2.values, "emsal": clean.emsal.values, "gabari": clean.gabari.values,
        "tapu": clean.tapu.values, "kimden": clean.kimden.values,
        "mahalle": clean["mahalle"].values if "mahalle" in clean else "", "source": "uploaded"})
    vp = pd.concat([vp, new], ignore_index=True)
    return vp, list(new.point_id)


def retrain(clean: pd.DataFrame, layers: BackendLayers, retune=False, n_iter=8, log=print):
    """Returns dict with before/after accuracy and the new model version."""
    old_bundle = registry.load_version()
    old_meta = old_bundle["meta"]
    vp, new_ids = append_listings(clean)
    ds = build_dataset.build_regression_dataset(vp, layers)        # features recomputed locally
    is_new = ds.point_id.isin(new_ids).values
    # old model on the NEW rows = honest out-of-sample test of the current version
    y_new = ds.loc[is_new, "unit_tl_m2"].values
    if is_new.any():
        old_pred = np.asarray(old_bundle["model"].predict(ds.loc[is_new, old_bundle["features"]]), float)
        old_rmse = float(np.sqrt(np.mean((old_pred - y_new) ** 2)))
    else:
        old_rmse = float("nan")

    if retune:
        res = fit_register(ds, layers, n_iter=n_iter, log=log, extra_meta={"update": "retuned"})
    else:   # keep the best model family + hyper-parameters, refit on all data
        X, y = ds[FEATURES], ds.unit_tl_m2.values
        folds = modeling.make_folds(modeling.block_ids(ds.x, ds.y, old_meta.get("block_m", config.BLOCK_SIZE_M)),
                                    old_meta.get("n_folds", config.N_FOLDS))
        model = modeling.build_final(old_meta["model_name"], old_meta["params"])
        cv = modeling.cv_evaluate(model, X, y, folds)
        model.fit(X, y)
        meta = registry.save_model(model, FEATURES, {
            "model_name": old_meta["model_name"], "params": old_meta["params"], "cv_r2": cv["r2"],
            "cv_rmse": cv["rmse"], "cv_mae": cv["mae"], "n_rows": int(len(ds)),
            "block_m": old_meta.get("block_m"), "n_folds": len(folds), "update": "refit (same hyper-parameters)"})
        res = {"meta": meta, "oof": cv["oof"], "best_model": model}
    new_rmse_on_new = (float(np.sqrt(np.mean((res["oof"][is_new] - y_new) ** 2))) if is_new.any() else float("nan"))
    # persist data only after a successful training run
    build_dataset.write_outputs(vp, ds)
    pd.DataFrame({"point_id": ds.point_id, "pred_oof_tl_m2": res["oof"]}).to_csv(
        config.PROCESSED_DIR / "listing_predictions.csv", index=False)
    return {"before": {"version": old_meta["version"], "date": old_meta["trained_at"], "n_rows": old_meta["n_rows"],
                       "cv_r2": old_meta["cv_r2"], "cv_rmse": old_meta["cv_rmse"], "rmse_on_new_rows": old_rmse},
            "after": {"version": res["meta"]["version"], "date": res["meta"]["trained_at"], "n_rows": int(len(ds)),
                      "cv_r2": res["meta"]["cv_r2"], "cv_rmse": res["meta"]["cv_rmse"],
                      "rmse_on_new_rows": new_rmse_on_new},
            "n_new": int(is_new.sum())}
