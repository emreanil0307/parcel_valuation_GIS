"""End-to-end analysis: spatial autocorrelation -> model comparison -> best model -> maps."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from src import build_dataset, modeling, registry, spatial_stats, valuation
from src.features import FEATURES
from src.layers import load_layers

CLUSTER_COLORS = {"HH": "#d7191c", "LL": "#2c7bb6", "HL": "#fdae61", "LH": "#abd9e9", "Not significant": "#d9d9d9"}


def md_table(df, floatfmt=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def run_spatial_analysis(ds, log=print):
    xy = ds[["x", "y"]].values
    y = ds.unit_tl_m2.values
    g = spatial_stats.morans_i(y, xy)
    gl = spatial_stats.morans_i(np.log(y), xy)
    lisa = spatial_stats.local_moran(y, xy)
    pd.DataFrame([{"variable": "unit_tl_m2", **g}, {"variable": "log(unit_tl_m2)", **gl}]).to_csv(
        config.TABLE_DIR / "morans_i.csv", index=False)
    out = ds[["point_id", "latitude", "longitude", "unit_tl_m2"]].join(lisa)
    out.to_csv(config.TABLE_DIR / "lisa_results.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for c, col in CLUSTER_COLORS.items():
        m = lisa.cluster == c
        ax[0].scatter(ds.longitude[m], ds.latitude[m], s=26 if c != "Not significant" else 14, c=col, label=f"{c} ({m.sum()})",
                      edgecolor="k" if c != "Not significant" else "none", linewidth=0.3)
    ax[0].set_title("LISA cluster map of land value (TL/m²), p<0.05")
    ax[0].set_xlabel("lon"); ax[0].set_ylabel("lat"); ax[0].legend(fontsize=8)
    ax[1].scatter(lisa.z, lisa.lag_z, s=12, c=[CLUSTER_COLORS[c] for c in lisa.cluster])
    ax[1].axhline(0, c="k", lw=0.6); ax[1].axvline(0, c="k", lw=0.6)
    b = np.polyfit(lisa.z, lisa.lag_z, 1)
    xs = np.linspace(lisa.z.min(), lisa.z.max(), 10)
    ax[1].plot(xs, b[0] * xs + b[1], c="k")
    ax[1].set_title(f"Moran scatterplot  I = {g['I']:.3f} (p = {g['p_sim']:.3f})")
    ax[1].set_xlabel("value − mean"); ax[1].set_ylabel("spatial lag")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "lisa_map.png", dpi=150); plt.close(fig)
    log(f"Global Moran's I (unit price) = {g['I']:.3f}, z = {g['z']:.2f}, p = {g['p_sim']:.4f}")
    log("LISA clusters: " + ", ".join(f"{k}={v}" for k, v in lisa.cluster.value_counts().items()))
    return g, lisa


def fit_register(ds, layers, n_iter=12, block_m=config.BLOCK_SIZE_M, k=config.N_FOLDS, log=print, extra_meta=None):
    X, y = ds[FEATURES], ds.unit_tl_m2.values
    blocks = modeling.block_ids(ds.x, ds.y, block_m)
    folds = modeling.make_folds(blocks, k)
    log(f"{len(ds)} listings, {len(np.unique(blocks))} spatial blocks of {block_m} m, {len(folds)}-fold block CV")
    table, trials, best_params, results = modeling.compare_models(X, y, folds, n_iter, log=log)
    ml = table[~table.model.str.contains("baseline")]
    best_name = ml.iloc[0].model
    best_model = modeling.build_final(best_name, best_params[best_name])
    leaky = modeling.random_cv_r2(best_model, X, y)
    table["random_cv_r2 (leaky, best only)"] = [leaky if m == best_name else np.nan for m in table.model]
    best_model.fit(X, y)
    meta = {"model_name": best_name, "params": best_params[best_name], "cv_r2": float(results[best_name]["r2"]),
            "cv_rmse": float(results[best_name]["rmse"]), "cv_mae": float(results[best_name]["mae"]),
            "n_rows": int(len(ds)), "block_m": block_m, "n_folds": len(folds), **(extra_meta or {})}
    meta = registry.save_model(best_model, FEATURES, meta)
    return {"table": table, "trials": trials, "best_name": best_name, "best_model": best_model, "meta": meta,
            "oof": results[best_name]["oof"], "folds": folds}


def save_model_outputs(res, ds):
    table, trials = res["table"], res["trials"]
    table.to_csv(config.TABLE_DIR / "model_comparison.csv", index=False)
    (config.TABLE_DIR / "model_comparison.md").write_text(md_table(table.drop(columns=["best_params"])), encoding="utf-8")
    trials.to_csv(config.TABLE_DIR / "tuning_log.csv", index=False)
    imp, method = modeling.explain(res["best_model"], ds[FEATURES], config.FIG_DIR / "shap_summary.png")
    imp.to_csv(config.TABLE_DIR / "feature_importance.csv", index=False)
    pd.DataFrame({"point_id": ds.point_id, "pred_oof_tl_m2": res["oof"]}).to_csv(
        config.PROCESSED_DIR / "listing_predictions.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(ds.unit_tl_m2, res["oof"], s=10, alpha=0.7)
    lim = [0, max(ds.unit_tl_m2.max(), np.nanmax(res["oof"])) * 1.05]
    ax.plot(lim, lim, "k--", lw=0.8); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("observed TL/m²"); ax.set_ylabel("block-CV predicted TL/m²")
    ax.set_title(f"{res['best_name']}  R²={res['meta']['cv_r2']:.2f}  RMSE={res['meta']['cv_rmse']:.0f}")
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "obs_vs_pred.png", dpi=150); plt.close(fig)
    return imp, method


def make_maps(bundle, layers, vp, cell_m=config.CELL_SIZE_M, log=print):
    profile = valuation.default_profile(vp)
    pred, LON, LAT = valuation.predict_grid(bundle, layers, profile, cell_m)
    idx = valuation.price_index(pred)
    np.savez_compressed(config.GRID_DIR / f"value_grid_{cell_m}m.npz", pred=pred.astype("float32"),
                        index=idx.astype("float32"), lon=LON[0].astype("float32"), lat=LAT[:, 0].astype("float32"),
                        profile=json.dumps(profile), bounds=np.array(config.BBOX))
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    for a, arr, title, lab in ((ax[0], pred, f"Predicted land value (TL/m²) - {cell_m} m grid", "TL/m²"),
                               (ax[1], idx, "Land price index (median = 100)", "index")):
        im = a.imshow(arr, extent=(config.BBOX[0], config.BBOX[2], config.BBOX[1], config.BBOX[3]),
                      cmap="RdYlGn_r", vmin=np.nanpercentile(arr, 2), vmax=np.nanpercentile(arr, 98), aspect="auto")
        a.scatter(vp.longitude, vp.latitude, s=3, c="k", alpha=0.35)
        a.set_title(title); a.set_xlabel("lon"); a.set_ylabel("lat"); plt.colorbar(im, ax=a, label=lab)
    fig.suptitle(f"Reference parcel: {profile['imar']}, {profile['area_m2']:.0f} m², emsal {profile['emsal']:.2f}", fontsize=9)
    fig.tight_layout(); fig.savefig(config.FIG_DIR / "land_value_map.png", dpi=150); plt.close(fig)
    log(f"grid {pred.shape} ({pred.size:,} cells); median {np.nanmedian(pred):,.0f} TL/m²")
    return pred, idx


def run(n_iter=12, cell_m=config.CELL_SIZE_M, log=print, allow_partial=False):
    for d in (config.FIG_DIR, config.TABLE_DIR, config.GRID_DIR):
        d.mkdir(parents=True, exist_ok=True)
    layers = load_layers()
    vp, ds = build_dataset.run_build(allow_partial=allow_partial)
    run_spatial_analysis(ds, log)
    res = fit_register(ds, layers, n_iter=n_iter, log=log)
    imp, method = save_model_outputs(res, ds)
    log(f"\nModel comparison (spatial block CV):\n{res['table'][['model','cv_r2','cv_rmse','cv_mae']].round(3).to_string(index=False)}")
    log(f"\nBest: {res['best_name']}  ({method}); top features: {', '.join(imp.feature.head(6))}")
    bundle = registry.load_version()
    make_maps(bundle, layers, vp, cell_m, log)
    return res
