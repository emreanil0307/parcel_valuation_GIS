"""Model comparison with spatial block cross-validation, tuning and explanation."""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config


def wrap(est):
    """Train on log(1+price), predict in TL/m2."""
    return TransformedTargetRegressor(regressor=est, func=np.log1p, inverse_func=np.expm1)


# ------------------------------------------------------------------ folds
def block_ids(x, y, block_m=config.BLOCK_SIZE_M):
    bx = np.floor((np.asarray(x) - np.min(x)) / block_m).astype(int)
    by = np.floor((np.asarray(y) - np.min(y)) / block_m).astype(int)
    return bx * 100000 + by


def make_folds(blocks, k=config.N_FOLDS, seed=config.RANDOM_STATE):
    """Spatial block CV: whole blocks are assigned to folds, so test points are never next to
    training points of the same block."""
    ub = np.unique(blocks)
    k = min(k, len(ub))
    rng = np.random.default_rng(seed)
    rng.shuffle(ub)
    fold_of = {b: i % k for i, b in enumerate(ub)}
    f = np.array([fold_of[b] for b in blocks])
    return [(np.where(f != i)[0], np.where(f == i)[0]) for i in range(k)]


# ------------------------------------------------------------------ candidates
def get_candidates(seed=config.RANDOM_STATE):
    """name -> (estimator, param distribution)."""
    c = {}
    c["RandomForest"] = (RandomForestRegressor(random_state=seed, n_jobs=-1), {
        "n_estimators": [200, 300, 500], "max_depth": [None, 8, 12, 16],
        "min_samples_leaf": [1, 2, 4], "max_features": [0.3, 0.5, 0.8, 1.0]})
    try:
        from xgboost import XGBRegressor
        c["XGBoost"] = (XGBRegressor(random_state=seed, n_jobs=-1, verbosity=0, tree_method="hist"), {
            "n_estimators": [200, 400, 600], "max_depth": [3, 4, 6], "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5]})
    except Exception:
        c["HistGradientBoosting (XGBoost not installed)"] = (HistGradientBoostingRegressor(random_state=seed), {
            "max_iter": [150, 300], "learning_rate": [0.03, 0.06, 0.1], "max_leaf_nodes": [8, 15, 31],
            "min_samples_leaf": [5, 10, 20]})
    try:
        from lightgbm import LGBMRegressor
        c["LightGBM"] = (LGBMRegressor(random_state=seed, n_jobs=-1, verbose=-1, subsample_freq=1), {
            "n_estimators": [200, 400, 600], "num_leaves": [15, 31, 63], "learning_rate": [0.03, 0.05, 0.1],
            "subsample": [0.7, 0.85, 1.0], "colsample_bytree": [0.6, 0.8, 1.0], "min_child_samples": [5, 10, 20]})
    except Exception:
        c["ExtraTrees (LightGBM not installed)"] = (ExtraTreesRegressor(random_state=seed, n_jobs=-1), {
            "n_estimators": [200, 400], "max_depth": [None, 10, 16], "min_samples_leaf": [1, 2, 4],
            "max_features": [0.5, 0.8, 1.0]})
    return c


def baseline_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=3.0))


# ------------------------------------------------------------------ evaluation
def cv_evaluate(model, X, y, folds):
    """Out-of-fold predictions (TL/m2) + pooled and per-fold metrics."""
    y = np.asarray(y, float)
    oof = np.full(len(y), np.nan)
    fr2, frm = [], []
    for tr, te in folds:
        m = clone(model)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = m.predict(X.iloc[te])
        fr2.append(r2_score(y[te], oof[te]) if len(te) > 1 else np.nan)
        frm.append(float(np.sqrt(mean_squared_error(y[te], oof[te]))))
    return {"oof": oof, "r2": float(r2_score(y, oof)), "rmse": float(np.sqrt(mean_squared_error(y, oof))),
            "mae": float(mean_absolute_error(y, oof)), "fold_r2": fr2, "fold_rmse": frm}


def tune(name, est, space, X, y, folds, n_iter, seed=config.RANDOM_STATE):
    """Random search: every trial = a new training run with different hyper-parameters."""
    grid = int(np.prod([len(v) for v in space.values()]))
    trials = []
    best = None
    for i, params in enumerate(ParameterSampler(space, n_iter=min(n_iter, grid), random_state=seed), 1):
        m = wrap(clone(est).set_params(**params))
        t0 = time.time()
        r = cv_evaluate(m, X, y, folds)
        trials.append({"model": name, "trial": i, **params, "cv_r2": r["r2"], "cv_rmse": r["rmse"],
                       "seconds": round(time.time() - t0, 2)})
        if best is None or r["rmse"] < best[1]["rmse"]:
            best = (params, r)
    return best[0], best[1], trials


def compare_models(X, y, folds, n_iter=12, seed=config.RANDOM_STATE, log=print):
    rows, trials_all, best_params = [], [], {}
    r = cv_evaluate(wrap(baseline_model()), X, y, folds)
    rows.append({"model": "Ridge (baseline)", "cv_r2": r["r2"], "cv_rmse": r["rmse"], "cv_mae": r["mae"],
                 "r2_fold_mean": np.nanmean(r["fold_r2"]), "r2_fold_std": np.nanstd(r["fold_r2"]),
                 "best_params": "alpha=3 (not tuned)", "trials": 1})
    results = {}
    for name, (est, space) in get_candidates(seed).items():
        log(f"tuning {name} ({min(n_iter, int(np.prod([len(v) for v in space.values()])))} trials) ...")
        params, r, trials = tune(name, est, space, X, y, folds, n_iter, seed)
        trials_all += trials
        best_params[name] = params
        results[name] = r
        rows.append({"model": name, "cv_r2": r["r2"], "cv_rmse": r["rmse"], "cv_mae": r["mae"],
                     "r2_fold_mean": np.nanmean(r["fold_r2"]), "r2_fold_std": np.nanstd(r["fold_r2"]),
                     "best_params": str(params), "trials": len(trials)})
    table = pd.DataFrame(rows).sort_values("cv_rmse").reset_index(drop=True)
    return table, pd.DataFrame(trials_all), best_params, results


def random_cv_r2(est_with_params, X, y, k=config.N_FOLDS, seed=config.RANDOM_STATE):
    """Ordinary (non-spatial) K-fold R2 - shown only to illustrate how much spatial leakage inflates it."""
    folds = list(KFold(k, shuffle=True, random_state=seed).split(X))
    return cv_evaluate(est_with_params, X, y, folds)["r2"]


def build_final(name, params, seed=config.RANDOM_STATE):
    est, _ = get_candidates(seed)[name]
    return wrap(clone(est).set_params(**params))


# ------------------------------------------------------------------ explanation
def explain(model, X, out_png=None):
    """SHAP (tree models). Falls back to permutation importance if SHAP is unavailable."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reg = getattr(model, "regressor_", model)
    try:
        import shap
        sv = shap.TreeExplainer(reg).shap_values(X)
        imp = pd.DataFrame({"feature": X.columns, "importance": np.abs(sv).mean(axis=0)})
        if out_png:
            shap.summary_plot(sv, X, show=False, max_display=15)
            plt.title("SHAP summary (impact on log unit price)")
            plt.tight_layout()
            plt.savefig(out_png, dpi=150)
            plt.close()
        method = "SHAP mean |value|"
    except Exception as e:                                       # noqa: BLE001
        pi = permutation_importance(model, X, model.predict(X), n_repeats=10, random_state=config.RANDOM_STATE,
                                    scoring="neg_root_mean_squared_error")
        imp = pd.DataFrame({"feature": X.columns, "importance": pi.importances_mean})
        method = f"permutation importance (SHAP unavailable: {type(e).__name__})"
        if out_png:
            top = imp.sort_values("importance").tail(15)
            plt.figure(figsize=(7, 5))
            plt.barh(top.feature, top.importance)
            plt.title("Permutation importance (SHAP not installed)")
            plt.tight_layout()
            plt.savefig(out_png, dpi=150)
            plt.close()
    return imp.sort_values("importance", ascending=False).reset_index(drop=True), method
