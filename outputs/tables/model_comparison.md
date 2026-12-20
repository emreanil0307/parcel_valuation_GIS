| model | cv_r2 | cv_rmse | cv_mae | r2_fold_mean | r2_fold_std | trials | random_cv_r2 (leaky, best only) |
|---|---|---|---|---|---|---|---|
| LightGBM | 0.643 | 2879.304 | 1612.020 | 0.616 | 0.158 | 12 | 0.593 |
| XGBoost | 0.619 | 2974.024 | 1614.446 | 0.600 | 0.173 | 12 | nan |
| RandomForest | 0.614 | 2993.148 | 1603.578 | 0.589 | 0.152 | 12 | nan |
| Ridge (baseline) | 0.505 | 3390.090 | 1822.263 | 0.430 | 0.331 | 1 | nan |