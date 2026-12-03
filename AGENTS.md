# AGENTS.md — Codex Workspace Instructions

## Project Goal
Solve Kaggle **Store Sales - Time Series Forecasting** (`store-sales-time-series-forecasting`, 54 stores × 33 product families, 16-day horizon `2017-08-16..2017-08-31`, metric **RMSLE**).
- **Target Score:** Leak-free **3-Fold Mean 2017 Out-of-Time CV RMSLE <= 0.3699 (`0.36xxx`)**.
- **Primary Deliverable:** Self-contained, fully executed Jupyter notebook `store_sales_forecasting.ipynb` (runtime `< 15 min`).
- **Submission Policy:** Do **NOT** export a local `submission.csv` file. Inside `store_sales_forecasting.ipynb`, gate `to_csv('submission.csv')` strictly on `IS_KAGGLE = os.path.exists('/kaggle/input/store-sales-time-series-forecasting')` while verifying `test_preds` (`shape == (28512,)`, 0 NaNs/infs/negatives) in memory locally.

## Environment & Hardware
- **OS / Shell:** Windows 11, PowerShell.
- **Python Interpreter (ALWAYS USE THIS):** `.venv\Scripts\python.exe` (Python 3.12.10, isolated venv).
  - Pre-installed: `numpy==2.2.6`, `pandas==2.3.3`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `catboost==1.2.10`, `matplotlib`, `seaborn`, `nbformat`, `nbclient`, `jupyter`, `ipykernel`.
  - GPU verified: **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`tree_method='hist', device='cuda'` for XGBoost; `task_type='GPU'` for CatBoost).
  - System RAM: **15.73 GB** (always use `float32` and `gc.collect()` after fold models).
- **Dataset (`./data/`):** All 7 official CSVs are already downloaded and verified (`train.csv` 3,000,888 rows, `test.csv` 28,512 rows, IDs `3000888..3029399`).

## Codebase Map
- `src/cv.py` — `FOLDS` (3 clean 2017 16-day folds + Fold 4 Aug 2016), `compute_rmsle`, `evaluate_oof`.
- `src/features.py` — `WideFeatureStore` (`1704 x 1782` matrix, causal `Y_deseas`, closed-day cleaning, Croston intermittency, Ecuador paydays, `holidays_events` transfer resolution, `payday_lift_150`, `promo_lift_180`, YoY seasonal jumps, `PRUNED_FEATURES`, `cat_categories`).
- `src/recursive.py` — `RecursiveDatasetBuilder` (1-step-ahead trainer + 16-day rollout `< 2s/fold`, slow structural features pinned at `t - 16`).
- `src/ridge_model.py` — `fit_predict_vectorized_ridge` (batched 1,782-series weighted Ridge solver, `< 1s/fold`).
- `src/ablation.py` — `build_multi_horizon_train_lb`, `build_fold_val`, `apply_cats`.
- `src/ensemble_v2.py` — LOFO-validated SLSQP ensemble optimizer (Global & Horizon-Banded) + dead-series zero check.
- `store_sales_forecasting_wip.ipynb` — Self-contained WIP notebook (AST-validated, heavy training disabled via `RUN_PIPELINE = False`).

## Hard Rules & Solved Pitfalls (DO NOT REPEAT)
1. **No `pyarrow` / `fastparquet`:** Always save OOF DataFrames with `.to_pickle(...)` / `pd.read_pickle(...)` (never `.to_parquet()`).
2. **CatBoost GPU speed:** Always set `max_ctr_complexity=1, one_hot_max_size=60` on GPU (`30s` instead of `>330s`).
3. **Fixed Categorical Dictionaries:** Always apply `pd.Categorical(df[c], categories=fs.cat_categories[c])` so Fold 4 (`store_nbr=52` unseen in train) never crashes XGBoost/LightGBM.
4. **Zero Leakage:**
   - Never use `eval_set=[(X_va, y_va)]` with `early_stopping` in final reported CV scores; use CV-calibrated fixed `n_estimators` / `iterations` / `epochs`.
   - Never use future sales (`> d0 = t - h`) or unpinned `transactions` (`> train_end`) during recursive rollout.
5. **Unbuffered Python Logs:** Always run scripts with `.venv\Scripts\python.exe -u -m ...` so progress prints immediately.
6. **Git Hygiene:** `.gitignore` excludes `.venv/`, `data/`, `catboost_info/`, `*.csv`, `*.pkl`. Never commit large binaries or `submission.csv`.

## Shared OOF Schema Contract
Every OOF file saved to `src/*.pkl` MUST have exact sorted keys and columns:
- Keys: `['fold', 'date', 'horizon', 'store_nbr', 'family']` (`fold` in `{1, 2, 3}`, `horizon` in `1..16`).
- Target: `'sales'` (actual `sales` in original scale, NOT `log1p`).
- Model columns: `'pred_<model_name>'` (predicted `sales >= 0` in original scale, NOT `log1p`).

## Standard Verification Commands
```powershell
# Check environment & GPU
.venv\Scripts\python.exe -c "import xgboost, catboost, lightgbm; print('OK')"

# Evaluate any OOF pickle with LOFO SLSQP
.venv\Scripts\python.exe -u -c "from src.ensemble_v2 import run_ensemble_analysis; run_ensemble_analysis('src/oof_phase1.pkl')"

# Execute final notebook end-to-end
.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 store_sales_forecasting.ipynb
```
