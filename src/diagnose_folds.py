import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import xgboost as xgb
from src.features import WideFeatureStore
from src.cv import FOLDS, compute_rmsle
from src.ablation import build_multi_horizon_train_lb, build_fold_val, apply_cats

fs = WideFeatureStore('data')

# Test lb=900, hl=240, horizons_per_date=3, max_depth=9, n_est=650
oof_list = []
for f_idx, f in enumerate(FOLDS, 1):
    train_end = f['train_end']
    t0 = time.time()
    X_tr, y_tr, d_tr = build_multi_horizon_train_lb(
        fs, lookback_days=900, train_end=train_end, horizons_per_date=2, drop_eq=True
    )
    X_va, y_va, meta_va = build_fold_val(fs, train_end)
    apply_cats(X_tr, fs)
    apply_cats(X_va, fs)

    days_ago = (train_end - d_tr).dt.days.to_numpy(dtype=np.float32)
    sw = np.exp(-np.log(2.0) * days_ago / 240.0).astype(np.float32)

    m_xgb = xgb.XGBRegressor(
        objective='reg:squarederror', eval_metric='rmse', learning_rate=0.04, max_depth=9,
        min_child_weight=40, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
        n_estimators=650, tree_method='hist', device='cuda', enable_categorical=True, random_state=42
    )
    m_xgb.fit(X_tr, y_tr, sample_weight=sw, verbose=False)
    px = np.where(X_va['store_age_days'].values < 0, 0.0, m_xgb.predict(X_va))
    mx = meta_va.copy()
    mx['fold'] = f_idx
    mx['pred'] = np.expm1(np.clip(px, 0.0, None))
    oof_list.append(mx)
    print(f"Fold {f_idx} RMSLE={compute_rmsle(mx['sales'], mx['pred']):.5f} (rows={len(X_tr)}, {time.time()-t0:.1f}s)", flush=True)

oof = pd.concat(oof_list, ignore_index=True)
oof['sq_err'] = (np.log1p(oof['pred']) - np.log1p(oof['sales'])) ** 2

for f_idx in [1, 2, 3, 4]:
    sub = oof[oof['fold'] == f_idx]
    print(f"\n--- Fold {f_idx} Top 6 Worst Families (overall={np.sqrt(sub['sq_err'].mean()):.5f}) ---")
    fe = np.sqrt(sub.groupby('family')['sq_err'].mean()).sort_values(ascending=False)
    print(fe.head(6))
    de = np.sqrt(sub.groupby('date')['sq_err'].mean())
    print("Worst 4 dates:", de.sort_values(ascending=False).head(4).to_dict())
    if f_idx == 4:
        # Also print Fold 4 excluding closed store-days (sales_store_sum > 0)
        ss = sub.groupby(['date', 'store_nbr'])['sales'].transform('sum')
        print(f"Fold 4 open-store-days only RMSLE: {np.sqrt(sub[ss > 0]['sq_err'].mean()):.5f}")
