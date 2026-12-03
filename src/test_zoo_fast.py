import time
import gc
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from src.features import WideFeatureStore
from src.cv import FOLDS, evaluate_oof, compute_rmsle
from src.ablation import build_multi_horizon_train_lb, build_fold_val, apply_cats, CAT_COLS


def run_model_zoo(fs: WideFeatureStore, folds=(1, 2, 3)):
    results = {}
    for name in ['xgb_direct', 'xgb_resid', 'cb_resid', 'lgb_resid']:
        results[name] = []

    for f_idx in folds:
        f = FOLDS[f_idx - 1]
        train_end = f['train_end']
        print(f"\n========== FOLD {f_idx} (train_end={train_end.date()}) ==========", flush=True)

        # Build shared training set: lb=1000, hpd=2
        t0 = time.time()
        X_tr, y_tr, d_tr = build_multi_horizon_train_lb(
            fs, lookback_days=1000, train_end=train_end, horizons_per_date=2, drop_eq=True
        )
        X_va, y_va, meta_va = build_fold_val(fs, train_end)
        apply_cats(X_tr, fs)
        apply_cats(X_va, fs)

        days_ago = (train_end - d_tr).dt.days.to_numpy(dtype=np.float32)
        sw = np.exp(-np.log(2.0) * days_ago / 270.0).astype(np.float32)
        y_res_tr = y_tr - X_tr['base_level'].values
        print(f"Data built: X_tr={X_tr.shape} in {time.time()-t0:.1f}s", flush=True)

        # 1. XGB Direct (max_depth=9, colsample=0.65, n_est=700)
        t1 = time.time()
        m1 = xgb.XGBRegressor(
            objective='reg:squarederror', eval_metric='rmse', learning_rate=0.035, max_depth=9,
            min_child_weight=40, subsample=0.8, colsample_bytree=0.65, reg_alpha=1.5, reg_lambda=6.0,
            n_estimators=700, tree_method='hist', device='cuda', enable_categorical=True, random_state=42
        )
        m1.fit(X_tr, y_tr, sample_weight=sw, verbose=False)
        p1 = np.where(X_va['store_age_days'].values < 0, 0.0, m1.predict(X_va))
        df1 = meta_va.copy(); df1['fold'] = f_idx; df1['pred'] = np.expm1(np.clip(p1, 0.0, None))
        results['xgb_direct'].append(df1)
        print(f"  xgb_direct: {compute_rmsle(df1['sales'], df1['pred']):.5f} ({time.time()-t1:.1f}s)", flush=True)
        del m1; gc.collect()

        # 2. XGB Residual (max_depth=8, colsample=0.65, n_est=600)
        t2 = time.time()
        m2 = xgb.XGBRegressor(
            objective='reg:squarederror', eval_metric='rmse', learning_rate=0.035, max_depth=8,
            min_child_weight=50, subsample=0.8, colsample_bytree=0.65, reg_alpha=2.0, reg_lambda=8.0,
            n_estimators=600, tree_method='hist', device='cuda', enable_categorical=True, random_state=101
        )
        m2.fit(X_tr, y_res_tr, sample_weight=sw, verbose=False)
        p2 = m2.predict(X_va) + X_va['base_level'].values
        p2 = np.where(X_va['store_age_days'].values < 0, 0.0, p2)
        df2 = meta_va.copy(); df2['fold'] = f_idx; df2['pred'] = np.expm1(np.clip(p2, 0.0, None))
        results['xgb_resid'].append(df2)
        print(f"  xgb_resid : {compute_rmsle(df2['sales'], df2['pred']):.5f} ({time.time()-t2:.1f}s)", flush=True)
        del m2; gc.collect()

        # 3. LightGBM Residual (max_bin=127, num_leaves=95, lr=0.04, n_est=650)
        t3 = time.time()
        m3 = lgb.LGBMRegressor(
            objective='regression', metric='rmse', learning_rate=0.04, num_leaves=95,
            min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
            reg_alpha=1.5, reg_lambda=8.0, max_bin=127, n_estimators=650, n_jobs=-1,
            random_state=202, verbose=-1
        )
        m3.fit(X_tr, y_res_tr, sample_weight=sw)
        p3 = m3.predict(X_va) + X_va['base_level'].values
        p3 = np.where(X_va['store_age_days'].values < 0, 0.0, p3)
        df3 = meta_va.copy(); df3['fold'] = f_idx; df3['pred'] = np.expm1(np.clip(p3, 0.0, None))
        results['lgb_resid'].append(df3)
        print(f"  lgb_resid : {compute_rmsle(df3['sales'], df3['pred']):.5f} ({time.time()-t3:.1f}s)", flush=True)
        del m3; gc.collect()

        # 4. CatBoost GPU Residual (depth=7, iterations=1200)
        t4 = time.time()
        X_tr_cb = X_tr.copy()
        X_va_cb = X_va.copy()
        for c in CAT_COLS:
            X_tr_cb[c] = X_tr_cb[c].astype(np.int32)
            X_va_cb[c] = X_va_cb[c].astype(np.int32)
        m4 = cb.CatBoostRegressor(
            loss_function='RMSE', iterations=1200, learning_rate=0.05, depth=7,
            l2_leaf_reg=8.0, task_type='GPU', cat_features=CAT_COLS, random_seed=303, verbose=0
        )
        m4.fit(X_tr_cb, y_res_tr, sample_weight=sw)
        p4 = m4.predict(X_va_cb) + X_va['base_level'].values
        p4 = np.where(X_va['store_age_days'].values < 0, 0.0, p4)
        df4 = meta_va.copy(); df4['fold'] = f_idx; df4['pred'] = np.expm1(np.clip(p4, 0.0, None))
        results['cb_resid'].append(df4)
        print(f"  cb_resid  : {compute_rmsle(df4['sales'], df4['pred']):.5f} ({time.time()-t4:.1f}s)", flush=True)
        del X_tr_cb, X_va_cb, m4, X_tr, y_tr, d_tr, X_va, y_va; gc.collect()

    oofs = {}
    for k, v in results.items():
        oofs[k] = pd.concat(v, ignore_index=True)
        print(f"\n=== {k} ===")
        evaluate_oof(oofs[k], 'pred', verbose=True)

    # Save OOFs for ensemble optimization
    base = oofs['xgb_direct'][['fold', 'date', 'horizon', 'store_nbr', 'family', 'sales']].copy()
    for k in oofs:
        base[f'pred_{k}'] = oofs[k]['pred'].values
    base.to_parquet('src/oof_zoo.parquet', index=False)
    print("\nSaved src/oof_zoo.parquet!")


if __name__ == '__main__':
    fs = WideFeatureStore('data')
    run_model_zoo(fs, folds=(1, 2, 3))
