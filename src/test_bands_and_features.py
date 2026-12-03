import time
import gc
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import xgboost as xgb
from src.features import WideFeatureStore
from src.cv import FOLDS, evaluate_oof, compute_rmsle
from src.ablation import build_multi_horizon_train_lb, build_fold_val, apply_cats


def run_xgb_global_vs_bands(fs: WideFeatureStore, residual_target: bool = False):
    oof_global = []
    oof_bands = []
    bands = [(1, 2, 3, 4, 5, 6, 7), (8, 9, 10, 11, 12, 13, 14), (15, 16)]

    for f_idx in [1, 2, 3]:
        f = FOLDS[f_idx - 1]
        train_end = f['train_end']

        # 1. Global with new features (lb=900, hl=240, hpd=2)
        t0 = time.time()
        X_tr, y_tr, d_tr = build_multi_horizon_train_lb(
            fs, lookback_days=900, train_end=train_end, horizons_per_date=2, drop_eq=True
        )
        X_va, y_va, meta_va = build_fold_val(fs, train_end)
        apply_cats(X_tr, fs)
        apply_cats(X_va, fs)

        days_ago = (train_end - d_tr).dt.days.to_numpy(dtype=np.float32)
        sw = np.exp(-np.log(2.0) * days_ago / 240.0).astype(np.float32)
        tr_t = (y_tr - X_tr['base_level'].values) if residual_target else y_tr

        m = xgb.XGBRegressor(
            objective='reg:squarederror', eval_metric='rmse', learning_rate=0.04, max_depth=9,
            min_child_weight=40, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
            n_estimators=650, tree_method='hist', device='cuda', enable_categorical=True, random_state=42
        )
        m.fit(X_tr, tr_t, sample_weight=sw, verbose=False)
        px = m.predict(X_va)
        if residual_target:
            px = px + X_va['base_level'].values
        mg = meta_va.copy()
        mg['fold'] = f_idx
        mg['pred'] = np.expm1(np.clip(px, 0.0, None))
        oof_global.append(mg)
        print(f"[Global resid={residual_target}] Fold {f_idx}: {compute_rmsle(mg['sales'], mg['pred']):.5f} ({time.time()-t0:.1f}s)", flush=True)
        del X_tr, y_tr, d_tr, X_va, y_va, m
        gc.collect()

        # 2. 3 Weekly-Aligned Horizon Bands (lb=900, hl=240, hpd=1 within each band)
        t1 = time.time()
        band_parts = []
        for b_idx, bh in enumerate(bands):
            Xb_tr, yb_tr, db_tr = build_multi_horizon_train_lb(
                fs, lookback_days=900, train_end=train_end, horizons=bh, horizons_per_date=1, drop_eq=True
            )
            Xb_va, yb_va, mb_va = build_fold_val(fs, train_end, horizons=bh)
            apply_cats(Xb_tr, fs)
            apply_cats(Xb_va, fs)

            days_ago_b = (train_end - db_tr).dt.days.to_numpy(dtype=np.float32)
            sw_b = np.exp(-np.log(2.0) * days_ago_b / 240.0).astype(np.float32)
            tr_tb = (yb_tr - Xb_tr['base_level'].values) if residual_target else yb_tr

            mb = xgb.XGBRegressor(
                objective='reg:squarederror', eval_metric='rmse', learning_rate=0.04, max_depth=9,
                min_child_weight=40, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
                n_estimators=550, tree_method='hist', device='cuda', enable_categorical=True, random_state=42 + b_idx
            )
            mb.fit(Xb_tr, tr_tb, sample_weight=sw_b, verbose=False)
            pb = mb.predict(Xb_va)
            if residual_target:
                pb = pb + Xb_va['base_level'].values
            mb_va['fold'] = f_idx
            mb_va['pred'] = np.expm1(np.clip(pb, 0.0, None))
            band_parts.append(mb_va)
            del Xb_tr, yb_tr, db_tr, Xb_va, yb_va, mb
            gc.collect()

        mb_all = pd.concat(band_parts, ignore_index=True)
        oof_bands.append(mb_all)
        print(f"[3-Bands resid={residual_target}] Fold {f_idx}: {compute_rmsle(mb_all['sales'], mb_all['pred']):.5f} ({time.time()-t1:.1f}s)", flush=True)

    og = pd.concat(oof_global, ignore_index=True)
    ob = pd.concat(oof_bands, ignore_index=True)
    print("\n=== Global New-Features Summary ===")
    evaluate_oof(og, 'pred')
    print("\n=== 3-Band New-Features Summary ===")
    evaluate_oof(ob, 'pred')

    blend = og.sort_values(['fold', 'date', 'store_nbr', 'family']).reset_index(drop=True)
    ob_s = ob.sort_values(['fold', 'date', 'store_nbr', 'family']).reset_index(drop=True)
    blend['pred'] = np.expm1(0.5 * np.log1p(blend['pred']) + 0.5 * np.log1p(ob_s['pred']))
    print("\n=== 50/50 Blend Global + 3-Band ===")
    evaluate_oof(blend, 'pred')


if __name__ == '__main__':
    fs = WideFeatureStore('data')
    run_xgb_global_vs_bands(fs, residual_target=False)
