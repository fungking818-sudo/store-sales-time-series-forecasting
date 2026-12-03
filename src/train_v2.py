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
from src.recursive import RecursiveDatasetBuilder, REC_CAT_COLS
from src.ridge_model import fit_predict_vectorized_ridge


def run_v2_zoo(folds=(1, 2, 3)):
    t_all = time.time()
    fs = WideFeatureStore('data')
    rec_builder = RecursiveDatasetBuilder(fs)
    print(f"WideFeatureStore + RecursiveBuilder ready in {time.time()-t_all:.1f}s", flush=True)

    model_names = [
        'rec_xgb', 'rec_lgb', 'rec_cb', 'rec_blend',
        'dir_xgb', 'dir_xgb_resid', 'dir_cb', 'hybrid_ridge'
    ]
    oofs = {m: [] for m in model_names}

    for f_idx in folds:
        f = FOLDS[f_idx - 1]
        train_end = f['train_end']
        ft0 = time.time()
        print(f"\n================ FOLD {f_idx} (train_end={train_end.date()}) ================", flush=True)

        # ---- PART A: RECURSIVE 1-STEP-AHEAD MODELS ----
        t0 = time.time()
        Xr_tr, yr_tr, dr_tr = rec_builder.build_train(lookback_days=950, train_end=train_end, drop_eq=True)
        train_cols = list(Xr_tr.columns)
        days_ago_r = (train_end - dr_tr).days.to_numpy(dtype=np.float32)
        sw_r = np.exp(-np.log(2.0) * days_ago_r / 270.0).astype(np.float32)
        print(f"[Rec Data] shape={Xr_tr.shape} in {time.time()-t0:.1f}s", flush=True)

        # 1. Rec-XGB-GPU
        t1 = time.time()
        m_rxgb = xgb.XGBRegressor(
            objective='reg:squarederror', eval_metric='rmse', learning_rate=0.04, max_depth=8,
            min_child_weight=50, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.5, reg_lambda=6.0,
            n_estimators=650, tree_method='hist', device='cuda', enable_categorical=True, random_state=42
        )
        m_rxgb.fit(Xr_tr, yr_tr, sample_weight=sw_r, verbose=False)
        df_rxgb = rec_builder.rollout_16d([(m_rxgb, 1.0, False, False)], train_end, train_cols)
        df_rxgb['fold'] = f_idx
        oofs['rec_xgb'].append(df_rxgb)
        print(f"  rec_xgb  : {compute_rmsle(df_rxgb['sales'], df_rxgb['pred']):.5f} ({time.time()-t1:.1f}s)", flush=True)

        # 2. Rec-LGBM
        t2 = time.time()
        m_rlgb = lgb.LGBMRegressor(
            objective='regression', metric='rmse', learning_rate=0.04, num_leaves=95,
            min_child_samples=60, subsample=0.8, subsample_freq=1, colsample_bytree=0.65,
            reg_alpha=1.5, reg_lambda=6.0, max_bin=127, n_estimators=700, n_jobs=-1,
            random_state=101, verbose=-1
        )
        m_rlgb.fit(Xr_tr, yr_tr, sample_weight=sw_r)
        df_rlgb = rec_builder.rollout_16d([(m_rlgb, 1.0, False, False)], train_end, train_cols)
        df_rlgb['fold'] = f_idx
        oofs['rec_lgb'].append(df_rlgb)
        print(f"  rec_lgb  : {compute_rmsle(df_rlgb['sales'], df_rlgb['pred']):.5f} ({time.time()-t2:.1f}s)", flush=True)

        # 3. Rec-CatBoost-GPU
        t3 = time.time()
        Xr_cb = Xr_tr.copy()
        for c in REC_CAT_COLS:
            Xr_cb[c] = Xr_cb[c].astype(np.int32)
        m_rcb = cb.CatBoostRegressor(
            loss_function='RMSE', iterations=750, learning_rate=0.07, depth=7,
            l2_leaf_reg=6.0, max_ctr_complexity=1, one_hot_max_size=60,
            task_type='GPU', cat_features=REC_CAT_COLS, random_seed=202, verbose=0
        )
        m_rcb.fit(Xr_cb, yr_tr, sample_weight=sw_r)
        df_rcb = rec_builder.rollout_16d([(m_rcb, 1.0, True, False)], train_end, train_cols)
        df_rcb['fold'] = f_idx
        oofs['rec_cb'].append(df_rcb)
        print(f"  rec_cb   : {compute_rmsle(df_rcb['sales'], df_rcb['pred']):.5f} ({time.time()-t3:.1f}s)", flush=True)

        # 4. Joint Blended Rollout (reduces multi-step error accumulation!)
        df_rblend = rec_builder.rollout_16d(
            [(m_rxgb, 0.40, False, False), (m_rlgb, 0.35, False, False), (m_rcb, 0.25, True, False)],
            train_end, train_cols
        )
        df_rblend['fold'] = f_idx
        oofs['rec_blend'].append(df_rblend)
        print(f"  rec_blend: {compute_rmsle(df_rblend['sales'], df_rblend['pred']):.5f}", flush=True)

        del Xr_tr, yr_tr, dr_tr, Xr_cb, m_rxgb, m_rlgb, m_rcb
        gc.collect()

        # ---- PART B: DIRECT MULTI-HORIZON MODELS (PRUNED FEATURES) ----
        t4 = time.time()
        Xd_tr, yd_tr, dd_tr = build_multi_horizon_train_lb(
            fs, lookback_days=950, train_end=train_end, horizons_per_date=2, drop_eq=True, pruned=True
        )
        Xd_va, yd_va, meta_va = build_fold_val(fs, train_end, pruned=True)
        apply_cats(Xd_tr, fs)
        apply_cats(Xd_va, fs)
        days_ago_d = (train_end - dd_tr).dt.days.to_numpy(dtype=np.float32)
        sw_d = np.exp(-np.log(2.0) * days_ago_d / 270.0).astype(np.float32)
        yd_res_tr = yd_tr - Xd_tr['deseas_base'].values
        print(f"[Dir Data] shape={Xd_tr.shape} in {time.time()-t4:.1f}s", flush=True)

        # 5. Dir-XGB-GPU
        t5 = time.time()
        m_dxgb = xgb.XGBRegressor(
            objective='reg:squarederror', eval_metric='rmse', learning_rate=0.035, max_depth=9,
            min_child_weight=45, subsample=0.8, colsample_bytree=0.65, reg_alpha=1.5, reg_lambda=6.0,
            n_estimators=700, tree_method='hist', device='cuda', enable_categorical=True, random_state=42
        )
        m_dxgb.fit(Xd_tr, yd_tr, sample_weight=sw_d, verbose=False)
        p_dxgb = np.where(Xd_va['store_age_days'].values < 0, 0.0, m_dxgb.predict(Xd_va))
        df_dxgb = meta_va.copy(); df_dxgb['fold'] = f_idx; df_dxgb['pred'] = np.expm1(np.clip(p_dxgb, 0.0, None))
        oofs['dir_xgb'].append(df_dxgb)
        print(f"  dir_xgb      : {compute_rmsle(df_dxgb['sales'], df_dxgb['pred']):.5f} ({time.time()-t5:.1f}s)", flush=True)
        del m_dxgb; gc.collect()

        # 6. Dir-XGB-Resid-GPU (target = y - deseas_base)
        t6 = time.time()
        m_dxr = xgb.XGBRegressor(
            objective='reg:squarederror', eval_metric='rmse', learning_rate=0.035, max_depth=8,
            min_child_weight=50, subsample=0.8, colsample_bytree=0.65, reg_alpha=2.0, reg_lambda=8.0,
            n_estimators=600, tree_method='hist', device='cuda', enable_categorical=True, random_state=101
        )
        m_dxr.fit(Xd_tr, yd_res_tr, sample_weight=sw_d, verbose=False)
        p_dxr = m_dxr.predict(Xd_va) + Xd_va['deseas_base'].values
        p_dxr = np.where(Xd_va['store_age_days'].values < 0, 0.0, p_dxr)
        df_dxr = meta_va.copy(); df_dxr['fold'] = f_idx; df_dxr['pred'] = np.expm1(np.clip(p_dxr, 0.0, None))
        oofs['dir_xgb_resid'].append(df_dxr)
        print(f"  dir_xgb_resid: {compute_rmsle(df_dxr['sales'], df_dxr['pred']):.5f} ({time.time()-t6:.1f}s)", flush=True)
        del m_dxr; gc.collect()

        # 7. Dir-CatBoost-GPU
        t7 = time.time()
        Xd_tr_cb = Xd_tr.copy()
        Xd_va_cb = Xd_va.copy()
        dir_cats = [c for c in CAT_COLS if c in Xd_tr.columns]
        for c in dir_cats:
            Xd_tr_cb[c] = Xd_tr_cb[c].astype(np.int32)
            Xd_va_cb[c] = Xd_va_cb[c].astype(np.int32)
        m_dcb = cb.CatBoostRegressor(
            loss_function='RMSE', iterations=750, learning_rate=0.07, depth=7,
            l2_leaf_reg=6.0, max_ctr_complexity=1, one_hot_max_size=60,
            task_type='GPU', cat_features=dir_cats, random_seed=303, verbose=0
        )
        m_dcb.fit(Xd_tr_cb, yd_tr, sample_weight=sw_d)
        p_dcb = np.where(Xd_va['store_age_days'].values < 0, 0.0, m_dcb.predict(Xd_va_cb))
        df_dcb = meta_va.copy(); df_dcb['fold'] = f_idx; df_dcb['pred'] = np.expm1(np.clip(p_dcb, 0.0, None))
        oofs['dir_cb'].append(df_dcb)
        print(f"  dir_cb       : {compute_rmsle(df_dcb['sales'], df_dcb['pred']):.5f} ({time.time()-t7:.1f}s)", flush=True)
        del Xd_tr, yd_tr, dd_tr, Xd_va, yd_va, Xd_tr_cb, Xd_va_cb, m_dcb; gc.collect()

        # 8. Hybrid-Ridge
        p_mat, va_idx = fit_predict_vectorized_ridge(
            fs, f['train_end'], f['val_start'], f['val_end'],
            lookback_days=540, halflife_days=150.0, alpha=15.0, drop_eq=True, use_fourier=True
        )
        ridge_rows = []
        for d_i, ti in enumerate(va_idx):
            ridge_rows.append(pd.DataFrame({
                'fold': f_idx,
                'date': fs.dates[ti],
                'horizon': d_i + 1,
                'store_nbr': fs.series_store_nbr,
                'family': [fs.families[i] for i in fs.series_fam_id],
                'sales': np.expm1(np.clip(fs.Y_raw[ti], 0.0, None)),
                'pred': np.expm1(np.clip(p_mat[d_i], 0.0, None)),
            }))
        df_ridge = pd.concat(ridge_rows, ignore_index=True)
        oofs['hybrid_ridge'].append(df_ridge)
        print(f"  hybrid_ridge : {compute_rmsle(df_ridge['sales'], df_ridge['pred']):.5f}", flush=True)
        print(f"Fold {f_idx} total time: {time.time()-ft0:.1f}s", flush=True)

    # Align and save all OOFs
    key_cols = ['fold', 'date', 'horizon', 'store_nbr', 'family']
    base = oofs['dir_xgb'][0][key_cols + ['sales']].copy()
    base = pd.concat([d[key_cols + ['sales']] for d in oofs['dir_xgb']], ignore_index=True).sort_values(key_cols).reset_index(drop=True)

    for m in model_names:
        dfm = pd.concat(oofs[m], ignore_index=True).sort_values(key_cols).reset_index(drop=True)
        print(f"\n=== {m} ===")
        evaluate_oof(dfm, 'pred', verbose=True)
        base[f'pred_{m}'] = dfm['pred'].values

    base.to_parquet('src/oof_v2.parquet', index=False)
    print(f"\nSaved src/oof_v2.parquet! Total elapsed: {time.time()-t_all:.1f}s")


if __name__ == '__main__':
    run_v2_zoo(folds=(1, 2, 3))
