import gc
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from src.features import WideFeatureStore
from src.cv import FOLDS, evaluate_oof, compute_rmsle

CAT_COLS = ['store_nbr', 'family_id', 'city_id', 'state_id', 'type_id', 'cluster', 'dow']


def get_train_dates(fs: WideFeatureStore, train_start: str, train_end: pd.Timestamp, h: int):
    start_ts = max(pd.Timestamp(train_start), pd.Timestamp('2013-01-01') + pd.Timedelta(days=h))
    dates = pd.date_range(start_ts, train_end, freq='D')
    # Drop Dec 25 from target dates
    dates = dates[~((dates.month == 12) & (dates.day == 25))]
    return dates


def run_lgbm_direct16(
    fs: WideFeatureStore,
    train_start: str = '2016-05-16',
    drop_eq: bool = True,
    half_life_days: float | None = None,
    residual_mode: bool = False,
    params: dict | None = None,
    folds_to_run=(1, 2, 3, 4),
    label: str = 'LGBM-Direct16',
):
    t_start = time.time()
    if params is None:
        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'learning_rate': 0.05,
            'num_leaves': 63,
            'min_child_samples': 50,
            'subsample': 0.8,
            'subsample_freq': 1,
            'colsample_bytree': 0.8,
            'reg_alpha': 1.0,
            'reg_lambda': 5.0,
            'n_estimators': 1500,
            'n_jobs': -1,
            'random_state': 42,
            'verbose': -1,
        }

    oof_parts = []
    best_iters = []
    for f_idx in folds_to_run:
        f = FOLDS[f_idx - 1]
        train_end = f['train_end']
        fold_preds = []
        fold_t0 = time.time()

        for h in range(1, 17):
            td_train = get_train_dates(fs, train_start, train_end, h)
            X_tr, y_tr, meta_tr = fs.build_horizon_dataset(
                h, td_train, drop_pre_open=True, drop_closed_targets=True, drop_earthquake_targets=drop_eq, is_train=True
            )
            td_val = pd.DatetimeIndex([train_end + pd.Timedelta(days=h)])
            X_va, y_va, meta_va = fs.build_horizon_dataset(h, td_val, is_train=False)

            for c in CAT_COLS:
                X_tr[c] = X_tr[c].astype('category')
                X_va[c] = X_va[c].astype('category')

            if residual_mode:
                tr_target = y_tr - X_tr['anchor_pred'].values
                va_target = y_va - X_va['anchor_pred'].values
            else:
                tr_target = y_tr
                va_target = y_va

            sw = None
            if half_life_days is not None:
                days_ago = (train_end - meta_tr['date']).dt.days.to_numpy(dtype=np.float32)
                sw = np.exp(-np.log(2.0) * days_ago / half_life_days).astype(np.float32)

            model = lgb.LGBMRegressor(**params)
            model.fit(
                X_tr,
                tr_target,
                sample_weight=sw,
                eval_set=[(X_va, va_target)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            best_iters.append(model.best_iteration_)

            p_log = model.predict(X_va)
            if residual_mode:
                p_log = p_log + X_va['anchor_pred'].values
            # Enforce unopened store == 0 in Fold 4
            p_log = np.where(X_va['store_age_days'].values < 0, 0.0, p_log)

            meta_va['fold'] = f_idx
            meta_va['pred_log'] = np.clip(p_log, 0.0, None)
            meta_va['pred'] = np.expm1(meta_va['pred_log'])
            fold_preds.append(meta_va)

            del X_tr, y_tr, meta_tr, X_va, y_va, model
            gc.collect()

        fold_df = pd.concat(fold_parts_f := fold_preds, ignore_index=True)
        f_score = compute_rmsle(fold_df['sales'].values, fold_df['pred'].values)
        print(f"[{label}] Fold {f_idx} RMSLE = {f_score:.5f} ({time.time()-fold_t0:.1f}s)")
        oof_parts.append(fold_df)

    oof = pd.concat(oof_parts, ignore_index=True)
    print(f"\n=== {label} (total {time.time()-t_start:.1f}s, med_iter={int(np.median(best_iters))}) ===")
    res = evaluate_oof(oof, 'pred', verbose=True)
    return oof, res, best_iters


if __name__ == '__main__':
    fs = WideFeatureStore('data')

    # Phase A1: Fast baseline on Fold 1 & Fold 4 first? No, run all 4 folds cleanly for train_start='2016-05-16'
    oof_a1, res_a1, _ = run_lgbm_direct16(fs, train_start='2016-05-16', drop_eq=True, half_life_days=None, label='A1_2016-05-16_unif')

    # Phase A2: Longer history from 2015-08-16 with earthquake excluded and half_life=365
    oof_a2, res_a2, _ = run_lgbm_direct16(fs, train_start='2015-08-16', drop_eq=True, half_life_days=365.0, label='A2_2015-08-16_hl365')
