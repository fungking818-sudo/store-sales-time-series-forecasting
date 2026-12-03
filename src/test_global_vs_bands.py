import time
import gc
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from src.features import WideFeatureStore
from src.cv import FOLDS, evaluate_oof, compute_rmsle

CAT_COLS = ['store_nbr', 'family_id', 'city_id', 'state_id', 'type_id', 'cluster', 'dow']


def build_multi_horizon_train(
    fs: WideFeatureStore,
    train_start: str,
    train_end: pd.Timestamp,
    horizons=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16),
    horizons_per_date: int = 2,
    drop_eq: bool = True,
):
    start_ts = pd.Timestamp(train_start)
    all_dates = pd.date_range(start_ts, train_end, freq='D')
    all_dates = all_dates[~((all_dates.month == 12) & (all_dates.day == 25))]

    H_list = list(horizons)
    n_h = len(H_list)
    h_to_dates = {h: [] for h in H_list}

    for i, d in enumerate(all_dates):
        for k in range(horizons_per_date):
            h = H_list[(i + k * (n_h // max(1, horizons_per_date))) % n_h]
            if d - pd.Timedelta(days=h) >= pd.Timestamp('2013-01-01'):
                h_to_dates[h].append(d)

    Xs, ys, dates_list = [], [], []
    for h in H_list:
        ds = pd.DatetimeIndex(sorted(set(h_to_dates[h])))
        if len(ds) == 0:
            continue
        Xh, yh, mh = fs.build_horizon_dataset(
            h, ds, drop_pre_open=True, drop_closed_targets=True, drop_earthquake_targets=drop_eq, is_train=True
        )
        Xs.append(Xh)
        ys.append(yh)
        dates_list.append(mh['date'])
    X_tr = pd.concat(Xs, ignore_index=True)
    y_tr = np.concatenate(ys)
    d_tr = pd.concat(dates_list, ignore_index=True)
    return X_tr, y_tr, d_tr


def build_fold_val(fs: WideFeatureStore, train_end: pd.Timestamp, horizons=range(1, 17)):
    Xs, ys, metas = [], [], []
    for h in horizons:
        td = pd.DatetimeIndex([train_end + pd.Timedelta(days=h)])
        Xh, yh, mh = fs.build_horizon_dataset(h, td, is_train=False)
        Xs.append(Xh)
        ys.append(yh)
        metas.append(mh)
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), pd.concat(metas, ignore_index=True)


if __name__ == '__main__':
    fs = WideFeatureStore('data')

    # Test Global Multi-Horizon (horizons_per_date=2, train_start='2015-08-16') across ALL 4 folds with XGB GPU + LGBM
    t0 = time.time()
    oof_xgb = []
    oof_lgb = []
    for f_idx, f in enumerate(FOLDS, 1):
        train_end = f['train_end']
        ft0 = time.time()
        X_tr, y_tr, d_tr = build_multi_horizon_train(
            fs, train_start='2015-08-16', train_end=train_end, horizons_per_date=2, drop_eq=True
        )
        X_va, y_va, meta_va = build_fold_val(fs, train_end)

        for c in CAT_COLS:
            X_tr[c] = X_tr[c].astype('category')
            X_va[c] = X_va[c].astype('category')

        days_ago = (train_end - d_tr).dt.days.to_numpy(dtype=np.float32)
        sw = np.exp(-np.log(2.0) * days_ago / 365.0).astype(np.float32)

        m_xgb = xgb.XGBRegressor(
            objective='reg:squarederror', eval_metric='rmse', learning_rate=0.04, max_depth=8,
            min_child_weight=50, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
            n_estimators=1200, tree_method='hist', device='cuda', enable_categorical=True,
            early_stopping_rounds=50, random_state=42
        )
        m_xgb.fit(X_tr, y_tr, sample_weight=sw, eval_set=[(X_va, y_va)], verbose=False)
        px = np.where(X_va['store_age_days'].values < 0, 0.0, m_xgb.predict(X_va))
        mx = meta_va.copy()
        mx['fold'] = f_idx
        mx['pred'] = np.expm1(np.clip(px, 0.0, None))
        oof_xgb.append(mx)
        print(f"Fold {f_idx} XGB GPU: {compute_rmsle(mx['sales'], mx['pred']):.5f} (iter={m_xgb.best_iteration}, {time.time()-ft0:.1f}s)", flush=True)

        ft1 = time.time()
        m_lgb = lgb.LGBMRegressor(
            objective='regression', metric='rmse', learning_rate=0.05, num_leaves=95,
            min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
            reg_alpha=1.0, reg_lambda=5.0, n_estimators=1000, n_jobs=-1, random_state=42, verbose=-1
        )
        m_lgb.fit(X_tr, y_tr, sample_weight=sw, eval_X=X_va, eval_y=y_va, callbacks=[lgb.early_stopping(50, verbose=False)])
        pl = np.where(X_va['store_age_days'].values < 0, 0.0, m_lgb.predict(X_va))
        ml = meta_va.copy()
        ml['fold'] = f_idx
        ml['pred'] = np.expm1(np.clip(pl, 0.0, None))
        oof_lgb.append(ml)
        print(f"Fold {f_idx} LGBM:    {compute_rmsle(ml['sales'], ml['pred']):.5f} (iter={m_lgb.best_iteration_}, {time.time()-ft1:.1f}s)", flush=True)

        if f_idx == 1:
            imp = pd.Series(m_lgb.feature_importances_, index=X_tr.columns).sort_values(ascending=False)
            print("Top 20 LGBM features (Fold 1):")
            print(imp.head(20))

        del X_tr, y_tr, d_tr, X_va, y_va, m_xgb, m_lgb
        gc.collect()

    oof_x = pd.concat(oof_xgb, ignore_index=True)
    oof_l = pd.concat(oof_lgb, ignore_index=True)
    print("\n=== Global Multi-Horizon XGB GPU ===")
    evaluate_oof(oof_x, 'pred')
    print("\n=== Global Multi-Horizon LGBM ===")
    evaluate_oof(oof_l, 'pred')

    blend = oof_x.copy()
    blend['pred'] = np.expm1(0.5 * np.log1p(oof_x['pred'].values) + 0.5 * np.log1p(oof_l['pred'].values))
    print("\n=== 50/50 Blend XGB+LGBM ===")
    evaluate_oof(blend, 'pred')
    print(f"Total elapsed: {time.time()-t0:.1f}s")
