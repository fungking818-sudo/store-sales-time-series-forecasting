import time
import gc
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import xgboost as xgb
from src.features import WideFeatureStore
from src.cv import FOLDS, evaluate_oof, compute_rmsle
from src.ridge_model import fit_predict_vectorized_ridge

CAT_COLS = ['store_nbr', 'family_id', 'city_id', 'state_id', 'type_id', 'cluster', 'dow', 'd0_dow']


def apply_cats(df: pd.DataFrame, fs: WideFeatureStore):
    for c in CAT_COLS:
        if c in df.columns:
            df[c] = pd.Categorical(df[c], categories=fs.cat_categories[c])
    return df


def build_multi_horizon_train_lb(
    fs: WideFeatureStore,
    lookback_days: int,
    train_end: pd.Timestamp,
    horizons=range(1, 17),
    horizons_per_date: int = 2,
    drop_eq: bool = True,
    pruned: bool = True,
):
    start_ts = max(pd.Timestamp('2013-01-01') + pd.Timedelta(days=16), train_end - pd.Timedelta(days=lookback_days - 1))
    all_dates = pd.date_range(start_ts, train_end, freq='D')
    all_dates = all_dates[~((all_dates.month == 12) & (all_dates.day == 25))]

    H_list = list(horizons)
    n_h = len(H_list)
    h_to_dates = {h: [] for h in H_list}

    for i, d in enumerate(all_dates):
        for k in range(horizons_per_date):
            h = H_list[(i + k * max(1, n_h // max(1, horizons_per_date))) % n_h]
            if d - pd.Timedelta(days=h) >= pd.Timestamp('2013-01-01'):
                h_to_dates[h].append(d)

    Xs, ys, dates_list = [], [], []
    for h in H_list:
        ds = pd.DatetimeIndex(sorted(set(h_to_dates[h])))
        if len(ds) == 0:
            continue
        Xh, yh, mh = fs.build_horizon_dataset(
            h, ds, drop_pre_open=True, drop_closed_targets=True, drop_earthquake_targets=drop_eq, is_train=True, pruned=pruned
        )
        Xs.append(Xh)
        ys.append(yh)
        dates_list.append(mh['date'])
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), pd.concat(dates_list, ignore_index=True)


def build_fold_val(fs: WideFeatureStore, train_end: pd.Timestamp, horizons=range(1, 17), pruned: bool = True):
    Xs, ys, metas = [], [], []
    for h in horizons:
        td = pd.DatetimeIndex([train_end + pd.Timedelta(days=h)])
        Xh, yh, mh = fs.build_horizon_dataset(h, td, is_train=False, pruned=pruned)
        Xs.append(Xh)
        ys.append(yh)
        metas.append(mh)
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys), pd.concat(metas, ignore_index=True)


def test_ridge(fs: WideFeatureStore):
    for lb, hl, alpha, four in [
        (180, 60.0, 10.0, False),
        (365, 120.0, 10.0, True),
        (540, 150.0, 15.0, True),
    ]:
        rows = []
        for f_idx, f in enumerate(FOLDS, 1):
            p_mat, va_idx = fit_predict_vectorized_ridge(
                fs, f['train_end'], f['val_start'], f['val_end'],
                lookback_days=lb, halflife_days=hl, alpha=alpha, drop_eq=True, use_fourier=four
            )
            # Map back to (date, store_nbr, family)
            for d_i, ti in enumerate(va_idx):
                dt = fs.dates[ti]
                h = d_i + 1
                y_true = np.expm1(np.clip(fs.Y_raw[ti], 0.0, None))
                y_pred = np.expm1(np.clip(p_mat[d_i], 0.0, None))
                rows.append(pd.DataFrame({
                    'fold': f_idx,
                    'date': dt,
                    'horizon': h,
                    'store_nbr': fs.series_store_nbr,
                    'family': [fs.families[i] for i in fs.series_fam_id],
                    'sales': y_true,
                    'pred': y_pred,
                }))
        oof = pd.concat(rows, ignore_index=True)
        print(f"\n--- Hybrid-Ridge (lb={lb}, hl={hl}, alpha={alpha}, fourier={four}) ---")
        evaluate_oof(oof, 'pred', verbose=True)


def run_xgb_ablation(fs: WideFeatureStore, lookback_days: int, halflife: float | None, residual_target: bool, label: str, n_est: int = 450):
    t0 = time.time()
    oof_list = []
    for f_idx, f in enumerate(FOLDS, 1):
        train_end = f['train_end']
        X_tr, y_tr, d_tr = build_multi_horizon_train_lb(
            fs, lookback_days=lookback_days, train_end=train_end, horizons_per_date=2, drop_eq=True
        )
        X_va, y_va, meta_va = build_fold_val(fs, train_end)
        apply_cats(X_tr, fs)
        apply_cats(X_va, fs)

        if halflife is not None:
            days_ago = (train_end - d_tr).dt.days.to_numpy(dtype=np.float32)
            sw = np.exp(-np.log(2.0) * days_ago / halflife).astype(np.float32)
        else:
            sw = None

        tr_target = (y_tr - X_tr['base_level'].values) if residual_target else y_tr

        m_xgb = xgb.XGBRegressor(
            objective='reg:squarederror', eval_metric='rmse', learning_rate=0.04, max_depth=8,
            min_child_weight=50, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
            n_estimators=n_est, tree_method='hist', device='cuda', enable_categorical=True, random_state=42
        )
        m_xgb.fit(X_tr, tr_target, sample_weight=sw, verbose=False)
        px = m_xgb.predict(X_va)
        if residual_target:
            px = px + X_va['base_level'].values
        px = np.where(X_va['store_age_days'].values < 0, 0.0, px)

        mx = meta_va.copy()
        mx['fold'] = f_idx
        mx['pred'] = np.expm1(np.clip(px, 0.0, None))
        oof_list.append(mx)
        del X_tr, y_tr, d_tr, X_va, y_va, m_xgb
        gc.collect()

    oof = pd.concat(oof_list, ignore_index=True)
    print(f"\n=== {label} (fixed n_est={n_est}, {time.time()-t0:.1f}s) ===")
    res = evaluate_oof(oof, 'pred', verbose=True)
    return oof, res


if __name__ == '__main__':
    fs = WideFeatureStore('data')
    test_ridge(fs)
    run_xgb_ablation(fs, lookback_days=240, halflife=None, residual_target=False, label='XGB_lb240_direct', n_est=450)
    run_xgb_ablation(fs, lookback_days=450, halflife=240.0, residual_target=False, label='XGB_lb450_hl240_direct', n_est=450)
    run_xgb_ablation(fs, lookback_days=450, halflife=240.0, residual_target=True, label='XGB_lb450_hl240_residual', n_est=450)
