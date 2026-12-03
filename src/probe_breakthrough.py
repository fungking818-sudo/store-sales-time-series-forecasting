import time
import gc
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from src.features import WideFeatureStore
from src.cv import FOLDS, compute_rmsle
from src.recursive import RecursiveDatasetBuilder, REC_CAT_COLS
from src.ablation import build_multi_horizon_train_lb, build_fold_val, apply_cats

fs = WideFeatureStore('data')
rb = RecursiveDatasetBuilder(fs)
f = FOLDS[0]
train_end = f['train_end']  # 2017-07-30

# H1: Recursive XGB on full promo era (2014-04-01 -> ~1216 days), hl=540 vs uniform
for lb, hl, tag in [(1216, 540.0, 'rec_xgb_lb1216_hl540'), (1216, None, 'rec_xgb_lb1216_unif')]:
    t0 = time.time()
    Xr, yr, dr = rb.build_train(lookback_days=lb, train_end=train_end, drop_eq=True)
    days_ago = (train_end - dr).days.to_numpy(dtype=np.float32)
    sw = np.exp(-np.log(2.0) * days_ago / hl).astype(np.float32) if hl else None
    m = xgb.XGBRegressor(
        objective='reg:squarederror', eval_metric='rmse', learning_rate=0.04, max_depth=8,
        min_child_weight=50, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.5, reg_lambda=6.0,
        n_estimators=750, tree_method='hist', device='cuda', enable_categorical=True, random_state=42
    )
    m.fit(Xr, yr, sample_weight=sw, verbose=False)
    df_p = rb.rollout_16d([(m, 1.0, False, False)], train_end, list(Xr.columns))
    print(f"{tag}: Fold1={compute_rmsle(df_p['sales'], df_p['pred']):.5f} ({time.time()-t0:.1f}s)", flush=True)
    del Xr, yr, dr, m; gc.collect()

# H2: Family-Specialized Models on Recursive data (split 33 families into Dense vs Sparse/Seasonal)
t0 = time.time()
Xr, yr, dr = rb.build_train(lookback_days=1216, train_end=train_end, drop_eq=True)
cols = list(Xr.columns)
days_ago = (train_end - dr).days.to_numpy(dtype=np.float32)
sw = np.exp(-np.log(2.0) * days_ago / 450.0).astype(np.float32)

# Identify sparse / high-error families up to train_end (zero rate > 0.15 or SOS)
fam_zr = pd.Series(fs.origin['zero_rate_90'][fs.date_to_idx[train_end]]).groupby(fs.series_fam_id).mean()
sparse_fams = set(fam_zr[fam_zr > 0.12].index.tolist())
sparse_fams.add(fs.fam_to_id['SCHOOL AND OFFICE SUPPLIES'])
print(f"Sparse/seasonal family count: {len(sparse_fams)} -> {[fs.families[i] for i in sorted(sparse_fams)]}", flush=True)

is_sparse = Xr['family_id'].astype(int).isin(sparse_fams).to_numpy()
m_dense = xgb.XGBRegressor(
    objective='reg:squarederror', eval_metric='rmse', learning_rate=0.035, max_depth=8,
    min_child_weight=50, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.5, reg_lambda=6.0,
    n_estimators=750, tree_method='hist', device='cuda', enable_categorical=True, random_state=42
)
m_dense.fit(Xr[~is_sparse], yr[~is_sparse], sample_weight=sw[~is_sparse], verbose=False)

m_sparse = xgb.XGBRegressor(
    objective='reg:squarederror', eval_metric='rmse', learning_rate=0.03, max_depth=7,
    min_child_weight=40, subsample=0.8, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=8.0,
    n_estimators=700, tree_method='hist', device='cuda', enable_categorical=True, random_state=43
)
m_sparse.fit(Xr[is_sparse], yr[is_sparse], sample_weight=sw[is_sparse], verbose=False)

class SplitModel:
    def __init__(self, md, ms, sf):
        self.md, self.ms, self.sf = md, ms, sf
    def predict(self, X):
        sp = X['family_id'].astype(int).isin(self.sf).to_numpy()
        out = np.empty(len(X), dtype=np.float32)
        if (~sp).any(): out[~sp] = self.md.predict(X[~sp])
        if sp.any(): out[sp] = self.ms.predict(X[sp])
        return out

sm = SplitModel(m_dense, m_sparse, sparse_fams)
df_sp = rb.rollout_16d([(sm, 1.0, False, False)], train_end, cols)
print(f"Split(Dense/Sparse) Rec-XGB Fold1={compute_rmsle(df_sp['sales'], df_sp['pred']):.5f} ({time.time()-t0:.1f}s)", flush=True)
del Xr, yr, dr, m_dense, m_sparse; gc.collect()

# H3: Also test Direct XGB on lb=1216, hl=450, hpd=2 + blend with Split Rec-XGB!
t0 = time.time()
Xd, yd, dd = build_multi_horizon_train_lb(fs, lookback_days=1216, train_end=train_end, horizons_per_date=2, drop_eq=True, pruned=True)
Xva, yva, mva = build_fold_val(fs, train_end, pruned=True)
apply_cats(Xd, fs); apply_cats(Xva, fs)
sw_d = np.exp(-np.log(2.0) * (train_end - dd).dt.days.to_numpy(dtype=np.float32) / 450.0).astype(np.float32)
md_xgb = xgb.XGBRegressor(
    objective='reg:squarederror', eval_metric='rmse', learning_rate=0.035, max_depth=9,
    min_child_weight=45, subsample=0.8, colsample_bytree=0.65, reg_alpha=1.5, reg_lambda=6.0,
    n_estimators=750, tree_method='hist', device='cuda', enable_categorical=True, random_state=42
)
md_xgb.fit(Xd, yd, sample_weight=sw_d, verbose=False)
pd_val = np.clip(md_xgb.predict(Xva), 0.0, None)
mva['pred_dir'] = np.expm1(pd_val)
print(f"Dir-XGB lb1216_hl450 Fold1={compute_rmsle(mva['sales'], mva['pred_dir']):.5f} ({time.time()-t0:.1f}s)", flush=True)

mva = mva.merge(df_sp[['date', 'store_nbr', 'family', 'pred']].rename(columns={'pred': 'pred_rec'}), on=['date', 'store_nbr', 'family'])
for w in [0.0, 0.3, 0.5, 0.7, 1.0]:
    pb = np.expm1(w * np.log1p(mva['pred_rec'].values) + (1 - w) * np.log1p(mva['pred_dir'].values))
    print(f"  Blend w_rec={w:.1f}: Fold1={compute_rmsle(mva['sales'], pb):.5f}", flush=True)
