import time
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
import catboost as cb
from src.features import WideFeatureStore
from src.cv import FOLDS, compute_rmsle

fs = WideFeatureStore('data')
f = FOLDS[0]
train_end = f['train_end']
td_train = pd.date_range('2016-05-16', train_end, freq='D')
td_train = td_train[~((td_train.month == 12) & (td_train.day == 25))]

t0 = time.time()
X_tr, y_tr, _ = fs.build_horizon_dataset(
    1, td_train, drop_pre_open=True, drop_closed_targets=True, drop_earthquake_targets=True, is_train=True
)
X_va, y_va, meta_va = fs.build_horizon_dataset(1, pd.DatetimeIndex([train_end + pd.Timedelta(days=1)]), is_train=False)
print(f'Build h=1 data: {X_tr.shape} in {time.time()-t0:.2f}s', flush=True)

CAT_COLS = ['store_nbr', 'family_id', 'city_id', 'state_id', 'type_id', 'cluster', 'dow']
for c in CAT_COLS:
    X_tr[c] = X_tr[c].astype('category')
    X_va[c] = X_va[c].astype('category')

t0 = time.time()
m_lgb = lgb.LGBMRegressor(
    objective='regression', metric='rmse', learning_rate=0.06, num_leaves=63,
    min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
    reg_alpha=1.0, reg_lambda=5.0, n_estimators=600, n_jobs=-1, random_state=42, verbose=-1
)
m_lgb.fit(X_tr, y_tr, eval_X=X_va, eval_y=y_va, callbacks=[lgb.early_stopping(50, verbose=False)])
p = np.expm1(np.clip(m_lgb.predict(X_va), 0, None))
print(f"LGBM h=1: time={time.time()-t0:.2f}s, best_iter={m_lgb.best_iteration_}, rmsle={compute_rmsle(meta_va['sales'], p):.5f}", flush=True)

t0 = time.time()
m_xgb = xgb.XGBRegressor(
    objective='reg:squarederror', eval_metric='rmse', learning_rate=0.05, max_depth=8,
    min_child_weight=50, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
    n_estimators=800, tree_method='hist', device='cuda', enable_categorical=True,
    early_stopping_rounds=50, random_state=42
)
m_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
p = np.expm1(np.clip(m_xgb.predict(X_va), 0, None))
print(f"XGB GPU h=1: time={time.time()-t0:.2f}s, best_iter={m_xgb.best_iteration}, rmsle={compute_rmsle(meta_va['sales'], p):.5f}", flush=True)

for c in CAT_COLS:
    X_tr[c] = X_tr[c].astype(np.int32)
    X_va[c] = X_va[c].astype(np.int32)
t0 = time.time()
m_cb = cb.CatBoostRegressor(
    loss_function='RMSE', iterations=1200, learning_rate=0.06, depth=7, l2_leaf_reg=5.0,
    task_type='GPU', cat_features=CAT_COLS, early_stopping_rounds=50, random_seed=42, verbose=0
)
m_cb.fit(X_tr, y_tr, eval_set=(X_va, y_va))
p = np.expm1(np.clip(m_cb.predict(X_va), 0, None))
print(f"CB GPU h=1: time={time.time()-t0:.2f}s, best_iter={m_cb.get_best_iteration()}, rmsle={compute_rmsle(meta_va['sales'], p):.5f}", flush=True)
