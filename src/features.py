import numpy as np
import pandas as pd

PRUNED_FEATURES = [
    # Static & context
    'store_nbr', 'family_id', 'city_id', 'state_id', 'type_id', 'cluster',
    'horizon', 'store_age_days', 'fam_active_days', 'd0_dow', 'd0_is_payday',
    # Deseasonalized origin features
    'deseas_d0_lag0', 'deseas_mean_3', 'deseas_mean_7', 'deseas_mean_14',
    'deseas_ewm_3', 'deseas_ewm_7', 'deseas_ewm_14', 'deseas_ewm_28',
    'deseas_trend_3_14', 'deseas_trend_7_28', 'deseas_fam_mean_7', 'deseas_store_mean_7',
    # Key raw origin lags & rolling stats
    'y_d0_lag0', 'y_d0_lag1', 'mean_7', 'mean_14', 'mean_28', 'mean_60', 'mean_140',
    'median_7', 'median_28', 'std_7', 'std_28', 'min_7', 'max_7',
    'ewm_7', 'ewm_14', 'ewm_28', 'trend_7_28', 'accel_3_7',
    # Same-DOW history
    'dow_lag1', 'dow_lag2', 'dow_lag3', 'dow_lag4',
    'dow_mean_2w', 'dow_mean_4w', 'dow_mean_8w', 'dow_mean_12w', 'dow_mean_20w',
    'dow_median_4w', 'dow_median_8w', 'dow_std_8w', 'dow_ewm_4w', 'dow_effect_8w',
    # Intermittency / Croston
    'zero_rate_14', 'zero_rate_28', 'zero_rate_60', 'zero_rate_90',
    'days_since_last_sale', 'nz_mean_28', 'croston_pred_28', 'croston_pred_60',
    'dow_nz_rate_8w', 'dow_croston_8w',
    # Hierarchical & transactions
    'fam_mean_7', 'fam_mean_28', 'fam_accel_3_14', 'fam_dow_mean_8w', 'rel_fam_28',
    'store_mean_7', 'store_mean_28', 'store_dow_mean_4w',
    'cf_mean_28', 'cf_dow_mean_4w', 'trans_mean_7', 'trans_mean_28', 'trans_dow_mean_4w',
    # Causal conditional effects
    'payday_lift_150', 'promo_lift_180',
    # Target calendar, paydays, holidays, oil
    'dow', 'dom', 'doy', 'month', 'is_weekend', 'is_month_start', 'is_month_end',
    'is_payday', 'days_since_payday', 'days_to_payday', 'is_post_payday_1_3',
    'sin_doy', 'cos_doy', 'oil', 'oil_diff_28',
    'is_work_day', 'is_nat_hol', 'is_nat_add_bridge', 'is_nat_event',
    'is_hol_any', 'hol_lag1', 'hol_lead1', 'days_to_nat_hol',
    # Target promotions
    'promo_raw', 'promo_log', 'promo_is_zero', 'promo_lag_1', 'promo_lag_7', 'promo_lead_1',
    'promo_roll7_mean', 'promo_roll28_mean', 'promo_diff_roll28', 'promo_spike_ratio',
    'promo_store_sum_log', 'promo_fam_mean_log', 'promo_fam_diff_28', 'promo_x_mean28',
    # Monthly payday lags & YoY
    'y_t_lag28', 'y_t_lag30', 'y_t_lag31',
    'yoy_364', 'yoy_365', 'yoy_roll7_364', 'yoy_sf_seasonal_jump',
    'yoy_fam_roll7_364', 'yoy_fam_seasonal_jump', 'yoy_projected_level', 'yoy_2yr_avg',
    # Analytical bases
    'deseas_base', 'anchor_pred', 'base_level',
]


def _rolling_mean_2d(arr: np.ndarray, window: int, min_periods: int = 1) -> np.ndarray:
    """Causal rolling mean along axis=0 ignoring NaNs (up to and including row i)."""
    df = pd.DataFrame(arr)
    res = df.rolling(window=window, min_periods=min_periods).mean()
    return res.to_numpy(dtype=np.float32)


def _rolling_median_2d(arr: np.ndarray, window: int, min_periods: int = 1) -> np.ndarray:
    df = pd.DataFrame(arr)
    res = df.rolling(window=window, min_periods=min_periods).median()
    return res.to_numpy(dtype=np.float32)


def _rolling_std_2d(arr: np.ndarray, window: int, min_periods: int = 2) -> np.ndarray:
    df = pd.DataFrame(arr)
    res = df.rolling(window=window, min_periods=min_periods).std()
    return res.to_numpy(dtype=np.float32)


def _rolling_min_2d(arr: np.ndarray, window: int, min_periods: int = 1) -> np.ndarray:
    df = pd.DataFrame(arr)
    res = df.rolling(window=window, min_periods=min_periods).min()
    return res.to_numpy(dtype=np.float32)


def _rolling_max_2d(arr: np.ndarray, window: int, min_periods: int = 1) -> np.ndarray:
    df = pd.DataFrame(arr)
    res = df.rolling(window=window, min_periods=min_periods).max()
    return res.to_numpy(dtype=np.float32)


def _ewm_2d(arr: np.ndarray, halflife: float) -> np.ndarray:
    df = pd.DataFrame(arr)
    res = df.ewm(halflife=halflife, ignore_na=True, min_periods=1).mean()
    return res.to_numpy(dtype=np.float32)


def _same_dow_rolling(arr: np.ndarray, n_weeks: int, func: str = 'mean', min_periods: int = 1) -> np.ndarray:
    """
    For each row i, computes statistic over [i, i-7, i-14, ..., i-7*(n_weeks-1)]
    strictly along the same day-of-week stride (step=7).
    """
    n_dates, n_cols = arr.shape
    out = np.full((n_dates, n_cols), np.nan, dtype=np.float32)
    for dow in range(7):
        idx = np.arange(dow, n_dates, 7)
        sub = pd.DataFrame(arr[idx])
        if func == 'mean':
            val = sub.rolling(window=n_weeks, min_periods=min_periods).mean().to_numpy(dtype=np.float32)
        elif func == 'median':
            val = sub.rolling(window=n_weeks, min_periods=min_periods).median().to_numpy(dtype=np.float32)
        elif func == 'std':
            val = sub.rolling(window=n_weeks, min_periods=max(2, min_periods)).std().to_numpy(dtype=np.float32)
        elif func == 'ewm':
            # here n_weeks acts as halflife in weeks
            val = sub.ewm(halflife=n_weeks, ignore_na=True, min_periods=1).mean().to_numpy(dtype=np.float32)
        else:
            raise ValueError(f"Unknown func={func}")
        out[idx] = val
    return out


def _shift_2d(arr: np.ndarray, k: int, fill_val: float = np.nan) -> np.ndarray:
    """Shift rows down by k (positive k = lookback k days; negative k = lookahead |k| days)."""
    out = np.full_like(arr, fill_val, dtype=np.float32)
    if k == 0:
        return arr.astype(np.float32, copy=True)
    if k > 0:
        if k < arr.shape[0]:
            out[k:] = arr[:-k]
    else:
        ak = -k
        if ak < arr.shape[0]:
            out[:-ak] = arr[ak:]
    return out


class WideFeatureStore:
    """
    Precomputes wide (n_dates, n_series) matrices for leak-free multi-horizon forecasting.
    Every feature for target date t and horizon h is strictly computed from:
      - origin-as-of-d0 matrices indexed at d0 = t - h (sales, transactions, hierarchical avgs)
      - same-DOW origin matrices indexed at d_dow = t - 7 * ceil(h / 7)
      - target-date t matrices known in advance (calendar, Ecuador paydays, cleaned holidays,
        onpromotion, oil, YoY sales >= 357 days before t).
    """

    def __init__(self, data_dir: str = 'data'):
        self.data_dir = data_dir
        self._load_and_precompute()

    def _load_and_precompute(self):
        train = pd.read_csv(f'{self.data_dir}/train.csv', parse_dates=['date'])
        test = pd.read_csv(f'{self.data_dir}/test.csv', parse_dates=['date'])
        stores = pd.read_csv(f'{self.data_dir}/stores.csv')
        oil = pd.read_csv(f'{self.data_dir}/oil.csv', parse_dates=['date'])
        hol = pd.read_csv(f'{self.data_dir}/holidays_events.csv', parse_dates=['date'])
        trans = pd.read_csv(f'{self.data_dir}/transactions.csv', parse_dates=['date'])

        self.train_raw = train
        self.test_raw = test
        self.stores = stores.sort_values('store_nbr').reset_index(drop=True)

        # Full daily calendar 2013-01-01 .. 2017-08-31
        self.dates = pd.date_range('2013-01-01', '2017-08-31', freq='D')
        self.n_dates = len(self.dates)
        self.date_to_idx = {d: i for i, d in enumerate(self.dates)}

        # Series ordering: sorted (store_nbr, family)
        self.store_ids = sorted(self.stores['store_nbr'].unique().tolist())
        self.families = sorted(train['family'].unique().tolist())
        self.fam_to_id = {f: i for i, f in enumerate(self.families)}
        self.store_to_id = {s: i for i, s in enumerate(self.store_ids)}

        # MultiIndex for columns: 54 * 33 = 1782
        col_tuples = [(s, f) for s in self.store_ids for f in self.families]
        self.series_index = pd.MultiIndex.from_tuples(col_tuples, names=['store_nbr', 'family'])
        self.n_series = len(col_tuples)
        self.series_store_nbr = np.array([s for s, _ in col_tuples], dtype=np.int16)
        self.series_fam_id = np.array([self.fam_to_id[f] for _, f in col_tuples], dtype=np.int16)

        # Static store metadata mapped to series
        store_meta = self.stores.set_index('store_nbr')
        for col in ['city', 'state', 'type']:
            store_meta[f'{col}_id'] = store_meta[col].astype('category').cat.codes.astype(np.int16)
        self.series_city_id = store_meta.loc[self.series_store_nbr, 'city_id'].to_numpy(dtype=np.int16)
        self.series_state_id = store_meta.loc[self.series_store_nbr, 'state_id'].to_numpy(dtype=np.int16)
        self.series_type_id = store_meta.loc[self.series_store_nbr, 'type_id'].to_numpy(dtype=np.int16)
        self.series_cluster = store_meta.loc[self.series_store_nbr, 'cluster'].to_numpy(dtype=np.int16)

        self.cat_categories = {
            'store_nbr': sorted(self.store_ids),
            'family_id': list(range(len(self.families))),
            'city_id': sorted(store_meta['city_id'].unique().tolist()),
            'state_id': sorted(store_meta['state_id'].unique().tolist()),
            'type_id': sorted(store_meta['type_id'].unique().tolist()),
            'cluster': sorted(store_meta['cluster'].unique().tolist()),
            'dow': list(range(7)),
            'd0_dow': list(range(7)),
        }

        # Build wide sales & onpromotion matrices
        full_df = pd.concat(
            [
                train[['date', 'store_nbr', 'family', 'sales', 'onpromotion']],
                test[['date', 'store_nbr', 'family', 'onpromotion']].assign(sales=np.nan),
            ],
            ignore_index=True,
        )

        sales_wide = full_df.pivot(index='date', columns=['store_nbr', 'family'], values='sales')
        sales_wide = sales_wide.reindex(index=self.dates, columns=self.series_index)
        promo_wide = full_df.pivot(index='date', columns=['store_nbr', 'family'], values='onpromotion')
        promo_wide = promo_wide.reindex(index=self.dates, columns=self.series_index).fillna(0.0)

        # Store-level total sales to detect store opening and closed days
        raw_sales_mat = sales_wide.to_numpy(dtype=np.float32)  # NaN on Dec 25 and test dates
        self.train_end_idx = self.date_to_idx[pd.Timestamp('2017-08-15')]

        # Mark store_open_idx per store (first date where store total sales > 0)
        store_daily_sum = np.zeros((self.n_dates, len(self.store_ids)), dtype=np.float32)
        for s_i, s_nbr in enumerate(self.store_ids):
            mask = self.series_store_nbr == s_nbr
            # Sum across 33 families (treat NaN as 0 for sum)
            store_daily_sum[:, s_i] = np.nansum(raw_sales_mat[:, mask], axis=1)

        self.store_open_idx = np.zeros(len(self.store_ids), dtype=np.int32)
        for s_i in range(len(self.store_ids)):
            nz = np.where(store_daily_sum[: self.train_end_idx + 1, s_i] > 0)[0]
            self.store_open_idx[s_i] = int(nz[0]) if len(nz) > 0 else 0

        self.series_store_open_idx = np.array(
            [self.store_open_idx[self.store_to_id[s]] for s in self.series_store_nbr], dtype=np.int32
        )

        # Store closed mask: Dec 25 (NaN in raw_sales_mat) or after opening day with store_daily_sum == 0
        # Only defined up to train_end_idx; future test dates are assumed open (no Dec 25 / Jan 1 in Aug 16..31)
        self.store_closed_mat = np.zeros((self.n_dates, self.n_series), dtype=bool)
        for t_i in range(self.train_end_idx + 1):
            is_missing_day = np.all(np.isnan(raw_sales_mat[t_i]))
            if is_missing_day:
                self.store_closed_mat[t_i, :] = True
            else:
                for s_i, s_nbr in enumerate(self.store_ids):
                    if t_i >= self.store_open_idx[s_i] and store_daily_sum[t_i, s_i] == 0:
                        self.store_closed_mat[t_i, self.series_store_nbr == s_nbr] = True

        # Pre-opening mask (strictly before store opened)
        t_grid = np.arange(self.n_dates)[:, None]
        self.pre_open_mat = t_grid < self.series_store_open_idx[None, :]

        # Y_raw: log1p(sales) with Dec 25 filled as 0.0 for intermittency stats (test dates remain NaN)
        raw_filled = raw_sales_mat.copy()
        for t_i in range(self.train_end_idx + 1):
            if np.all(np.isnan(raw_filled[t_i])):
                raw_filled[t_i, :] = 0.0
        self.Y_raw = np.log1p(np.clip(raw_filled, 0.0, None)).astype(np.float32)

        # Y_clean: NaN on store_closed days and pre_open days so moving averages aren't dragged down by closures!
        self.Y_clean = self.Y_raw.copy()
        self.Y_clean[self.store_closed_mat] = np.nan
        self.Y_clean[self.pre_open_mat] = np.nan
        self.Y_clean[self.train_end_idx + 1 :, :] = np.nan

        # Also track first active sale per (store, family)
        self.series_first_nz_idx = np.zeros(self.n_series, dtype=np.int32)
        for j in range(self.n_series):
            nz = np.where(self.Y_raw[: self.train_end_idx + 1, j] > 0)[0]
            self.series_first_nz_idx[j] = int(nz[0]) if len(nz) > 0 else self.train_end_idx + 1

        # Store earthquake anomaly mask (2016-04-16 .. 2016-05-15)
        eq_start = self.date_to_idx[pd.Timestamp('2016-04-16')]
        eq_end = self.date_to_idx[pd.Timestamp('2016-05-15')]
        self.is_earthquake_date = np.zeros(self.n_dates, dtype=bool)
        self.is_earthquake_date[eq_start : eq_end + 1] = True

        # Precompute all origin matrices, DOW matrices, hierarchical matrices, promo, oil, calendar, holidays, YoY
        self._precompute_sales_matrices()
        self._precompute_hierarchy_and_trans(trans)
        self._precompute_promo_matrices(promo_wide.to_numpy(dtype=np.float32))
        self._precompute_calendar_oil_holidays(oil, hol)
        self._precompute_yoy_matrices()
        self._precompute_causal_conditional_effects(promo_wide.to_numpy(dtype=np.float32))

    def _precompute_sales_matrices(self):
        Yc = self.Y_clean
        Yr = self.Y_raw.copy()
        Yr[self.train_end_idx + 1 :, :] = np.nan

        self.origin = {}
        # Direct lags relative to d0
        for k in [0, 1, 2, 6]:
            self.origin[f'y_d0_lag{k}'] = _shift_2d(Yc, k)

        # Rolling means on Y_clean
        for w in [3, 7, 14, 21, 28, 42, 60, 90, 140]:
            self.origin[f'mean_{w}'] = _rolling_mean_2d(Yc, w, min_periods=1)

        # Rolling medians, stds, mins, maxs on Y_clean
        for w in [7, 14, 28, 60]:
            self.origin[f'median_{w}'] = _rolling_median_2d(Yc, w, min_periods=1)
        for w in [7, 28, 60]:
            self.origin[f'std_{w}'] = _rolling_std_2d(Yc, w, min_periods=2)
            self.origin[f'min_{w}'] = _rolling_min_2d(Yc, w, min_periods=1)
            self.origin[f'max_{w}'] = _rolling_max_2d(Yc, w, min_periods=1)

        # EWMAs on Y_clean
        for hl in [3, 7, 14, 28, 60]:
            self.origin[f'ewm_{hl}'] = _ewm_2d(Yc, hl)

        # Momentum / trend diffs & short-term acceleration
        self.origin['trend_7_28'] = self.origin['mean_7'] - self.origin['mean_28']
        self.origin['trend_14_60'] = self.origin['mean_14'] - self.origin['mean_60']
        self.origin['trend_28_90'] = self.origin['mean_28'] - self.origin['mean_90']
        self.origin['ewm_trend_7_28'] = self.origin['ewm_7'] - self.origin['ewm_28']
        self.origin['accel_3_7'] = self.origin['mean_3'] - self.origin['mean_7']
        self.origin['accel_ewm_3_14'] = self.origin['ewm_3'] - self.origin['ewm_14']

        # Intermittency / zero-sales & Croston-style features (on raw Yr, ignoring pre-open)
        Yr_open = Yr.copy()
        Yr_open[self.pre_open_mat] = np.nan
        is_zero = (Yr_open == 0).astype(np.float32)
        is_zero[np.isnan(Yr_open)] = np.nan
        is_nz = (Yr_open > 0).astype(np.float32)
        is_nz[np.isnan(Yr_open)] = np.nan
        for w in [7, 14, 28, 60, 90]:
            self.origin[f'zero_rate_{w}'] = _rolling_mean_2d(is_zero, w, min_periods=1)

        Yr_nz = np.where(Yr_open > 0, Yr_open, np.nan).astype(np.float32)
        self.origin['nz_mean_28'] = _rolling_mean_2d(Yr_nz, 28, min_periods=1)
        self.origin['nz_mean_60'] = _rolling_mean_2d(Yr_nz, 60, min_periods=1)
        self.origin['croston_pred_28'] = (1.0 - self.origin['zero_rate_28']) * np.nan_to_num(self.origin['nz_mean_28'], nan=0.0)
        self.origin['croston_pred_60'] = (1.0 - self.origin['zero_rate_60']) * np.nan_to_num(self.origin['nz_mean_60'], nan=0.0)

        # Days since last positive sale & days since first positive sale as of d0 (100% causal)
        dsls = np.full((self.n_dates, self.n_series), np.nan, dtype=np.float32)
        dsfs = np.full((self.n_dates, self.n_series), -1.0, dtype=np.float32)
        last_pos = np.full(self.n_series, -9999, dtype=np.int32)
        first_pos = np.full(self.n_series, -9999, dtype=np.int32)
        for t_i in range(self.train_end_idx + 1):
            pos = self.Y_raw[t_i] > 0
            new_first = pos & (first_pos < 0)
            first_pos[new_first] = t_i
            last_pos[pos] = t_i
            valid = last_pos >= 0
            dsls[t_i, valid] = (t_i - last_pos[valid]).astype(np.float32)
            dsfs[t_i, valid] = (t_i - first_pos[valid]).astype(np.float32)
            open_never = (~valid) & (~self.pre_open_mat[t_i])
            dsls[t_i, open_never] = 999.0
        self.origin['days_since_last_sale'] = dsls
        self.origin['fam_active_days'] = dsfs

        # Same-DOW matrices (to be indexed at d_dow = t - 7 * ceil(h/7))
        self.dow_mat = {}
        self.dow_mat['dow_lag1'] = Yc
        self.dow_mat['dow_lag2'] = _shift_2d(Yc, 7)
        self.dow_mat['dow_lag3'] = _shift_2d(Yc, 14)
        self.dow_mat['dow_lag4'] = _shift_2d(Yc, 21)
        for nw in [2, 4, 8, 12, 20]:
            self.dow_mat[f'dow_mean_{nw}w'] = _same_dow_rolling(Yc, nw, 'mean', min_periods=1)
        for nw in [4, 8]:
            self.dow_mat[f'dow_median_{nw}w'] = _same_dow_rolling(Yc, nw, 'median', min_periods=1)
        self.dow_mat['dow_std_8w'] = _same_dow_rolling(Yc, 8, 'std', min_periods=2)
        self.dow_mat['dow_ewm_4w'] = _same_dow_rolling(Yc, 4, 'ewm', min_periods=1)
        self.dow_mat['dow_nz_rate_8w'] = _same_dow_rolling(is_nz, 8, 'mean', min_periods=1)
        self.dow_mat['dow_nz_rate_12w'] = _same_dow_rolling(is_nz, 12, 'mean', min_periods=1)
        dow_nz_mean_8w = _same_dow_rolling(Yr_nz, 8, 'mean', min_periods=1)
        self.dow_mat['dow_croston_8w'] = self.dow_mat['dow_nz_rate_8w'] * np.nan_to_num(dow_nz_mean_8w, nan=0.0)

        # Strictly causal DOW-deseasonalized series: Y_deseas[d] = Yc[d] - dow_effect(d - 7)
        mean_56 = _rolling_mean_2d(Yc, 56, min_periods=1)
        dow_eff_prev = _shift_2d(self.dow_mat['dow_mean_8w'] - mean_56, 7)
        self.Y_deseas = (Yc - np.nan_to_num(dow_eff_prev, nan=0.0)).astype(np.float32)

        self.origin['deseas_d0_lag0'] = self.Y_deseas
        for w in [3, 7, 14]:
            self.origin[f'deseas_mean_{w}'] = _rolling_mean_2d(self.Y_deseas, w, min_periods=1)
        for hl in [3, 7, 14, 28]:
            self.origin[f'deseas_ewm_{hl}'] = _ewm_2d(self.Y_deseas, hl)
        self.origin['deseas_trend_3_14'] = self.origin['deseas_ewm_3'] - self.origin['deseas_ewm_14']
        self.origin['deseas_trend_7_28'] = self.origin['deseas_ewm_7'] - self.origin['deseas_ewm_28']

    def _precompute_hierarchy_and_trans(self, trans: pd.DataFrame):
        Yc = self.Y_clean
        Yd = self.Y_deseas

        # Group-level aggregations mapped back to (n_dates, n_series)
        def _group_mean_mat(arr: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
            uniq = np.unique(group_ids)
            out = np.full_like(arr, np.nan, dtype=np.float32)
            for g in uniq:
                m = group_ids == g
                with np.errstate(all='ignore'):
                    g_mean = np.nanmean(arr[:, m], axis=1, keepdims=True)
                out[:, m] = g_mean
            return out

        fam_mat = _group_mean_mat(Yc, self.series_fam_id)
        store_mat = _group_mean_mat(Yc, self.series_store_nbr)
        fam_d_mat = _group_mean_mat(Yd, self.series_fam_id)
        store_d_mat = _group_mean_mat(Yd, self.series_store_nbr)
        self.origin['deseas_fam_mean_7'] = _rolling_mean_2d(fam_d_mat, 7, min_periods=1)
        self.origin['deseas_store_mean_7'] = _rolling_mean_2d(store_d_mat, 7, min_periods=1)
        cf_id = self.series_cluster.astype(np.int32) * 100 + self.series_fam_id.astype(np.int32)
        cf_mat = _group_mean_mat(Yc, cf_id)
        city_fam_id = self.series_city_id.astype(np.int32) * 100 + self.series_fam_id.astype(np.int32)
        city_fam_mat = _group_mean_mat(Yc, city_fam_id)
        type_fam_id = self.series_type_id.astype(np.int32) * 100 + self.series_fam_id.astype(np.int32)
        type_fam_mat = _group_mean_mat(Yc, type_fam_id)

        # Family features (indexed at d0)
        for w in [3, 7, 14, 28, 60]:
            self.origin[f'fam_mean_{w}'] = _rolling_mean_2d(fam_mat, w, min_periods=1)
        self.origin['fam_trend_7_28'] = self.origin['fam_mean_7'] - self.origin['fam_mean_28']
        self.origin['fam_accel_3_14'] = self.origin['fam_mean_3'] - self.origin['fam_mean_14']
        self.origin['rel_fam_7'] = self.origin['mean_7'] - self.origin['fam_mean_7']
        self.origin['rel_fam_28'] = self.origin['mean_28'] - self.origin['fam_mean_28']
        self.dow_mat['fam_dow_mean_4w'] = _same_dow_rolling(fam_mat, 4, 'mean', min_periods=1)
        self.dow_mat['fam_dow_mean_8w'] = _same_dow_rolling(fam_mat, 8, 'mean', min_periods=1)

        # Store features (indexed at d0)
        for w in [7, 14, 28]:
            self.origin[f'store_mean_{w}'] = _rolling_mean_2d(store_mat, w, min_periods=1)
        self.origin['store_trend_7_28'] = self.origin['store_mean_7'] - self.origin['store_mean_28']
        self.dow_mat['store_dow_mean_4w'] = _same_dow_rolling(store_mat, 4, 'mean', min_periods=1)

        # Cluster x Family, City x Family, Type x Family
        self.origin['cf_mean_14'] = _rolling_mean_2d(cf_mat, 14, min_periods=1)
        self.origin['cf_mean_28'] = _rolling_mean_2d(cf_mat, 28, min_periods=1)
        self.dow_mat['cf_dow_mean_4w'] = _same_dow_rolling(cf_mat, 4, 'mean', min_periods=1)
        self.origin['city_fam_mean_28'] = _rolling_mean_2d(city_fam_mat, 28, min_periods=1)
        self.origin['type_fam_mean_28'] = _rolling_mean_2d(type_fam_mat, 28, min_periods=1)

        # Store transactions (log1p) mapped to (n_dates, n_series)
        tr_wide = trans.pivot(index='date', columns='store_nbr', values='transactions')
        tr_wide = tr_wide.reindex(index=self.dates, columns=self.store_ids)
        tr_log_store = np.log1p(np.clip(tr_wide.to_numpy(dtype=np.float32), 0.0, None))
        tr_mat = np.zeros((self.n_dates, self.n_series), dtype=np.float32)
        for s_i, s_nbr in enumerate(self.store_ids):
            tr_mat[:, self.series_store_nbr == s_nbr] = tr_log_store[:, s_i : s_i + 1]
        tr_mat[self.store_closed_mat] = np.nan
        tr_mat[self.pre_open_mat] = np.nan
        tr_mat[self.train_end_idx + 1 :, :] = np.nan

        self.origin['trans_lag_d0'] = tr_mat
        self.origin['trans_mean_7'] = _rolling_mean_2d(tr_mat, 7, min_periods=1)
        self.origin['trans_mean_14'] = _rolling_mean_2d(tr_mat, 14, min_periods=1)
        self.origin['trans_mean_28'] = _rolling_mean_2d(tr_mat, 28, min_periods=1)
        self.origin['trans_trend_7_28'] = self.origin['trans_mean_7'] - self.origin['trans_mean_28']
        self.dow_mat['trans_dow_mean_4w'] = _same_dow_rolling(tr_mat, 4, 'mean', min_periods=1)

    def _precompute_promo_matrices(self, promo_raw: np.ndarray):
        promo_log = np.log1p(np.clip(promo_raw, 0.0, None)).astype(np.float32)
        self.target = {}
        self.target['promo_raw'] = promo_raw.astype(np.float32)
        self.target['promo_log'] = promo_log
        self.target['promo_is_zero'] = (promo_raw == 0).astype(np.float32)
        self.target['promo_lag_1'] = _shift_2d(promo_log, 1, fill_val=0.0)
        self.target['promo_lag_7'] = _shift_2d(promo_log, 7, fill_val=0.0)
        self.target['promo_lag_14'] = _shift_2d(promo_log, 14, fill_val=0.0)
        # Note: promo_lead_1 uses t+1 (capped/filled with t at 2017-08-31)
        lead1 = _shift_2d(promo_log, -1, fill_val=np.nan)
        lead1[-1, :] = promo_log[-1, :]
        self.target['promo_lead_1'] = lead1

        self.target['promo_roll7_mean'] = _rolling_mean_2d(promo_log, 7, min_periods=1)
        self.target['promo_roll14_mean'] = _rolling_mean_2d(promo_log, 14, min_periods=1)
        self.target['promo_roll28_mean'] = _rolling_mean_2d(promo_log, 28, min_periods=1)
        self.target['promo_diff_roll28'] = promo_log - self.target['promo_roll28_mean']
        self.target['promo_dow_mean_4w'] = _same_dow_rolling(promo_log, 4, 'mean', min_periods=1)
        promo_roll28_raw = _rolling_mean_2d(promo_raw.astype(np.float32), 28, min_periods=1)
        self.target['promo_roll28_raw'] = promo_roll28_raw
        self.target['promo_spike_ratio'] = (promo_raw / (promo_roll28_raw + 1.0)).astype(np.float32)

        # Store sum & family mean of promotions on target date t
        promo_store_sum = np.zeros_like(promo_log)
        for s_nbr in self.store_ids:
            m = self.series_store_nbr == s_nbr
            promo_store_sum[:, m] = np.log1p(promo_raw[:, m].sum(axis=1, keepdims=True))
        self.target['promo_store_sum_log'] = promo_store_sum

        promo_fam_mean = np.zeros_like(promo_log)
        for f_id in range(len(self.families)):
            m = self.series_fam_id == f_id
            promo_fam_mean[:, m] = promo_log[:, m].mean(axis=1, keepdims=True)
        self.target['promo_fam_mean_log'] = promo_fam_mean
        promo_fam_roll28 = _rolling_mean_2d(promo_fam_mean, 28, min_periods=1)
        self.target['promo_fam_diff_28'] = promo_fam_mean - promo_fam_roll28

    def _precompute_calendar_oil_holidays(self, oil: pd.DataFrame, hol: pd.DataFrame):
        # 1. Calendar features (1D length n_dates)
        d = self.dates
        cal = {}
        cal['dow'] = d.dayofweek.to_numpy(dtype=np.int16)
        cal['dom'] = d.day.to_numpy(dtype=np.int16)
        cal['doy'] = d.dayofyear.to_numpy(dtype=np.int16)
        cal['woy'] = d.isocalendar().week.to_numpy(dtype=np.int16)
        cal['month'] = d.month.to_numpy(dtype=np.int16)
        cal['year'] = (d.year - 2013).to_numpy(dtype=np.int16)
        cal['is_weekend'] = (cal['dow'] >= 5).astype(np.float32)
        cal['is_month_start'] = d.is_month_start.astype(np.float32)
        cal['is_month_end'] = d.is_month_end.astype(np.float32)

        # Ecuador paydays: 15th and last day of month
        is_payday = ((cal['dom'] == 15) | (d.is_month_end)).astype(np.float32)
        cal['is_payday'] = is_payday

        days_since_payday = np.zeros(self.n_dates, dtype=np.float32)
        days_to_payday = np.zeros(self.n_dates, dtype=np.float32)
        pay_idx = np.where(is_payday == 1)[0]
        for i in range(self.n_dates):
            prev_p = pay_idx[pay_idx <= i]
            next_p = pay_idx[pay_idx >= i]
            days_since_payday[i] = float(i - prev_p[-1]) if len(prev_p) else float(i + 1)
            days_to_payday[i] = float(next_p[0] - i) if len(next_p) else 15.0
        cal['days_since_payday'] = days_since_payday
        cal['days_to_payday'] = days_to_payday
        cal['is_post_payday_1_3'] = ((days_since_payday >= 0) & (days_since_payday <= 3)).astype(np.float32)

        # Cyclical encodings
        cal['sin_dow'] = np.sin(2 * np.pi * cal['dow'] / 7.0).astype(np.float32)
        cal['cos_dow'] = np.cos(2 * np.pi * cal['dow'] / 7.0).astype(np.float32)
        dim = d.days_in_month.to_numpy(dtype=np.float32)
        cal['sin_dom'] = np.sin(2 * np.pi * cal['dom'] / dim).astype(np.float32)
        cal['cos_dom'] = np.cos(2 * np.pi * cal['dom'] / dim).astype(np.float32)
        cal['sin_doy'] = np.sin(2 * np.pi * cal['doy'] / 365.25).astype(np.float32)
        cal['cos_doy'] = np.cos(2 * np.pi * cal['doy'] / 365.25).astype(np.float32)
        cal['sin_doy2'] = np.sin(4 * np.pi * cal['doy'] / 365.25).astype(np.float32)
        cal['cos_doy2'] = np.cos(4 * np.pi * cal['doy'] / 365.25).astype(np.float32)

        # 2. Oil features (causal ffill + bfill only for 2013-01-01)
        oil_s = oil.set_index('date')['dcoilwtico'].reindex(self.dates).ffill().bfill()
        oil_vals = oil_s.to_numpy(dtype=np.float32)
        cal['oil'] = oil_vals
        cal['oil_roll7'] = pd.Series(oil_vals).rolling(7, min_periods=1).mean().to_numpy(dtype=np.float32)
        cal['oil_roll28'] = pd.Series(oil_vals).rolling(28, min_periods=1).mean().to_numpy(dtype=np.float32)
        cal['oil_diff_28'] = oil_vals - cal['oil_roll28']
        cal['oil_lag_14'] = pd.Series(oil_vals).shift(14).bfill().to_numpy(dtype=np.float32)
        self.cal = cal

        # 3. Holidays (properly resolved transferred & locale matching)
        hol_clean = hol[hol['transferred'] == False].copy()
        is_work_day = np.zeros(self.n_dates, dtype=np.float32)
        is_nat_hol = np.zeros(self.n_dates, dtype=np.float32)
        is_nat_event = np.zeros(self.n_dates, dtype=np.float32)
        is_nat_add_bridge = np.zeros(self.n_dates, dtype=np.float32)

        # Store-specific holiday matrices (n_dates, n_series) -> actually (n_dates, 54 stores) then broadcast
        hol_store = np.zeros((self.n_dates, len(self.store_ids)), dtype=np.float32)
        hol_local = np.zeros((self.n_dates, len(self.store_ids)), dtype=np.float32)
        hol_regional = np.zeros((self.n_dates, len(self.store_ids)), dtype=np.float32)

        store_cities = self.stores['city'].tolist()
        store_states = self.stores['state'].tolist()

        for _, row in hol_clean.iterrows():
            dt = row['date']
            if dt not in self.date_to_idx:
                continue
            ti = self.date_to_idx[dt]
            htype = row['type']
            loc = row['locale']
            loc_name = row['locale_name']

            if htype == 'Work Day':
                is_work_day[ti] = 1.0
                continue

            if loc == 'National':
                if htype == 'Event':
                    is_nat_event[ti] = 1.0
                elif htype in ('Additional', 'Bridge'):
                    is_nat_add_bridge[ti] = 1.0
                else:
                    is_nat_hol[ti] = 1.0
                hol_store[ti, :] = 1.0
            elif loc == 'Regional':
                for s_i, st in enumerate(store_states):
                    if st == loc_name:
                        hol_regional[ti, s_i] = 1.0
                        hol_store[ti, s_i] = 1.0
            elif loc == 'Local':
                for s_i, ct in enumerate(store_cities):
                    if ct == loc_name:
                        hol_local[ti, s_i] = 1.0
                        hol_store[ti, s_i] = 1.0

        cal['is_work_day'] = is_work_day
        cal['is_nat_hol'] = is_nat_hol
        cal['is_nat_event'] = is_nat_event
        cal['is_nat_add_bridge'] = is_nat_add_bridge

        # Distance to next/prev National non-workday holiday
        any_nat = (is_nat_hol + is_nat_add_bridge + is_nat_event) > 0
        nat_idx = np.where(any_nat)[0]
        d_to_nat = np.full(self.n_dates, 30.0, dtype=np.float32)
        d_since_nat = np.full(self.n_dates, 30.0, dtype=np.float32)
        for i in range(self.n_dates):
            nxt = nat_idx[nat_idx >= i]
            prv = nat_idx[nat_idx <= i]
            if len(nxt):
                d_to_nat[i] = float(min(30, nxt[0] - i))
            if len(prv):
                d_since_nat[i] = float(min(30, i - prv[-1]))
        cal['days_to_nat_hol'] = d_to_nat
        cal['days_since_nat_hol'] = d_since_nat

        # Broadcast store-level holiday matrices to (n_dates, n_series)
        hol_series = np.zeros((self.n_dates, self.n_series), dtype=np.float32)
        loc_series = np.zeros((self.n_dates, self.n_series), dtype=np.float32)
        reg_series = np.zeros((self.n_dates, self.n_series), dtype=np.float32)
        for s_i, s_nbr in enumerate(self.store_ids):
            m = self.series_store_nbr == s_nbr
            hol_series[:, m] = hol_store[:, s_i : s_i + 1]
            loc_series[:, m] = hol_local[:, s_i : s_i + 1]
            reg_series[:, m] = hol_regional[:, s_i : s_i + 1]

        self.target['is_hol_any'] = hol_series
        self.target['is_hol_local'] = loc_series
        self.target['is_hol_regional'] = reg_series
        self.target['hol_lag1'] = _shift_2d(hol_series, 1, fill_val=0.0)
        self.target['hol_lead1'] = _shift_2d(hol_series, -1, fill_val=0.0)

    def _precompute_yoy_matrices(self):
        Yc = self.Y_clean
        # Mask Yc at t-364 where t-364 was pre-opening (so Store 52 gets NaN, not 0)
        self.target['yoy_364'] = _shift_2d(Yc, 364)
        self.target['yoy_365'] = _shift_2d(Yc, 365)
        self.target['yoy_357'] = _shift_2d(Yc, 357)
        self.target['yoy_371'] = _shift_2d(Yc, 371)
        self.target['yoy_728'] = _shift_2d(Yc, 728)

        # 7-day centered mean around t-364: [t-367 .. t-361] => rolling_7 at t-361!
        rm7 = self.origin['mean_7']
        rm14 = self.origin['mean_14']
        self.target['yoy_roll7_364'] = _shift_2d(rm7, 361)
        self.target['yoy_roll14_364'] = _shift_2d(rm14, 357)

        # Seasonal jump from (t-364-28) baseline to centered YoY week around t-364
        base_last_year = _shift_2d(self.origin['mean_28'], 364 + 28)
        self.target['yoy_sf_seasonal_jump'] = self.target['yoy_roll7_364'] - base_last_year

        # Family-level YoY (works even for Store 52!)
        fam_rm7 = self.origin['fam_mean_7']
        fam_rm28 = self.origin['fam_mean_28']
        self.target['yoy_fam_roll7_364'] = _shift_2d(fam_rm7, 361)
        fam_base_ly = _shift_2d(fam_rm28, 364 + 28)
        self.target['yoy_fam_seasonal_jump'] = self.target['yoy_fam_roll7_364'] - fam_base_ly

    def _precompute_causal_conditional_effects(self, promo_raw: np.ndarray):
        """
        Precompute causal per-series payday lift and promotion elasticity as of origin d0.
        Strictly uses sales <= d0 (zero leakage).
        """
        Yc = self.Y_clean
        is_pay_win = ((self.cal['is_payday'] == 1) | (self.cal['days_since_payday'] <= 2))[:, None]
        Y_pay = np.where(is_pay_win, Yc, np.nan).astype(np.float32)
        Y_nonpay = np.where(~is_pay_win, Yc, np.nan).astype(np.float32)
        pay_mean_150 = _rolling_mean_2d(Y_pay, 150, min_periods=2)
        nonpay_mean_150 = _rolling_mean_2d(Y_nonpay, 150, min_periods=5)
        self.origin['payday_mean_150'] = pay_mean_150
        self.origin['payday_lift_150'] = (pay_mean_150 - nonpay_mean_150).astype(np.float32)

        has_promo = promo_raw > 0
        Y_pr = np.where(has_promo, Yc, np.nan).astype(np.float32)
        Y_nopr = np.where(~has_promo, Yc, np.nan).astype(np.float32)
        pr_mean_180 = _rolling_mean_2d(Y_pr, 180, min_periods=2)
        nopr_mean_180 = _rolling_mean_2d(Y_nopr, 180, min_periods=5)
        self.origin['promo_lift_180'] = (pr_mean_180 - nopr_mean_180).astype(np.float32)

    def build_horizon_dataset(
        self,
        horizon: int,
        target_dates: pd.DatetimeIndex,
        drop_pre_open: bool = True,
        drop_closed_targets: bool = True,
        drop_earthquake_targets: bool = False,
        is_train: bool = True,
        pruned: bool = False,
    ):
        """
        Builds (X_df, y, meta_df) for a single horizon h in 1..16 across target_dates.
        """
        t_idx = np.array([self.date_to_idx[pd.Timestamp(d)] for d in target_dates], dtype=np.int32)
        d0_idx = t_idx - horizon
        w_offset = 7 * ((horizon + 6) // 7)
        ddow_idx = t_idx - w_offset

        # Filter out dates where d0_idx < 0
        valid_t = d0_idx >= 0
        t_idx = t_idx[valid_t]
        d0_idx = d0_idx[valid_t]
        ddow_idx = ddow_idx[valid_t]

        n_t = len(t_idx)
        n_s = self.n_series

        # Build 2D mask (n_t, n_s)
        mask = np.ones((n_t, n_s), dtype=bool)
        if is_train:
            if drop_pre_open:
                mask &= ~self.pre_open_mat[t_idx]
            if drop_closed_targets:
                mask &= ~self.store_closed_mat[t_idx]
            if drop_earthquake_targets:
                mask &= ~self.is_earthquake_date[t_idx][:, None]

        row_t, row_s = np.where(mask)
        t_sel = t_idx[row_t]
        d0_sel = d0_idx[row_t]
        ddow_sel = ddow_idx[row_t]

        data = {}
        # Static identifiers
        data['store_nbr'] = self.series_store_nbr[row_s]
        data['family_id'] = self.series_fam_id[row_s]
        data['city_id'] = self.series_city_id[row_s]
        data['state_id'] = self.series_state_id[row_s]
        data['type_id'] = self.series_type_id[row_s]
        data['cluster'] = self.series_cluster[row_s]
        data['horizon'] = np.full(len(row_s), horizon, dtype=np.int16)

        # Series age & origin calendar context
        data['store_age_days'] = np.clip(t_sel - self.series_store_open_idx[row_s], -100, 2000).astype(np.float32)
        data['fam_active_days'] = self.origin['fam_active_days'][d0_sel, row_s]
        data['d0_dow'] = self.cal['dow'][d0_sel]
        data['d0_is_payday'] = self.cal['is_payday'][d0_sel]

        # Origin features (indexed at d0_sel, row_s)
        for k, mat in self.origin.items():
            data[k] = mat[d0_sel, row_s]

        # Same-DOW features (indexed at ddow_sel, row_s)
        for k, mat in self.dow_mat.items():
            data[k] = mat[ddow_sel, row_s]

        # Additive DOW effects in log space
        data['dow_effect_8w'] = data['dow_mean_8w'] - data['mean_28']
        data['dow_effect_12w'] = data['dow_mean_12w'] - data['mean_60']
        data['fam_dow_effect_8w'] = data['fam_dow_mean_8w'] - data['fam_mean_28']
        data['store_dow_effect_4w'] = data['store_dow_mean_4w'] - data['store_mean_28']

        # Target-date matrix features (indexed at t_sel, row_s)
        for k, mat in self.target.items():
            if k == 'promo_lead_1' and horizon == 16:
                data[k] = self.target['promo_log'][t_sel, row_s]
            else:
                data[k] = mat[t_sel, row_s]

        # Monthly payday-aligned target lags (since h <= 16, t - 28/30/31 <= d0 strictly!)
        for lag_m in [28, 30, 31]:
            idx_m = t_sel - lag_m
            vals_m = np.full(len(t_sel), np.nan, dtype=np.float32)
            ok = idx_m >= 0
            vals_m[ok] = self.Y_clean[idx_m[ok], row_s[ok]]
            data[f'y_t_lag{lag_m}'] = vals_m

        # Target-date 1D calendar & oil features (indexed at t_sel)
        for k, arr in self.cal.items():
            data[k] = arr[t_sel]

        # YoY projections & leak-free analytical anchor + base_level
        yoy_proj = data['mean_28'] + data['yoy_sf_seasonal_jump']
        yoy_dow_proj = data['dow_mean_8w'] + data['yoy_sf_seasonal_jump']
        yoy_fam_proj = data['mean_28'] + data['yoy_fam_seasonal_jump']
        data['yoy_projected_level'] = yoy_proj
        data['yoy_dow_projected'] = yoy_dow_proj
        data['yoy_fam_projected'] = yoy_fam_proj
        data['yoy_2yr_avg'] = np.nanmean(
            np.stack([data['yoy_364'], data['yoy_728']], axis=0), axis=0
        ).astype(np.float32)

        base_ewm_dow = data['ewm_14'] + np.nan_to_num(data['dow_effect_8w'], nan=0.0)
        dow_ewm = np.where(np.isnan(data['dow_ewm_4w']), base_ewm_dow, data['dow_ewm_4w'])
        yoy_fill = np.where(np.isnan(yoy_proj), np.where(np.isnan(yoy_fam_proj), base_ewm_dow, yoy_fam_proj), yoy_proj)
        anchor = 0.50 * dow_ewm + 0.35 * base_ewm_dow + 0.15 * yoy_fill
        anchor = np.where(np.isnan(anchor), np.nan_to_num(data['fam_mean_14'], nan=0.0), anchor)
        anchor = np.where(data['store_age_days'] < 0, 0.0, anchor)
        data['anchor_pred'] = anchor.astype(np.float32)

        base_level = 0.55 * dow_ewm + 0.45 * base_ewm_dow
        base_level = np.where(np.isnan(base_level), anchor, base_level)
        base_level = np.where(data['store_age_days'] < 0, 0.0, base_level)
        data['base_level'] = base_level.astype(np.float32)

        deseas_base = data['deseas_ewm_14'] + np.nan_to_num(data['dow_effect_8w'], nan=0.0)
        deseas_base = np.where(np.isnan(deseas_base), base_level, deseas_base)
        deseas_base = np.where(data['store_age_days'] < 0, 0.0, deseas_base)
        data['deseas_base'] = deseas_base.astype(np.float32)

        # Helpful interaction features
        data['promo_x_mean28'] = data['promo_log'] * np.nan_to_num(data['mean_28'], nan=0.0)
        data['is_all_zero_60'] = (data['zero_rate_60'] >= 0.999).astype(np.float32)
        data['is_all_zero_90'] = (data['zero_rate_90'] >= 0.999).astype(np.float32)

        if pruned:
            data = {k: data[k] for k in PRUNED_FEATURES if k in data}

        X_df = pd.DataFrame(data)
        y = self.Y_raw[t_sel, row_s].astype(np.float32)

        meta = pd.DataFrame(
            {
                'date': self.dates[t_sel],
                'store_nbr': self.series_store_nbr[row_s],
                'family': [self.families[i] for i in self.series_fam_id[row_s]],
                'horizon': np.full(len(row_s), horizon, dtype=np.int16),
                'sales': np.expm1(np.clip(y, 0.0, None)).astype(np.float32),
            }
        )
        return X_df, y, meta
