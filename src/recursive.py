import numpy as np
import pandas as pd
from src.features import WideFeatureStore, _shift_2d

REC_CAT_COLS = ['store_nbr', 'family_id', 'city_id', 'state_id', 'type_id', 'cluster', 'dow']


def _group_mean_1d(vec: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    out = np.empty_like(vec, dtype=np.float32)
    for g in np.unique(group_ids):
        m = group_ids == g
        with np.errstate(all='ignore'):
            val = np.nanmean(vec[m])
        out[m] = val
    return out


class RecursiveDatasetBuilder:
    """
    1-Step-Ahead Recursive Forecaster Feature Builder.
    During training, builds exact 1-step-ahead (t-1 -> t) features across 100% of dates.
    Slow structural features (zero_rate, croston, payday_lift, promo_lift, transactions)
    are indexed at t - 16 so they remain 100% available and distribution-matched
    across the entire 16-day recursive rollout!
    """

    def __init__(self, fs: WideFeatureStore):
        self.fs = fs
        self.cf_id = fs.series_cluster.astype(np.int32) * 100 + fs.series_fam_id.astype(np.int32)
        # Precompute exact daily lags 3, 4, 5 for 1-step training (lags 1, 2, 6, 7 already exist)
        self.y_lag3 = _shift_2d(fs.Y_clean, 2)  # indexed at t-1 => t-3
        self.y_lag4 = _shift_2d(fs.Y_clean, 3)  # indexed at t-1 => t-4
        self.y_lag5 = _shift_2d(fs.Y_clean, 4)  # indexed at t-1 => t-5

    def build_train(self, lookback_days: int, train_end: pd.Timestamp, drop_eq: bool = True):
        fs = self.fs
        start_ts = max(pd.Timestamp('2013-01-01') + pd.Timedelta(days=32), train_end - pd.Timedelta(days=lookback_days - 1))
        dates = pd.date_range(start_ts, train_end, freq='D')
        dates = dates[~((dates.month == 12) & (dates.day == 25))]
        t_idx = np.array([fs.date_to_idx[d] for d in dates], dtype=np.int32)

        mask = (~fs.pre_open_mat[t_idx]) & (~fs.store_closed_mat[t_idx])
        if drop_eq:
            mask &= ~fs.is_earthquake_date[t_idx][:, None]

        row_t, row_s = np.where(mask)
        t_sel = t_idx[row_t]
        d1_sel = t_sel - 1
        d7_sel = t_sel - 7
        d16_sel = t_sel - 16

        data = {}
        # Static identifiers
        data['store_nbr'] = fs.series_store_nbr[row_s]
        data['family_id'] = fs.series_fam_id[row_s]
        data['city_id'] = fs.series_city_id[row_s]
        data['state_id'] = fs.series_state_id[row_s]
        data['type_id'] = fs.series_type_id[row_s]
        data['cluster'] = fs.series_cluster[row_s]
        data['store_age_days'] = np.clip(t_sel - fs.series_store_open_idx[row_s], -100, 2000).astype(np.float32)

        # Exact 1..7 lags (via d1_sel = t-1)
        data['lag_1'] = fs.origin['y_d0_lag0'][d1_sel, row_s]
        data['lag_2'] = fs.origin['y_d0_lag1'][d1_sel, row_s]
        data['lag_3'] = self.y_lag3[d1_sel, row_s]
        data['lag_4'] = self.y_lag4[d1_sel, row_s]
        data['lag_5'] = self.y_lag5[d1_sel, row_s]
        data['lag_6'] = fs.origin['y_d0_lag6'][d1_sel, row_s] - 0.0
        # Wait: origin['y_d0_lag6'] is shift(Yc, 6) so at d1_sel = t-1 it is t-7! Let's keep lag_6 = Yc[t-6], lag_7 = Yc[t-7]
        data['lag_6'] = fs.Y_clean[t_sel - 6, row_s]
        data['lag_7'] = fs.Y_clean[t_sel - 7, row_s]
        data['lag_14'] = fs.Y_clean[t_sel - 14, row_s]
        data['lag_21'] = fs.Y_clean[t_sel - 21, row_s]
        data['lag_28'] = fs.Y_clean[t_sel - 28, row_s]
        data['lag_30'] = fs.Y_clean[t_sel - 30, row_s]
        data['lag_31'] = fs.Y_clean[t_sel - 31, row_s]

        # Dynamic rolling & EWM stats as of t-1
        for k in ['mean_3', 'mean_7', 'mean_14', 'mean_28', 'mean_60', 'median_7', 'median_28', 'std_7', 'std_28', 'ewm_3', 'ewm_7', 'ewm_14', 'ewm_28']:
            data[k] = fs.origin[k][d1_sel, row_s]
        data['trend_7_28'] = data['mean_7'] - data['mean_28']
        data['accel_3_7'] = data['mean_3'] - data['mean_7']

        # Dynamic DOW-deseasonalized features as of t-1
        for k in ['deseas_d0_lag0', 'deseas_ewm_3', 'deseas_ewm_7', 'deseas_ewm_14', 'deseas_trend_3_14']:
            data[k] = fs.origin[k][d1_sel, row_s]

        # Dynamic same-DOW stats as of t-7
        for k in ['dow_mean_2w', 'dow_mean_4w', 'dow_mean_8w', 'dow_mean_12w', 'dow_mean_20w', 'dow_median_4w', 'dow_median_8w', 'dow_std_8w', 'dow_ewm_4w']:
            data[k] = fs.dow_mat[k][d7_sel, row_s]
        data['dow_effect_8w'] = data['dow_mean_8w'] - data['mean_28']

        # Dynamic hierarchical stats as of t-1 / t-7
        data['fam_mean_3'] = fs.origin['fam_mean_3'][d1_sel, row_s]
        data['fam_mean_7'] = fs.origin['fam_mean_7'][d1_sel, row_s]
        data['fam_mean_28'] = fs.origin['fam_mean_28'][d1_sel, row_s]
        data['fam_dow_mean_8w'] = fs.dow_mat['fam_dow_mean_8w'][d7_sel, row_s]
        data['store_mean_7'] = fs.origin['store_mean_7'][d1_sel, row_s]
        data['store_mean_28'] = fs.origin['store_mean_28'][d1_sel, row_s]
        data['cf_dow_mean_4w'] = fs.dow_mat['cf_dow_mean_4w'][d7_sel, row_s]

        # Slow structural features pinned at d16_sel = t-16 (always <= train_end in 16-day rollout!)
        for k in ['mean_140', 'zero_rate_28', 'zero_rate_60', 'zero_rate_90', 'days_since_last_sale',
                  'nz_mean_28', 'croston_pred_28', 'croston_pred_60', 'payday_lift_150', 'promo_lift_180',
                  'trans_mean_7', 'trans_mean_28', 'fam_active_days']:
            data[k] = fs.origin[k][d16_sel, row_s]
        data['dow_nz_rate_8w'] = fs.dow_mat['dow_nz_rate_8w'][t_sel - 21, row_s]
        data['dow_croston_8w'] = fs.dow_mat['dow_croston_8w'][t_sel - 21, row_s]

        # Target-date known-in-advance features
        for k in ['dow', 'dom', 'doy', 'month', 'is_weekend', 'is_month_start', 'is_month_end',
                  'is_payday', 'days_since_payday', 'days_to_payday', 'is_post_payday_1_3',
                  'sin_doy', 'cos_doy', 'oil', 'oil_diff_28',
                  'is_work_day', 'is_nat_hol', 'is_nat_add_bridge', 'is_nat_event', 'days_to_nat_hol']:
            data[k] = fs.cal[k][t_sel]

        for k in ['is_hol_any', 'hol_lag1', 'hol_lead1',
                  'promo_raw', 'promo_log', 'promo_is_zero', 'promo_lag_1', 'promo_lag_7', 'promo_lead_1',
                  'promo_roll7_mean', 'promo_roll28_mean', 'promo_diff_roll28', 'promo_spike_ratio',
                  'promo_store_sum_log', 'promo_fam_mean_log', 'promo_fam_diff_28',
                  'yoy_364', 'yoy_365', 'yoy_roll7_364', 'yoy_sf_seasonal_jump',
                  'yoy_fam_roll7_364', 'yoy_fam_seasonal_jump']:
            data[k] = fs.target[k][t_sel, row_s]

        data['yoy_projected_level'] = data['mean_28'] + data['yoy_sf_seasonal_jump']
        data['yoy_fam_projected'] = data['mean_28'] + data['yoy_fam_seasonal_jump']
        data['promo_x_mean28'] = data['promo_log'] * np.nan_to_num(data['mean_28'], nan=0.0)

        deseas_base = data['deseas_ewm_14'] + np.nan_to_num(data['dow_effect_8w'], nan=0.0)
        deseas_base = np.where(np.isnan(deseas_base), data['ewm_14'] + np.nan_to_num(data['dow_effect_8w'], nan=0.0), deseas_base)
        deseas_base = np.where(data['store_age_days'] < 0, 0.0, deseas_base)
        data['deseas_base'] = deseas_base.astype(np.float32)

        X_df = pd.DataFrame(data)
        for c in REC_CAT_COLS:
            X_df[c] = pd.Categorical(X_df[c], categories=fs.cat_categories[c])
        y = fs.Y_raw[t_sel, row_s].astype(np.float32)
        return X_df, y, fs.dates[t_sel]

    def rollout_16d(self, models_with_weights, train_end: pd.Timestamp, train_cols: list[str]):
        """
        Rolls forward 16 days (step = 1..16) from train_end using a list of
        (model, weight, is_catboost, is_resid) tuples.
        Returns DataFrame ['date', 'horizon', 'store_nbr', 'family', 'sales', 'pred'].
        """
        fs = self.fs
        end_idx = fs.date_to_idx[pd.Timestamp(train_end)]
        n_s = fs.n_series

        # Working sales buffer up to end_idx + 16
        Y_work = fs.Y_clean[: end_idx + 17].copy()
        Yd_work = fs.Y_deseas[: end_idx + 17].copy()

        # Maintain incremental EWMs initialized at end_idx
        ewm_cur = {hl: fs.origin[f'ewm_{hl}'][end_idx].copy() for hl in [3, 7, 14, 28]}
        deseas_ewm_cur = {hl: fs.origin[f'deseas_ewm_{hl}'][end_idx].copy() for hl in [3, 7, 14]}

        # Maintain 7 separate DOW EWM states (indexed by calendar dow of the row)
        dow_ewm_cur = np.zeros((7, n_s), dtype=np.float32)
        for offset in range(7):
            ri = end_idx - offset
            d_val = fs.cal['dow'][ri]
            dow_ewm_cur[d_val] = fs.dow_mat['dow_ewm_4w'][ri].copy()

        alpha_ewm = {hl: 1.0 - 0.5 ** (1.0 / hl) for hl in [3, 7, 14, 28]}
        alpha_dow = 1.0 - 0.5 ** (1.0 / 4.0)

        out_rows = []
        row_s = np.arange(n_s, dtype=np.int32)

        for step in range(1, 17):
            ti = end_idx + step
            d1 = ti - 1
            d7 = ti - 7
            # Pin structural features strictly <= end_idx
            d_struct = min(ti - 16, end_idx)
            d_struct_dow = min(ti - 21, end_idx)

            data = {}
            data['store_nbr'] = fs.series_store_nbr
            data['family_id'] = fs.series_fam_id
            data['city_id'] = fs.series_city_id
            data['state_id'] = fs.series_state_id
            data['type_id'] = fs.series_type_id
            data['cluster'] = fs.series_cluster
            data['store_age_days'] = np.clip(ti - fs.series_store_open_idx, -100, 2000).astype(np.float32)

            data['lag_1'] = Y_work[ti - 1]
            data['lag_2'] = Y_work[ti - 2]
            data['lag_3'] = Y_work[ti - 3]
            data['lag_4'] = Y_work[ti - 4]
            data['lag_5'] = Y_work[ti - 5]
            data['lag_6'] = Y_work[ti - 6]
            data['lag_7'] = Y_work[ti - 7]
            data['lag_14'] = Y_work[ti - 14]
            data['lag_21'] = Y_work[ti - 21]
            data['lag_28'] = Y_work[ti - 28]
            data['lag_30'] = Y_work[ti - 30]
            data['lag_31'] = Y_work[ti - 31]

            with np.errstate(all='ignore'):
                data['mean_3'] = np.nanmean(Y_work[ti - 3 : ti], axis=0).astype(np.float32)
                data['mean_7'] = np.nanmean(Y_work[ti - 7 : ti], axis=0).astype(np.float32)
                data['mean_14'] = np.nanmean(Y_work[ti - 14 : ti], axis=0).astype(np.float32)
                data['mean_28'] = np.nanmean(Y_work[ti - 28 : ti], axis=0).astype(np.float32)
                data['mean_60'] = np.nanmean(Y_work[ti - 60 : ti], axis=0).astype(np.float32)
                data['median_7'] = np.nanmedian(Y_work[ti - 7 : ti], axis=0).astype(np.float32)
                data['median_28'] = np.nanmedian(Y_work[ti - 28 : ti], axis=0).astype(np.float32)
                data['std_7'] = np.nanstd(Y_work[ti - 7 : ti], axis=0, ddof=1).astype(np.float32)
                data['std_28'] = np.nanstd(Y_work[ti - 28 : ti], axis=0, ddof=1).astype(np.float32)

            for hl in [3, 7, 14, 28]:
                data[f'ewm_{hl}'] = ewm_cur[hl]
            data['trend_7_28'] = data['mean_7'] - data['mean_28']
            data['accel_3_7'] = data['mean_3'] - data['mean_7']

            data['deseas_d0_lag0'] = Yd_work[d1]
            for hl in [3, 7, 14]:
                data[f'deseas_ewm_{hl}'] = deseas_ewm_cur[hl]
            data['deseas_trend_3_14'] = data['deseas_ewm_3'] - data['deseas_ewm_14']

            # Same-DOW slices ending at d7 = ti - 7
            with np.errstate(all='ignore'):
                data['dow_mean_2w'] = np.nanmean(Y_work[[ti - 7, ti - 14]], axis=0).astype(np.float32)
                data['dow_mean_4w'] = np.nanmean(Y_work[[ti - 7*k for k in range(1, 5)]], axis=0).astype(np.float32)
                dow_8_arr = Y_work[[ti - 7*k for k in range(1, 9)]]
                data['dow_mean_8w'] = np.nanmean(dow_8_arr, axis=0).astype(np.float32)
                data['dow_mean_12w'] = np.nanmean(Y_work[[ti - 7*k for k in range(1, 13)]], axis=0).astype(np.float32)
                data['dow_mean_20w'] = np.nanmean(Y_work[[ti - 7*k for k in range(1, 21)]], axis=0).astype(np.float32)
                data['dow_median_4w'] = np.nanmedian(Y_work[[ti - 7*k for k in range(1, 5)]], axis=0).astype(np.float32)
                data['dow_median_8w'] = np.nanmedian(dow_8_arr, axis=0).astype(np.float32)
                data['dow_std_8w'] = np.nanstd(dow_8_arr, axis=0, ddof=1).astype(np.float32)

            cur_dow = int(fs.cal['dow'][ti])
            data['dow_ewm_4w'] = dow_ewm_cur[cur_dow]
            data['dow_effect_8w'] = data['dow_mean_8w'] - data['mean_28']

            # Hierarchical dynamic aggregations
            data['fam_mean_3'] = _group_mean_1d(data['mean_3'], fs.series_fam_id)
            data['fam_mean_7'] = _group_mean_1d(data['mean_7'], fs.series_fam_id)
            data['fam_mean_28'] = _group_mean_1d(data['mean_28'], fs.series_fam_id)
            data['fam_dow_mean_8w'] = _group_mean_1d(data['dow_mean_8w'], fs.series_fam_id)
            data['store_mean_7'] = _group_mean_1d(data['mean_7'], fs.series_store_nbr)
            data['store_mean_28'] = _group_mean_1d(data['mean_28'], fs.series_store_nbr)
            data['cf_dow_mean_4w'] = _group_mean_1d(data['dow_mean_4w'], self.cf_id)

            # Structural features pinned <= end_idx
            for k in ['mean_140', 'zero_rate_28', 'zero_rate_60', 'zero_rate_90', 'days_since_last_sale',
                      'nz_mean_28', 'croston_pred_28', 'croston_pred_60', 'payday_lift_150', 'promo_lift_180',
                      'trans_mean_7', 'trans_mean_28', 'fam_active_days']:
                data[k] = fs.origin[k][d_struct]
            data['dow_nz_rate_8w'] = fs.dow_mat['dow_nz_rate_8w'][d_struct_dow]
            data['dow_croston_8w'] = fs.dow_mat['dow_croston_8w'][d_struct_dow]

            # Known target-date features
            for k in ['dow', 'dom', 'doy', 'month', 'is_weekend', 'is_month_start', 'is_month_end',
                      'is_payday', 'days_since_payday', 'days_to_payday', 'is_post_payday_1_3',
                      'sin_doy', 'cos_doy', 'oil', 'oil_diff_28',
                      'is_work_day', 'is_nat_hol', 'is_nat_add_bridge', 'is_nat_event', 'days_to_nat_hol']:
                data[k] = np.full(n_s, fs.cal[k][ti], dtype=fs.cal[k].dtype)

            for k in ['is_hol_any', 'hol_lag1', 'hol_lead1',
                      'promo_raw', 'promo_log', 'promo_is_zero', 'promo_lag_1', 'promo_lag_7', 'promo_lead_1',
                      'promo_roll7_mean', 'promo_roll28_mean', 'promo_diff_roll28', 'promo_spike_ratio',
                      'promo_store_sum_log', 'promo_fam_mean_log', 'promo_fam_diff_28',
                      'yoy_364', 'yoy_365', 'yoy_roll7_364', 'yoy_sf_seasonal_jump',
                      'yoy_fam_roll7_364', 'yoy_fam_seasonal_jump']:
                if k == 'promo_lead_1' and step == 16:
                    data[k] = fs.target['promo_log'][ti]
                else:
                    data[k] = fs.target[k][ti]

            data['yoy_projected_level'] = data['mean_28'] + data['yoy_sf_seasonal_jump']
            data['yoy_fam_projected'] = data['mean_28'] + data['yoy_fam_seasonal_jump']
            data['promo_x_mean28'] = data['promo_log'] * np.nan_to_num(data['mean_28'], nan=0.0)

            deseas_base = data['deseas_ewm_14'] + np.nan_to_num(data['dow_effect_8w'], nan=0.0)
            deseas_base = np.where(np.isnan(deseas_base), data['ewm_14'] + np.nan_to_num(data['dow_effect_8w'], nan=0.0), deseas_base)
            deseas_base = np.where(data['store_age_days'] < 0, 0.0, deseas_base)
            data['deseas_base'] = deseas_base.astype(np.float32)

            X_step = pd.DataFrame({k: data[k] for k in train_cols})
            X_step_cat = X_step.copy()
            for c in REC_CAT_COLS:
                X_step_cat[c] = pd.Categorical(X_step_cat[c], categories=fs.cat_categories[c])
            X_step_cb = X_step.copy()
            for c in REC_CAT_COLS:
                X_step_cb[c] = X_step_cb[c].astype(np.int32)

            # Predict weighted ensemble for this step (or individual dict if single model)
            p_blend = np.zeros(n_s, dtype=np.float32)
            for model, w, is_cb, is_res in models_with_weights:
                Xin = X_step_cb if is_cb else X_step_cat
                p = model.predict(Xin).astype(np.float32)
                if is_res:
                    p = p + data['deseas_base']
                p = np.clip(p, 0.0, None)
                p = np.where(data['store_age_days'] < 0, 0.0, p)
                p_blend += w * p

            # Feed blended prediction into Y_work[ti] and update EWMs for step + 1
            Y_work[ti] = p_blend
            with np.errstate(all='ignore'):
                mean_56_prev = np.nanmean(Y_work[ti - 7 - 56 + 1 : ti - 7 + 1], axis=0).astype(np.float32)
                dow_8_prev = np.nanmean(Y_work[[ti - 7 * k for k in range(1, 9)]], axis=0).astype(np.float32)
            dow_eff_prev = np.nan_to_num(dow_8_prev - mean_56_prev, nan=0.0)
            Yd_work[ti] = p_blend - dow_eff_prev

            for hl in [3, 7, 14, 28]:
                a = alpha_ewm[hl]
                prev = ewm_cur[hl]
                ewm_cur[hl] = np.where(np.isnan(prev), p_blend, a * p_blend + (1.0 - a) * prev).astype(np.float32)
            for hl in [3, 7, 14]:
                a = alpha_ewm[hl]
                prev = deseas_ewm_cur[hl]
                deseas_ewm_cur[hl] = np.where(np.isnan(prev), Yd_work[ti], a * Yd_work[ti] + (1.0 - a) * prev).astype(np.float32)
            prev_dow = dow_ewm_cur[cur_dow]
            dow_ewm_cur[cur_dow] = np.where(np.isnan(prev_dow), p_blend, alpha_dow * p_blend + (1.0 - alpha_dow) * prev_dow).astype(np.float32)

            y_true = np.expm1(np.clip(fs.Y_raw[ti], 0.0, None)) if ti <= fs.train_end_idx else np.full(n_s, np.nan, dtype=np.float32)
            out_rows.append(pd.DataFrame({
                'date': fs.dates[ti],
                'horizon': step,
                'store_nbr': fs.series_store_nbr,
                'family': [fs.families[i] for i in fs.series_fam_id],
                'sales': y_true,
                'pred_log': p_blend,
                'pred': np.expm1(p_blend),
            }))

        return pd.concat(out_rows, ignore_index=True)
