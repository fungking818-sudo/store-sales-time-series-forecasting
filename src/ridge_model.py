import numpy as np
import pandas as pd
from src.features import WideFeatureStore


def fit_predict_vectorized_ridge(
    fs: WideFeatureStore,
    train_end: pd.Timestamp,
    val_start: pd.Timestamp,
    val_end: pd.Timestamp,
    lookback_days: int = 365,
    halflife_days: float | None = 120.0,
    alpha: float = 10.0,
    drop_eq: bool = True,
    use_fourier: bool = True,
):
    """
    Fits 1,782 weighted Ridge regressions simultaneously (one per store x family series)
    using only dates <= train_end, and predicts val_start..val_end.
    Returns (pred_mat_log of shape (n_val_dates, n_series), val_dates_idx).
    """
    end_idx = fs.date_to_idx[pd.Timestamp(train_end)]
    start_idx = max(0, end_idx - lookback_days + 1)
    tr_idx = np.arange(start_idx, end_idx + 1)

    # Drop earthquake dates if requested
    if drop_eq:
        tr_idx = tr_idx[~fs.is_earthquake_date[tr_idx]]

    v_start_idx = fs.date_to_idx[pd.Timestamp(val_start)]
    v_end_idx = fs.date_to_idx[pd.Timestamp(val_end)]
    va_idx = np.arange(v_start_idx, v_end_idx + 1)

    def _build_design(idx_arr):
        # Common time features (n_t, p_common)
        t_rel = (idx_arr - end_idx).astype(np.float32) / 100.0
        cols = [np.ones(len(idx_arr), dtype=np.float32), t_rel]

        dow = fs.cal['dow'][idx_arr]
        for d in range(1, 7):
            cols.append((dow == d).astype(np.float32))

        cols.append(fs.cal['is_payday'][idx_arr])
        dsp = fs.cal['days_since_payday'][idx_arr]
        cols.append((dsp == 1).astype(np.float32))
        cols.append((dsp == 2).astype(np.float32))
        cols.append(fs.cal['is_month_start'][idx_arr])
        cols.append(fs.cal['is_nat_hol'][idx_arr])
        cols.append(fs.cal['is_nat_add_bridge'][idx_arr])
        cols.append(fs.cal['is_nat_event'][idx_arr])
        cols.append(fs.cal['is_work_day'][idx_arr])

        if use_fourier:
            doy = fs.cal['doy'][idx_arr].astype(np.float32)
            for k in [1, 2, 3]:
                cols.append(np.sin(2.0 * np.pi * k * doy / 365.25).astype(np.float32))
                cols.append(np.cos(2.0 * np.pi * k * doy / 365.25).astype(np.float32))

        X_common = np.stack(cols, axis=1)  # (n_t, p_c)
        return X_common

    Xc_tr = _build_design(tr_idx)
    Xc_va = _build_design(va_idx)

    # Series-specific features: promo_log, promo_is_zero, local/regional holiday
    P_tr = fs.target['promo_log'][tr_idx]            # (n_t, n_s)
    PZ_tr = fs.target['promo_is_zero'][tr_idx]       # (n_t, n_s)
    HL_tr = (fs.target['is_hol_local'][tr_idx] + fs.target['is_hol_regional'][tr_idx]).clip(0, 1)

    P_va = fs.target['promo_log'][va_idx]
    PZ_va = fs.target['promo_is_zero'][va_idx]
    HL_va = (fs.target['is_hol_local'][va_idx] + fs.target['is_hol_regional'][va_idx]).clip(0, 1)

    Y_tr = fs.Y_clean[tr_idx]  # NaN on store_closed / pre_open

    # Time-decay weights
    if halflife_days is not None:
        days_ago = (end_idx - tr_idx).astype(np.float32)
        w_t = np.exp(-np.log(2.0) * days_ago / halflife_days).astype(np.float32)
    else:
        w_t = np.ones(len(tr_idx), dtype=np.float32)

    p_c = Xc_tr.shape[1]
    p = p_c + 3

    # Build full (n_s, n_t, p) design tensor for vectorized batched Ridge solve
    n_t = len(tr_idx)
    n_s = fs.n_series
    X_full = np.empty((n_s, n_t, p), dtype=np.float64)
    X_full[:, :, :p_c] = Xc_tr[None, :, :]
    X_full[:, :, p_c] = P_tr.T
    X_full[:, :, p_c + 1] = PZ_tr.T
    X_full[:, :, p_c + 2] = HL_tr.T

    Y_T = Y_tr.T  # (n_s, n_t)
    valid = ~np.isnan(Y_T)
    Y_clean_0 = np.where(valid, Y_T, 0.0).astype(np.float64)
    W = (valid.astype(np.float64)) * w_t[None, :]  # (n_s, n_t)

    # Weighted X: X_w = X_full * W[:, :, None]
    X_w = X_full * W[:, :, None]
    # Normal equations: (X^T W X + alpha I) beta = X^T W y
    XtWX = np.einsum('stp,stq->spq', X_w, X_full)
    # Do not regularize intercept (index 0) strongly
    reg = np.eye(p, dtype=np.float64) * alpha
    reg[0, 0] = 1e-4
    # Stronger regularization on linear trend if series has short history
    n_eff = valid.sum(axis=1)
    reg_batch = np.broadcast_to(reg, (n_s, p, p)).copy()
    short_mask = n_eff < 140
    reg_batch[short_mask, 1, 1] = alpha * 20.0

    XtWy = np.einsum('stp,st->sp', X_w, Y_clean_0)
    beta = np.linalg.solve(XtWX + reg_batch, XtWy[:, :, None])[:, :, 0]  # (n_s, p)

    # Predict validation window
    n_v = len(va_idx)
    Xv = np.empty((n_s, n_v, p), dtype=np.float64)
    Xv[:, :, :p_c] = Xc_va[None, :, :]
    Xv[:, :, p_c] = P_va.T
    Xv[:, :, p_c + 1] = PZ_va.T
    Xv[:, :, p_c + 2] = HL_va.T

    pred_va = np.einsum('svp,sp->vs', Xv, beta).astype(np.float32)  # (n_v, n_s)

    # Guard unopened store in Fold 4 & brand-new series with < 5 valid obs
    pred_va[:, n_eff < 5] = 0.0
    for j in range(n_s):
        if va_idx[0] < fs.series_store_open_idx[j]:
            closed_v = va_idx < fs.series_store_open_idx[j]
            pred_va[closed_v, j] = 0.0

    return np.clip(pred_va, 0.0, None), va_idx
