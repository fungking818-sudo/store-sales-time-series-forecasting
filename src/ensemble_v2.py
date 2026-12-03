import numpy as np
import pandas as pd
from scipy.optimize import minimize
from src.cv import evaluate_oof, compute_rmsle, FOLDS


def fit_slsqp_weights(P_log: np.ndarray, y_log: np.ndarray) -> np.ndarray:
    k = P_log.shape[1]
    w0 = np.ones(k, dtype=np.float64) / k

    def loss(w):
        p = np.clip(P_log @ w, 0.0, None)
        return float(np.mean((p - y_log) ** 2))

    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0},)
    bounds = [(0.0, 1.0)] * k
    res = minimize(loss, w0, method='SLSQP', bounds=bounds, constraints=cons, options={'maxiter': 500, 'ftol': 1e-10})
    w = np.clip(res.x, 0.0, 1.0)
    w /= np.sum(w)
    return w


def run_ensemble_analysis(path: str = 'src/oof_final.pkl'):
    df = pd.read_pickle(path) if path.endswith('.pkl') else pd.read_parquet(path)
    pred_cols = [c for c in df.columns if c.startswith('pred_')]
    print(f"Loaded {path}: shape={df.shape}, models={pred_cols}\n")

    y_true = df['sales'].to_numpy(dtype=np.float64)
    y_log = np.log1p(np.clip(y_true, 0.0, None))
    P_log = np.column_stack([np.log1p(np.clip(df[c].to_numpy(dtype=np.float64), 0.0, None)) for c in pred_cols])

    print("=== Individual Model OOF Summary ===")
    for i, c in enumerate(pred_cols):
        f_scores = []
        for f_idx in sorted(df['fold'].unique()):
            m = df['fold'].values == f_idx
            f_scores.append(compute_rmsle(y_true[m], df[c].values[m]))
        print(f"  {c:20s}: F1={f_scores[0]:.5f} | F2={f_scores[1]:.5f} | F3={f_scores[2]:.5f} | Mean2017={np.mean(f_scores):.5f}")

    # Correlation matrix in log space
    corr = pd.DataFrame(P_log, columns=[c.replace('pred_', '') for c in pred_cols]).corr()
    print("\n=== OOF Log-Prediction Correlation Matrix ===")
    print(corr.round(4))

    # 1. Global SLSQP + LOFO CV
    folds = sorted(df['fold'].unique())
    lofo_global = np.zeros(len(df), dtype=np.float64)
    fold_ws = []
    for f_out in folds:
        tr_m = df['fold'].values != f_out
        va_m = df['fold'].values == f_out
        w = fit_slsqp_weights(P_log[tr_m], y_log[tr_m])
        fold_ws.append(w)
        lofo_global[va_m] = np.clip(P_log[va_m] @ w, 0.0, None)

    w_full = fit_slsqp_weights(P_log, y_log)
    print("\n=== Full-OOF Global Ensemble Weights ===")
    for c, wi in zip(pred_cols, w_full):
        if wi > 0.001:
            print(f"  {c:20s}: {wi:.4f}")

    df['pred_ens_global_lofo'] = np.expm1(lofo_global)
    print("\n=== LOFO-CV Global Ensemble ===")
    evaluate_oof(df, 'pred_ens_global_lofo', verbose=True)

    # 2. Horizon-Banded SLSQP + LOFO CV (h=1..4, 5..10, 11..16)
    bands = [(1, 4), (5, 10), (11, 16)]
    lofo_banded = np.zeros(len(df), dtype=np.float64)
    for f_out in folds:
        for h_lo, h_hi in bands:
            hm = (df['horizon'].values >= h_lo) & (df['horizon'].values <= h_hi)
            tr_m = (df['fold'].values != f_out) & hm
            va_m = (df['fold'].values == f_out) & hm
            w = fit_slsqp_weights(P_log[tr_m], y_log[tr_m])
            lofo_banded[va_m] = np.clip(P_log[va_m] @ w, 0.0, None)

    df['pred_ens_banded_lofo'] = np.expm1(lofo_banded)
    print("\n=== LOFO-CV Horizon-Banded Ensemble (h=1..4, 5..10, 11..16) ===")
    evaluate_oof(df, 'pred_ens_banded_lofo', verbose=True)

    # Print full-OOF banded weights for inspection
    for h_lo, h_hi in bands:
        hm = (df['horizon'].values >= h_lo) & (df['horizon'].values <= h_hi)
        wb = fit_slsqp_weights(P_log[hm], y_log[hm])
        w_str = ", ".join([f"{c.replace('pred_','')}:{wi:.3f}" for c, wi in zip(pred_cols, wb) if wi > 0.01])
        print(f"  Band h={h_lo}..{h_hi}: {w_str}")

    # 3. Test Dead-Series Zero Post-Processing strictly on CV
    train_raw = pd.read_csv('data/train.csv', parse_dates=['date'])
    for w_days in [90, 120, 180]:
        zero_mask = np.zeros(len(df), dtype=bool)
        for f_out in folds:
            te = FOLDS[f_out - 1]['train_end']
            hist = train_raw[(train_raw['date'] > te - pd.Timedelta(days=w_days)) & (train_raw['date'] <= te)]
            z = hist.groupby(['store_nbr', 'family'])['sales'].sum()
            dead_set = set(z[z == 0].index.tolist())
            fm = df['fold'].values == f_out
            pairs = list(zip(df.loc[fm, 'store_nbr'], df.loc[fm, 'family']))
            zero_mask[fm] = [p in dead_set for p in pairs]
        p_pp = np.where(zero_mask, 0.0, df['pred_ens_banded_lofo'].values)
        f_scores = [compute_rmsle(y_true[df['fold'] == f_out], p_pp[df['fold'] == f_out]) for f_out in folds]
        print(f"  Dead-series {w_days}d zero rule ({zero_mask.sum()} rows): F1={f_scores[0]:.5f} F2={f_scores[1]:.5f} F3={f_scores[2]:.5f} Mean={np.mean(f_scores):.5f}")


if __name__ == '__main__':
    run_ensemble_analysis()
