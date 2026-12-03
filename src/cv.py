import numpy as np
import pandas as pd

FOLDS = [
    {
        'name': 'Fold1_2017-07-31_to_08-15',
        'train_end': pd.Timestamp('2017-07-30'),
        'val_start': pd.Timestamp('2017-07-31'),
        'val_end': pd.Timestamp('2017-08-15'),
    },
    {
        'name': 'Fold2_2017-07-15_to_07-30',
        'train_end': pd.Timestamp('2017-07-14'),
        'val_start': pd.Timestamp('2017-07-15'),
        'val_end': pd.Timestamp('2017-07-30'),
    },
    {
        'name': 'Fold3_2017-06-29_to_07-14',
        'train_end': pd.Timestamp('2017-06-28'),
        'val_start': pd.Timestamp('2017-06-29'),
        'val_end': pd.Timestamp('2017-07-14'),
    },
    {
        'name': 'Fold4_2016-08-16_to_08-31',
        'train_end': pd.Timestamp('2016-08-15'),
        'val_start': pd.Timestamp('2016-08-16'),
        'val_end': pd.Timestamp('2016-08-31'),
    },
]

TEST_WINDOW = {
    'name': 'Test_2017-08-16_to_08-31',
    'train_end': pd.Timestamp('2017-08-15'),
    'val_start': pd.Timestamp('2017-08-16'),
    'val_end': pd.Timestamp('2017-08-31'),
}


def compute_rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_t = np.clip(np.asarray(y_true, dtype=np.float64), 0.0, None)
    y_p = np.clip(np.asarray(y_pred, dtype=np.float64), 0.0, None)
    return float(np.sqrt(np.mean((np.log1p(y_p) - np.log1p(y_t)) ** 2)))


def compute_rmsle_log(z_true: np.ndarray, z_pred: np.ndarray) -> float:
    z_p = np.clip(np.asarray(z_pred, dtype=np.float64), 0.0, None)
    z_t = np.asarray(z_true, dtype=np.float64)
    return float(np.sqrt(np.mean((z_p - z_t) ** 2)))


def evaluate_oof(oof_df: pd.DataFrame, pred_col: str = 'pred', verbose: bool = True) -> dict:
    """
    oof_df must contain: ['fold', 'date', 'horizon', 'store_nbr', 'family', 'sales', pred_col]
    """
    fold_scores = {}
    for f_idx, f in enumerate(FOLDS, 1):
        sub = oof_df[oof_df['fold'] == f_idx]
        if len(sub) == 0:
            continue
        fold_scores[f'fold{f_idx}'] = compute_rmsle(sub['sales'].values, sub[pred_col].values)

    s2017 = [fold_scores[k] for k in ['fold1', 'fold2', 'fold3'] if k in fold_scores]
    s_all = [fold_scores[k] for k in ['fold1', 'fold2', 'fold3', 'fold4'] if k in fold_scores]
    mean_2017 = float(np.mean(s2017)) if s2017 else np.nan
    mean_4fold = float(np.mean(s_all)) if s_all else np.nan

    res = {
        **fold_scores,
        'mean_2017': mean_2017,
        'mean_4fold': mean_4fold,
    }

    if verbose:
        print(
            f"CV Summary | F1={fold_scores.get('fold1', np.nan):.5f} | "
            f"F2={fold_scores.get('fold2', np.nan):.5f} | "
            f"F3={fold_scores.get('fold3', np.nan):.5f} | "
            f"F4(Aug16)={fold_scores.get('fold4', np.nan):.5f} | "
            f"Mean2017={mean_2017:.5f} | Mean4F={mean_4fold:.5f}"
        )
        # Per-horizon on 2017 folds
        sub17 = oof_df[oof_df['fold'].isin([1, 2, 3])].copy()
        if len(sub17) > 0:
            sub17['sq_log_err'] = (
                np.log1p(np.clip(sub17[pred_col].values, 0.0, None))
                - np.log1p(np.clip(sub17['sales'].values, 0.0, None))
            ) ** 2
            h_err = np.sqrt(sub17.groupby('horizon')['sq_log_err'].mean())
            print("2017 Per-Horizon RMSLE:", " ".join([f"h{int(k)}:{v:.4f}" for k, v in h_err.items()]))
            fam_err = np.sqrt(sub17.groupby('family')['sq_log_err'].mean()).sort_values(ascending=False)
            print("2017 Top-10 Worst Families:")
            for fam, val in fam_err.head(10).items():
                print(f"  {fam:30s}: {val:.5f}")

    return res
