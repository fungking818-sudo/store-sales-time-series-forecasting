import ast
import json
from pathlib import Path
import nbformat as nbf


def _strip_local_imports(code: str) -> str:
    lines = []
    for ln in code.splitlines():
        s = ln.strip()
        if s.startswith('from src.') or s.startswith('import src.'):
            continue
        lines.append(ln)
    return '\n'.join(lines).strip() + '\n'


def build_wip_notebook():
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        """# Store Sales - Time Series Forecasting (WIP Snapshot)

> **Trạng thái:** Bản xuất dở dang (**Work-In-Progress Snapshot**) — đã hoàn chỉnh phần Feature Engineering ma trận rộng không rò rỉ dữ liệu, mô hình Recursive 1-Step-Ahead, mô hình Direct Multi-Horizon, Vectorized Hybrid Ridge, bộ khung 3-Fold Out-of-Time CV (2017), và khung tối ưu Ensemble SLSQP.
>
> **Xem lộ trình chi tiết các bước tiếp theo (áp dụng `/agy-orchestrator`) để đưa RMSLE từ `0.37951` xuống `0.36xxx`:** [`PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md`](./PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md).

## Kết quả Benchmark đã kiểm chứng (Leak-Free Fixed-Iteration CV 2017)

| Mô hình / Thử nghiệm | Fold 1 (`07-31..08-15`) | Fold 2 (`07-15..07-30`) | Fold 3 (`06-29..07-14`) | Mean 2017 (F1–F3) | Ghi chú |
|---|---:|---:|---:|---:|---|
| `Hybrid-Ridge (lb=540, hl=150)` | 0.43618 | 0.40488 | 0.39424 | 0.41177 | Vectorized 1,782 series (<1s/fold) |
| `Dir-XGB-GPU (lb=240)` | 0.40901 | 0.38715 | 0.36806 | 0.38807 | Thiếu lịch sử tháng 8 năm trước |
| `Dir-XGB-GPU (lb=450, hl=240)` | 0.39642 | 0.38597 | 0.36805 | 0.38348 | Có tháng 8/2016 |
| `Dir-XGB-GPU (lb=900, hl=240)` | 0.38779 | 0.38336 | 0.36753 | 0.37956 | Fold 4 open-store-days: `0.38062` |
| `Rec-Blend (XGB+LGB+CB, lb=950)` | 0.38728 | 0.38541 | **0.36585** | **0.37951** | Bổ trợ mạnh với `Dir-XGB` |
| `Rec-LGBM (lb=950, max_bin=127)` | 0.38654 | 0.38766 | 0.36799 | 0.38073 | Mạnh nhất trên Fold 1 trong nhóm đơn lẻ |
| `Dir-XGB (lb=950, pruned)` | 0.39247 | **0.38265** | 0.36788 | 0.38100 | Mạnh nhất trên Fold 2 |
| `Rec-XGB + Dir-XGB (lb=1216, 50/50)` | **0.38628** | — | — | — | Probe Fold 1 (`task-250`) |
"""
    ))

    # Cell 1: Imports & Environment Detection
    cells.append(nbf.v4.new_code_cell(
        """import os
import gc
import time
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.optimize import minimize

import lightgbm as lgb
import xgboost as xgb
import catboost as cb

KAGGLE_INPUT = '/kaggle/input/store-sales-time-series-forecasting'
DATA_DIR = KAGGLE_INPUT if os.path.exists(KAGGLE_INPUT) else './data'
IS_KAGGLE = os.path.exists(KAGGLE_INPUT)

def _has_cuda():
    try:
        X_tmp = np.random.randn(64, 4).astype(np.float32)
        y_tmp = np.random.randn(64).astype(np.float32)
        xgb.XGBRegressor(n_estimators=2, tree_method='hist', device='cuda').fit(X_tmp, y_tmp)
        return True
    except Exception:
        return False

USE_GPU = _has_cuda()
print(f"DATA_DIR={DATA_DIR} | IS_KAGGLE={IS_KAGGLE} | USE_GPU={USE_GPU}")
"""
    ))

    # Cell 2: CV Harness
    cells.append(nbf.v4.new_markdown_cell("## 1. Thiết lập Cross-Validation Out-of-Time (16 ngày khớp tập Test)"))
    cv_code = _strip_local_imports(Path('src/cv.py').read_text(encoding='utf-8'))
    cells.append(nbf.v4.new_code_cell(cv_code))

    # Cell 3: WideFeatureStore
    cells.append(nbf.v4.new_markdown_cell(
        "## 2. Feature Engineering Ma Trận Rộng Không Rò Rỉ (`WideFeatureStore`)\n"
        "- Khử mùa vụ theo thứ nhân quả (`Y_deseas`) để triệt tiêu thiên lệch ngày gốc `train_end`.\n"
        "- Làm sạch ngày đóng cửa (`Dec 25`, `Jan 1`, ngày doanh số cửa hàng = 0) trước khi tính rolling/EWM.\n"
        "- Đặc trưng Croston cho nhóm hàng bán thưa (`LINGERIE`, `GROCERY II`, `HARDWARE`, `CELEBRATION`), lịch trả lương Ecuador (ngày 15 & cuối tháng), ngày lễ chuẩn hóa `transferred`, `payday_lift_150`, `promo_lift_180`, và nhảy vọt mùa vụ YoY (`SCHOOL AND OFFICE SUPPLIES`)."
    ))
    feat_code = _strip_local_imports(Path('src/features.py').read_text(encoding='utf-8'))
    cells.append(nbf.v4.new_code_cell(feat_code))

    # Cell 4: RecursiveDatasetBuilder
    cells.append(nbf.v4.new_markdown_cell("## 3. Mô hình Dự Báo Đệ Quy 1-Bước (`RecursiveDatasetBuilder`)"))
    rec_code = _strip_local_imports(Path('src/recursive.py').read_text(encoding='utf-8'))
    cells.append(nbf.v4.new_code_cell(rec_code))

    # Cell 5: Vectorized Hybrid Ridge
    cells.append(nbf.v4.new_markdown_cell("## 4. Vectorized Per-Series Hybrid Ridge"))
    ridge_code = _strip_local_imports(Path('src/ridge_model.py').read_text(encoding='utf-8'))
    cells.append(nbf.v4.new_code_cell(ridge_code))

    # Cell 6: Direct helpers & Ensemble utilities
    cells.append(nbf.v4.new_markdown_cell("## 5. Hàm tạo dữ liệu Direct Multi-Horizon & Tối ưu Ensemble SLSQP"))
    ablation_code = _strip_local_imports(Path('src/ablation.py').read_text(encoding='utf-8'))
    # Keep only helper functions from ablation.py (strip __main__ block)
    ablation_head = ablation_code.split("if __name__ == '__main__':")[0].strip()
    ens_code = _strip_local_imports(Path('src/ensemble_v2.py').read_text(encoding='utf-8'))
    ens_head = ens_code.split("if __name__ == '__main__':")[0].strip()
    cells.append(nbf.v4.new_code_cell(ablation_head + "\n\n" + ens_head))

    # Cell 7: Training & Inference Template (ready for execution / extension)
    cells.append(nbf.v4.new_markdown_cell(
        "## 6. Khung Huấn Luyện 3-Fold CV & Dự Báo Tập Test (WIP — Chưa chạy huấn luyện đầy đủ)\n"
        "> Đặt `RUN_PIPELINE = True` khi sẵn sàng chạy huấn luyện đầy đủ trên Kaggle hoặc máy cục bộ theo kế hoạch ở [`PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md`](./PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md)."
    ))
    cells.append(nbf.v4.new_code_cell(
        """RUN_PIPELINE = False  # Chuyển thành True để chạy toàn bộ CV + Retrain

if RUN_PIPELINE:
    fs = WideFeatureStore(DATA_DIR)
    rec_builder = RecursiveDatasetBuilder(fs)
    xgb_device = 'cuda' if USE_GPU else 'cpu'
    cb_task = 'GPU' if USE_GPU else 'CPU'

    # Tham chiếu src/train_v2.py và PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md cho vòng lặp huấn luyện CV & Retrain đầy đủ
    print("FeatureStore & RecursiveDatasetBuilder initialized:", fs.Y_clean.shape)
    if IS_KAGGLE:
        print("Ready to train and export submission.csv on Kaggle.")
else:
    print("WIP Snapshot mode: RUN_PIPELINE=False. Xem PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md để chạy tiếp các bước đạt 0.36xxx RMSLE.")
"""
    ))

    nb['cells'] = cells
    nb['metadata'] = {
        'kernelspec': {
            'display_name': 'Python 3',
            'language': 'python',
            'name': 'python3',
        },
        'language_info': {
            'name': 'python',
            'version': '3.12',
        },
    }

    out_path = Path('store_sales_forecasting_wip.ipynb')
    nbf.write(nb, out_path)

    # Validate JSON & Python AST syntax of every code cell
    nb_loaded = nbf.read(out_path, as_version=4)
    nbf.validate(nb_loaded)
    code_cells = [c for c in nb_loaded.cells if c.cell_type == 'code']
    for idx, c in enumerate(code_cells, 1):
        ast.parse(c.source)
    print(f"Exported and validated {out_path} ({out_path.stat().st_size} bytes, {len(nb_loaded.cells)} cells, {len(code_cells)} code cells AST-OK)")


if __name__ == '__main__':
    build_wip_notebook()
