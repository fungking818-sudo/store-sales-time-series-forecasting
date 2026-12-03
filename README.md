# Store Sales - Time Series Forecasting (WIP + `/agy-orchestrator` Plan)

Dự án giải bài toán Kaggle **Store Sales - Time Series Forecasting** (Corporación Favorita, Ecuador) sử dụng kiến trúc lai đa mô hình:
- **Wide-Matrix Feature Engineering (`src/features.py`)**: khử mùa vụ theo thứ nhân quả (`Y_deseas`), xử lý ngày đóng cửa/trước khai trương, Croston intermittency, Ecuador paydays, chuẩn hóa ngày lễ `transferred`, độ co giãn khuyến mãi, và nhảy vọt mùa vụ YoY (`SCHOOL AND OFFICE SUPPLIES`).
- **Multi-Paradigm Modeling**:
  - Recursive 1-Step-Ahead (`src/recursive.py`): XGBoost GPU, LightGBM, CatBoost GPU + Joint Blended Rollout.
  - Direct Multi-Horizon (`src/ablation.py`, `src/train_v2.py`): XGBoost GPU, Residual XGBoost, CatBoost GPU.
  - Vectorized Per-Series Hybrid Ridge (`src/ridge_model.py`).
- **CV & Ensemble (`src/cv.py`, `src/ensemble_v2.py`)**: 3-Fold Out-of-Time 2017 CV (khớp chính xác 16 ngày test) + SLSQP tối ưu trọng số có kiểm chứng Leave-One-Fold-Out (LOFO).

## Hiện trạng & Tài liệu chính
- Notebook WIP tự chứa (đã kiểm tra cú pháp): [`store_sales_forecasting_wip.ipynb`](./store_sales_forecasting_wip.ipynb)
- Kế hoạch chi tiết các bước tiếp theo (áp dụng `/agy-orchestrator`) để đạt **0.36xxx RMSLE**: [`PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md`](./PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md)

## Thiết lập môi trường nhanh
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
```
Tải bộ dữ liệu gốc vào `./data/` (từ Kaggle competition `store-sales-time-series-forecasting` hoặc mirror Hugging Face `t4tiana/store-sales-time-series-forecasting`).
