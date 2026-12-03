# PLAN_CODEX.md — Roadmap Chi Tiết Cho Codex Đạt `0.36xxx` RMSLE

> **Mục tiêu:** Đưa **Mean 2017 Out-of-Time CV RMSLE** (3-Fold 16 ngày: `F1`, `F2`, `F3`) từ **`0.37951`** xuống **`<= 0.3699` (`0.36xxx`)**, đồng thời đóng gói & thực thi thành công file **`store_sales_forecasting.ipynb`** (`< 15 phút`, **không xuất `submission.csv`** ở máy cục bộ).

---

## 1. Baseline Đã Kiểm Chứng & Phân Tích Sai Số

### 1.1. Kết quả đã đo thực tế (Leak-Free Fixed-Iteration)
| Mô hình | Fold 1 (`07-31..08-15`) | Fold 2 (`07-15..07-30`) | Fold 3 (`06-29..07-14`) | Mean 2017 (F1–F3) | Ghi chú |
|---|---:|---:|---:|---:|---|
| `Hybrid-Ridge (lb=540, hl=150)` | 0.43618 | 0.40488 | 0.39424 | 0.41177 | Vectorized 1,782 series (`<1s/fold`) |
| `Dir-XGB-GPU (lb=900, hl=240)` | 0.38779 | 0.38336 | 0.36753 | 0.37956 | Fold 4 open-store-days: `0.38062` |
| `Rec-Blend (XGB+LGB+CB, lb=950)` | 0.38728 | 0.38541 | **0.36585** | **0.37951** | Joint rollout 3 model đệ quy |
| `Rec-LGBM (lb=950, max_bin=127)` | 0.38654 | 0.38766 | 0.36799 | 0.38073 | Mạnh nhất đơn lẻ trên Fold 1 |
| `Dir-XGB (lb=950, pruned)` | 0.39247 | **0.38265** | 0.36788 | 0.38100 | Mạnh nhất đơn lẻ trên Fold 2 |
| `Rec-XGB + Dir-XGB (lb=1216, 50/50)` | **0.38628** | — | — | — | Probe Fold 1 (`Rec=0.38922`, `Dir=0.38816`) |

### 1.2. Tại sao còn cách `0.36xxx` khoảng `0.010` RMSLE?
1. **Chưa tối ưu phối hợp `Recursive + Direct` theo băng Horizon:**
   - `h=1..4` đã đạt **`0.357–0.365`**, nhưng `h=11..16` tăng lên **`0.384–0.405`**.
   - `Recursive` mạnh trên `F1` và horizon gần (`h=1..7`), trong khi `Direct` mạnh trên `F2` và horizon xa (`h=11..16`, vì không bị tích lũy sai số rollout).
2. **8 nhóm hàng lỗi cao nhất kéo tổng MSE lên:**
   - `LINGERIE` (`0.613`), `GROCERY II` (`0.596–0.608`), `SCHOOL AND OFFICE SUPPLIES` (`0.551–0.608`), `CELEBRATION` (`0.535`), `HARDWARE` (`0.522`), `MAGAZINES` (`0.495`), `AUTOMOTIVE` (`0.495`), `LADIESWEAR` (`0.478`).
3. **Thiếu mô hình phi-cây (Neural Net) & mô hình cho phân phối thưa (Zero-Inflated / Tweedie):**
   - Tất cả mô hình hiện tại đều là GBDT tối ưu MSE trên `log1p(sales)`.

---

## 2. Lộ Trình Thực Thi (Phase 0 -> Phase 4)

### Phase 0: Pre-flight Verification (`~10s`)
Chạy kiểm tra nhanh môi trường & schema:
```powershell
.venv\Scripts\python.exe -u -c "import torch; print('torch:', torch.__version__, torch.cuda.is_available())" 2>$null
.venv\Scripts\python.exe -u -c "import xgboost, catboost, lightgbm; from src.features import WideFeatureStore; print('Imports OK')"
```
*(Nếu chưa có `torch` CUDA, sẽ cài ở Phase 2A bằng `uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124`.)*

---

### Phase 1: `Rec + Dir` Toàn Diện (`lb=1216`) + Horizon-Banded LOFO Ensemble
**File tạo/sửa:** `src/train_phase1.py` (không sửa `src/features.py` ở pha này để giữ tái lập).
**Acceptance Gate:** `Mean 2017 LOFO CV <= 0.3740`.

1. Viết `src/train_phase1.py` chạy trên `FOLDS` (`1, 2, 3`) và lưu OOF vào `src/oof_phase1.pkl` theo đúng Schema Contract trong `AGENTS.md`:
   - `rec_xgb`: `XGBRegressor` CUDA, `lb=1216, hl=480, max_depth=8, lr=0.035, min_child_weight=50, colsample_bytree=0.7, subsample=0.8, reg_alpha=1.5, reg_lambda=6.0, n_estimators=750`.
   - `rec_lgb`: `LGBMRegressor`, `lb=1216, hl=480, num_leaves=95, max_bin=127, lr=0.04, colsample_bytree=0.65, min_child_samples=60, n_estimators=750`.
   - `rec_cb`: `CatBoostRegressor` GPU, `lb=1216, hl=480, depth=7, lr=0.06, max_ctr_complexity=1, one_hot_max_size=60, iterations=850`.
   - `rec_blend`: Joint rollout 16 ngày kết hợp `(0.40 * rec_xgb + 0.35 * rec_lgb + 0.25 * rec_cb)`.
   - `dir_xgb`: `XGBRegressor` CUDA, `lb=1216, hl=450, hpd=2, pruned=True, max_depth=9, lr=0.035, colsample_bytree=0.65, min_child_weight=45, n_estimators=750`.
   - `dir_cb`: `CatBoostRegressor` GPU, `lb=1216, hl=450, hpd=2, pruned=True, depth=7, lr=0.06, max_ctr_complexity=1, one_hot_max_size=60, iterations=850`.
   - `dir_lgb`: `LGBMRegressor`, `lb=1216, hl=450, hpd=1, pruned=True, num_leaves=95, max_bin=127, lr=0.04, colsample_bytree=0.6, n_estimators=700`.
   - `hybrid_ridge`: `fit_predict_vectorized_ridge(lb=540, hl=150, alpha=15.0, use_fourier=True)`.
2. Chạy `src/ensemble_v2.py` trên `src/oof_phase1.pkl`:
   - So sánh **Global SLSQP LOFO** vs **Horizon-Banded SLSQP LOFO (`h=1..4`, `h=5..10`, `h=11..16`)**.
   - Kiểm chứng **Dead-series zero rule** (`zero_rate` trong `90/120/180` ngày trước `train_end` & `promo_raw == 0`). Chỉ giữ nếu cải thiện ít nhất 2/3 folds và Mean 2017!
3. Chạy chẩn đoán nhanh: in ma trận tương quan sai số log, per-horizon RMSLE, và Top-10 worst families của ensemble Phase 1.

---

### Phase 2: Đẩy Sâu Xuống `0.36xxx` (Non-Tree Neural Net + Sparse/Seasonal Specialist)
**Acceptance Gate:** `Mean 2017 LOFO CV <= 0.3699` (`0.36xxx`).

#### Track 2A — PyTorch Entity-Embedding Tabular ResNet trên GPU (`src/nn_model.py`)
1. Cài PyTorch CUDA vào `.venv` (nếu chưa có):
   ```powershell
   uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124
   ```
2. Thiết kế `TabularResNet` trên dữ liệu Recursive 1-step-ahead (`lb=1216, hl=480`):
   - **Entity Embeddings:** `store_nbr` (`55 -> 10`), `family_id` (`34 -> 10`), `city_id` (`23 -> 6`), `state_id` (`17 -> 5`), `type_id` (`6 -> 3`), `cluster` (`18 -> 5`), `dow` (`7 -> 4`).
   - **Xử lý biến số liên tục:** thay `NaN` bằng median của tập train + thêm binary missingness flags cho các cột có NaN (`yoy_*`, `std_*`, `payday_lift_150`, `promo_lift_180`), chuẩn hóa `(x - mean) / (std + 1e-5)` (clip `[-8, 8]`) tính **chỉ trên tập train** của từng fold!
   - **Kiến trúc:** `InputConcat -> Linear(D, 384) -> LayerNorm -> SiLU -> 3 Residual Blocks (Linear-LN-SiLU-Dropout(0.15)-Linear + Skip) -> Linear(384, 1)` dự đoán `deseas_base + residual_hat` (skip connection thẳng từ `deseas_base`!).
   - **Huấn luyện:** `AdamW(lr=1.5e-3, weight_decay=1e-4)`, `CosineAnnealingLR`, `batch_size=8192`, `12 epochs`, weighted MSE Loss (nhân `sample_weight` theo `hl=480`) trên RTX 3050 GPU (~35–50s/fold).
   - **Rollout 16 ngày:** Tích hợp vào `RecursiveDatasetBuilder.rollout_16d` với wrapper `.predict(X_df)` để tạo OOF `pred_rec_nn` trên Folds 1, 2, 3 và gộp vào `src/oof_phase2.pkl`.

#### Track 2B — Sparse/Intermittent & Seasonal Specialist (`src/sparse_specialist.py` + `src/features.py`)
1. **Bổ sung đặc trưng trong `src/features.py` (nếu cần cải thiện `SCHOOL AND OFFICE SUPPLIES` và nhóm thưa):**
   - `fam_yoy_surge_ratio = np.log1p(np.expm1(fam_mean_7) / (np.expm1(yoy_fam_roll7_364) + 1.0))` (đo mức độ mùa tựu trường năm nay đang sớm/cao hơn năm trước bao nhiêu lần).
   - `zero_streak_norm = np.clip(days_since_last_sale, 0, 180) / 180.0`.
   - `fam_dow_ratio = fam_dow_mean_8w - fam_mean_28`.
2. **Mô hình chuyên biệt cho 8 nhóm thưa/mùa vụ (`SPARSE_FAMS`):**
   - So sánh 2 phương án trên Folds 1, 2, 3 (chỉ giữ phương án cải thiện LOFO CV):
     - **Phương án 1 — Two-Stage Hurdle (Zero-Inflated):**
       - Stage 1: `LGBMClassifier` dự đoán `p_pos = P(sales > 0)`.
       - Stage 2: `LGBMRegressor` huấn luyện chỉ trên các dòng `sales > 0` dự đoán `E[log1p(sales) | sales > 0]`.
       - Kết hợp: `pred_log = p_pos * mu_pos` (hoặc truyền `p_pos` và `mu_pos` thành 2 cột riêng cho optimizer SLSQP!).
     - **Phương án 2 — Tweedie Loss:**
       - `LGBMRegressor(objective='tweedie', tweedie_variance_power=1.35)` huấn luyện trực tiếp trên `sales` gốc cho tập con `SPARSE_FAMS` (hoặc toàn bộ series có `zero_rate_60 > 0.15`), còn các series dày giữ GBDT MSE.

#### Track 2C — Fallback Nếu LOFO CV Vẫn Trong Khoảng `0.3700..0.3730`
Nếu sau Track 2A + 2B mà LOFO CV vẫn `> 0.3699`:
1. Kiểm tra **Per-Group Ensemble Weights**: tối ưu trọng số SLSQP riêng cho 2 cụm (`Dense Families` vs `Sparse/Seasonal Families`) bằng LOFO CV (chỉ giữ nếu thắng Global & Horizon-Banded trên LOFO CV!).
2. Kiểm tra **Multi-Seed Bagging + Deeper Direct (`hpd=4` hoặc `Dir-XGB-Resid` trên `deseas_base`)** cho băng `h=11..16` (nơi hiện đang lỗi cao nhất `0.384–0.405`).
3. Kiểm tra **Direct-16 riêng cho `h=11..16` hoặc 2-horizon-per-band `h=1..4, 5..10, 11..16`** với `max_depth=10, colsample_bytree=0.55`.

---

### Phase 3: Kiểm Chứng Fold 4 & Rút Gọn Thời Gian Chạy (`< 12 phút`)
1. Chạy toàn bộ pipeline thắng cuộc trên **Fold 4 (`2016-08-16..31`)** và in cả 2 chỉ số:
   - Fold 4 Raw (`0.77x` do 42 store-days đóng cửa sửa chữa bất ngờ Store 18/25 và chưa mở Store 52).
   - Fold 4 Open-Store-Days (`sales_store_sum > 0`) để xác nhận mô hình tổng quát hóa tốt ở đúng tuần lễ cuối tháng 8 (`SCHOOL AND OFFICE SUPPLIES` + `Fundacion de Ambato 24/08`).
2. Dựa trên `feature_importances_` trung bình 3 folds, rút gọn `PRUNED_FEATURES` xuống ~75–85 đặc trưng quan trọng nhất (giữ 100% các biến top-signal, cắt biến trùng lặp) sao cho toàn bộ **3-Fold CV + Final Retrain trên `<= 2017-08-15`** chạy gọn trong **`8–13 phút`**.

---

### Phase 4: Đóng Gói & Thực Thi `store_sales_forecasting.ipynb`
1. Tạo `src/build_notebook.py` sinh file `store_sales_forecasting.ipynb` **tự chứa 100%** (không import từ `src/`):
   - Auto-detect Kaggle (`/kaggle/input/store-sales-time-series-forecasting`) vs Local (`./data`) và CUDA GPU vs CPU.
   - **Phần 1 — EDA trực quan (3 biểu đồ):** xu hướng doanh số toàn chuỗi + động đất 04/2016; mùa tựu trường `SCHOOL AND OFFICE SUPPLIES` 2015–2017; hiệu ứng ngày trả lương Ecuador (15 & cuối tháng).
   - **Phần 2 — Feature Engineering & Recursive/Direct Architecture.**
   - **Phần 3 — 3-Fold Out-of-Time CV (2017) & Ensemble LOFO SLSQP:** bảng so sánh tất cả model đơn lẻ vs Final Ensemble (`0.36xxx RMSLE`), biểu đồ so sánh model, biểu đồ `RMSLE theo Horizon h=1..16` (`Recursive` vs `Direct` vs `Ensemble`), biểu đồ Top-10 nhóm hàng, biểu đồ Actual vs Predicted trên Fold 1.
   - **Phần 4 — Full Retrain (`<= 2017-08-15`) & Sanity Check Tập Test (`2017-08-16..31`):** kiểm tra `test_preds` (`shape == (28512,)`, 0 NaN/inf/âm, biểu đồ doanh số dự báo `Aug 16..31` nối tiếp `Aug 01..15`, kiểm tra `SCHOOL AND OFFICE SUPPLIES` & `Store 52`).
   - **Phần 5 — Kaggle Submission Gate:**
     ```python
     if IS_KAGGLE:
         sub.to_csv('submission.csv', index=False)
         print("Saved submission.csv on Kaggle:", sub.shape)
     else:
         print("Local mode: verified test_preds in memory (no submission.csv written).")
     ```
2. Chạy thực thi toàn bộ notebook và xác minh:
   ```powershell
   .venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 store_sales_forecasting.ipynb
   ```
   - Kiểm tra exit code `0`, 0 cell lỗi.
   - Kiểm tra `Test-Path submission.csv` trả về `False` (không tạo file `submission.csv` ở local).
   - Cập nhật `README.md` và commit code sạch (không commit `.pkl`, `.csv`, `data/`, `catboost_info/`).
