# Kế Hoạch Chi Tiết Các Bước Tiếp Theo — Store Sales Time Series Forecasting (Áp Dụng `/agy-orchestrator`)

> **Mục tiêu:** Đưa điểm **Out-of-Time CV RMSLE** (3-Fold 2017 mô phỏng chính xác 16 ngày test `2017-08-16..2017-08-31`) từ mức hiện tại **`0.37951`** xuống **`0.36xxx`** (`<= 0.3699`), hoàn thiện file notebook thực thi đầu-cuối `store_sales_forecasting.ipynb` (chạy `< 15 phút`).

---

## 1. Hiện Trạng Dự Án (WIP Snapshot) & Phân Tích Khoảng Cách

### 1.1. Tài sản đã xây dựng & kiểm chứng
- **Môi trường:** Python 3.12 (`.venv`), đã cài `lightgbm==4.7.0`, `xgboost==3.4.1` (CUDA RTX 3050 OK), `catboost==1.2.10` (GPU OK), `scikit-learn`, `scipy`, `jupyter`/`nbconvert`.
- **Dữ liệu gốc (`./data/`):** Đã tải và xác minh đủ 7 file CSV chuẩn Kaggle (`train.csv`: 3,000,888 dòng từ `2013-01-01` đến `2017-08-15`; `test.csv`: 28,512 dòng từ `2017-08-16` đến `2017-08-31`, ID `3000888..3029399`).
- **Modules đã chạy ổn định:**
  - `src/cv.py`: Khung CV 4-fold Out-of-Time 16 ngày không rò rỉ dữ liệu.
  - `src/features.py`: `WideFeatureStore` ma trận rộng `(1704, 1782)` với khử mùa vụ theo thứ nhân quả (`Y_deseas`), làm sạch ngày đóng cửa, Croston demand (`croston_pred_28/60`, `dow_nz_rate_8w`), `payday_lift_150`, `promo_lift_180`, `holidays_events` chuẩn hóa `transferred`, YoY seasonal jumps, và `PRUNED_FEATURES`.
  - `src/recursive.py`: `RecursiveDatasetBuilder` huấn luyện dự báo đệ quy 1-bước và rollout 16 ngày (`< 2s/fold`), ghim các biến cấu trúc chậm (`transactions`, `zero_rate`, `payday_lift`, `promo_lift`) tại `t - 16` để khớp phân phối với inference.
  - `src/ridge_model.py`: Vectorized batch solver cho 1,782 hồi quy Ridge đồng thời (`< 1s/fold`).
  - `src/ensemble_v2.py`: Tối ưu trọng số SLSQP có kiểm chứng chéo Leave-One-Fold-Out (LOFO) + quy tắc dead-series.
  - `store_sales_forecasting_wip.ipynb`: Notebook WIP tự chứa toàn bộ code hiện có (chưa chạy huấn luyện nặng).

### 1.2. Bảng điểm Benchmark đã đo thực tế (Fixed-Iteration, Zero Leakage)
| Mô hình | Fold 1 (`07-31..08-15`) | Fold 2 (`07-15..07-30`) | Fold 3 (`06-29..07-14`) | Mean 2017 (F1–F3) | Thời gian/fold |
|---|---:|---:|---:|---:|---:|
| `Hybrid-Ridge (lb=540, hl=150)` | 0.43618 | 0.40488 | 0.39424 | 0.41177 | `< 1s` |
| `Dir-XGB-GPU (lb=900, hl=240)` | 0.38779 | 0.38336 | 0.36753 | 0.37956 | `~158s` |
| `Rec-Blend (XGB+LGB+CB, lb=950)` | 0.38728 | 0.38541 | **0.36585** | **0.37951** | `~167s` |
| `Rec-LGBM (lb=950, max_bin=127)` | 0.38654 | 0.38766 | 0.36799 | 0.38073 | `~85–97s` |
| `Dir-XGB (lb=950, pruned)` | 0.39247 | **0.38265** | 0.36788 | 0.38100 | `~121s` |
| `Rec-XGB (lb=950)` | 0.39034 | 0.38557 | 0.36754 | 0.38115 | `~51s` |
| `Dir-CatBoost-GPU (lb=950)` | 0.39559 | 0.38422 | 0.36816 | 0.38266 | `~66s` |
| `Rec-XGB + Dir-XGB (lb=1216, 50/50)` | **0.38628** | — | — | — | Probe Fold 1 |

### 1.3. Chẩn đoán gốc rễ để bứt phá từ `0.37951` xuống `0.36xxx`
1. **Chưa tối ưu Blend `Recursive + Direct` trên cả 3 fold:** Trên Fold 1 `Rec-LGBM` (`0.38654`) thắng `Dir-XGB` (`0.39247`), còn trên Fold 2 `Dir-XGB` (`0.38265`) thắng `Rec-LGBM` (`0.38766`). Probe Fold 1 (`Rec + Dir 50/50`) đã giảm ngay xuống `0.38628`.
2. **Suy giảm theo Horizon (`h=11..16`):** `h=1..4` đang ở mức **`0.357–0.365`**, nhưng `h=11..16` tăng lên **`0.384–0.405`**. Cần tối ưu trọng số theo **3 băng horizon (`h=1..4`, `5..10`, `11..16`)** (Direct mạnh ở horizon xa, Recursive mạnh ở horizon gần).
3. **Top nhóm hàng lỗi cao nhất (chiếm phần lớn khoảng cách 0.010 RMSLE):**
   - `LINGERIE` (`~0.613`), `GROCERY II` (`~0.596–0.608`), `SCHOOL AND OFFICE SUPPLIES` (`~0.551–0.608`), `CELEBRATION` (`~0.535`), `HARDWARE` (`~0.522`), `MAGAZINES` (`~0.495`), `AUTOMOTIVE` (`~0.495`), `LADIESWEAR` (`~0.478`).
4. **Thiếu mô hình phi-cây (Non-Tree Diversity) & Chuyên gia nhóm thưa (Sparse Specialist):** Toàn bộ model mạnh hiện tại đều là GBDT tối ưu MSE trên `log1p(sales)`.
5. **Chú ý kỹ thuật đã giải quyết (không lặp lại lỗi):**
   - CatBoost GPU phải đặt `max_ctr_complexity=1, one_hot_max_size=60` (giảm từ `>330s` xuống **`30.1s`**).
   - Luôn dùng `pd.Categorical(..., categories=fs.cat_categories[c])` để tránh lỗi thiếu `store_nbr=52` ở Fold 4.
   - Không dùng `.to_parquet()` (chưa cài `pyarrow`) — dùng `.to_pickle()` hoặc `.csv.gz`.

---

## 2. Kiến Trúc Điều Phối Đa Tác Tử Theo `/agy-orchestrator`

Theo hướng dẫn trong `C:\Users\Admin\.gemini\config\skills\agy-orchestrator\SKILL.md`, tác vụ tối ưu đa hướng & kiểm chứng chéo này dùng mô hình **Delegation / Swarm** với phân quyền file **không chồng lấn (zero-collision)**:

| Vai trò (`agy-orchestrator`) | Phạm vi file sở hữu | Nhiệm vụ cốt lõi |
|---|---|---|
| **`Carbon / Opus`** *(Coordinator & Integrator)* | `src/ensemble_v2.py`, `src/cv.py`, `PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md` | Chốt schema hợp đồng OOF `['fold','date','horizon','store_nbr','family','sales','pred_*']`, chạy LOFO SLSQP ensemble theo băng horizon, rà soát diff & xác minh chéo kết quả cuối. |
| **`Hydrogen`** *(Core Data, Features & Modeling)* | `src/features.py`, `src/recursive.py`, `src/nn_model.py`, `src/train_final_cv.py` | Triển khai đòn bẩy kỹ thuật: (1) `lb=1216` cho `Rec+Dir`, (2) PyTorch Entity-Embedding Tabular ResNet trên GPU, (3) Mô hình chuyên biệt 2-giai đoạn (Zero-Inflated / Tweedie) cho nhóm hàng thưa & đặc trưng tỷ lệ YoY cho `SCHOOL AND OFFICE SUPPLIES`, (4) Tối ưu hậu xử lý dead-series & rút gọn ~75 đặc trưng. |
| **`Neon / Sonnet`** *(Notebook & Diagnostics UX)* | `src/build_notebook.py`, `store_sales_forecasting.ipynb` | Đóng gói notebook tự chứa chuẩn Kaggle/Local, tạo biểu đồ EDA + biểu đồ chẩn đoán (per-horizon, per-family, actual vs pred, test forecast sanity check), kiểm tra `nbconvert --execute` đầu-cuối `< 15 phút`. |
| **`Argon`** *(Fast Audit & Profiling)* | Chỉ đọc (`read-only`) log & file OOF `.pkl` | Tính ma trận tương quan sai số giữa các model, tìm top-20 `(store, family, date)` lỗi lớn nhất sau mỗi pha, đo thời gian & RAM/VRAM từng cell. |

### Quy tắc vận hành bắt buộc
1. **Không sửa trùng file:** Mỗi worker chỉ chỉnh sửa đúng các file được cấp quyền ở bảng trên.
2. **Reactive Wakeup (Không polling vòng lặp):** Sau khi `invoke_subagent` hoặc gửi task nền, kết thúc lượt chờ hệ thống đánh thức; nếu cần chỉnh sửa lỗi ở bước nào, gửi tiếp nhiệm vụ cho **cùng subagent đó** bằng `send_message` để giữ nguyên ngữ cảnh.
3. **Verification Loop & Tính trung thực:** `Carbon` bắt buộc đọc output thật từ terminal/OOF `.pkl` sau mỗi lần sửa cuối trước khi chấp nhận điểm RMSLE mới.

---

## 3. Lộ Trình Thực Thi Chi Tiết (Phase 1 -> Phase 4)

### Phase 1: Hợp nhất `Rec + Dir` + `lb=1216` + Hậu xử lý Dead-Series *(Mục tiêu: `Mean 2017 <= 0.374`)*
1. **`Hydrogen`**: Tạo `src/train_final_cv.py` (lưu `src/oof_phase1.pkl`), chạy 3 fold 2017 với:
   - `Rec-XGB-GPU` (`lb=1216, hl=480, max_depth=8, n_est=750`)
   - `Rec-LGBM` (`lb=1216, hl=480, max_bin=127, num_leaves=95, n_est=750`)
   - `Rec-CatBoost-GPU` (`lb=1216, hl=480, max_ctr_complexity=1, one_hot_max_size=60, iter=800`)
   - `Rec-Blend` (joint rollout của 3 model trên)
   - `Dir-XGB-GPU` (`lb=1216, hl=450, hpd=2, max_depth=9, n_est=750`)
   - `Dir-CatBoost-GPU` (`lb=1216, hl=450, hpd=1, max_ctr_complexity=1, iter=800`)
   - `Hybrid-Ridge` (`lb=540, hl=150, fourier=True`)
2. **`Carbon`**: Chạy `src/ensemble_v2.py` trên `src/oof_phase1.pkl` để tính:
   - Trọng số SLSQP toàn cục vs theo 3 băng horizon (`h=1..4`, `5..10`, `11..16`) qua **Leave-One-Fold-Out (LOFO) CV**.
   - Kiểm chứng quy tắc dead-series (`zero_rate` trong 90/120/180 ngày trước `train_end` + `promo_raw == 0`).
3. **`Argon`**: Xuất bảng tương quan sai số log giữa `Rec` vs `Dir` vs `Ridge` và Top-10 nhóm hàng lỗi cao nhất sau Phase 1.

### Phase 2: Đòn Bẩy Phi-Cây (PyTorch GPU) & Chuyên Gia Nhóm Thưa *(Mục tiêu: `Mean 2017 <= 0.3699` / `0.36xxx`)*
1. **`Hydrogen` — Nhánh 2A (PyTorch Entity-Embedding Tabular ResNet trên RTX 3050 GPU):**
   - Cài `torch` CUDA wheel vào `.venv`: `uv pip install --python .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cu124`.
   - Tạo `src/nn_model.py`: kiến trúc Entity Embeddings cho 7 biến phân loại (`store_nbr`, `family_id`, `city_id`, `state_id`, `type_id`, `cluster`, `dow`) + `LayerNorm/SiLU/Residual MLP` trên ~75 đặc trưng liên tục đã chuẩn hóa (`RobustScaler` / `clip`) + bỏ qua `NaN` bằng indicator mask.
   - Huấn luyện trên dữ liệu 1-step-ahead (`lb=1216`, `batch_size=4096`, `AdamW`, `CosineAnnealingLR`, `12–15 epochs`, ~45s/fold trên RTX 3050) + rollout 16 ngày (`Rec-NN-GPU`).
2. **`Hydrogen` — Nhánh 2B (Chuyên gia Hàng Thưa & Mùa Vụ `Sparse/Seasonal Specialist`):**
   - Với 8 nhóm hàng lỗi cao (`LINGERIE`, `GROCERY II`, `SCHOOL AND OFFICE SUPPLIES`, `CELEBRATION`, `HARDWARE`, `MAGAZINES`, `LADIESWEAR`, `BABY CARE`/`BOOKS`):
     - Thử nghiệm mô hình **2 giai đoạn Zero-Inflated (`P(sales > 0) * E[log1p(sales) | sales > 0]`)** (LightGBM Classifier + LightGBM Regressor trên mẫu `sales > 0`) **HOẶC** `LGBMRegressor(objective='tweedie', tweedie_variance_power=1.2..1.5)` trên `sales` gốc.
     - Bổ sung đặc trưng chuyên biệt cho `SCHOOL AND OFFICE SUPPLIES`: tỷ lệ tăng trưởng YoY 7 ngày gần nhất so với cùng kỳ 2015/2016 (`fam_yoy_surge_ratio = fam_mean_7(d0) / (yoy_fam_roll7_364 + 0.1)`).
   - Giữ lại nhánh nào thực sự cải thiện LOFO CV của ensemble!
3. **`Carbon`**: Chạy lại `src/ensemble_v2.py` gộp `Phase 1 OOF + Rec-NN-GPU + Sparse-Specialist`, xác minh LOFO CV chạm **`0.36xxx`** (`<= 0.3699`). Nếu vẫn `> 0.3699`, giao `Argon` kiểm tra từng cặp `(horizon, family)` để hiệu chỉnh phân nhóm băng horizon hoặc thêm `Dir-LGBM` (`max_bin=63`).

### Phase 3: Kiểm Chứng Fold 4 & Tinh Gọn Tốc Độ Notebook (`< 15 phút`)
1. **`Hydrogen`**: Chạy kiểm tra tổ hợp thắng cuộc trên **Fold 4 (`2016-08-16..31`)** (cả raw và `open-store-days only`, tức loại 42 store-days đóng cửa sửa chữa bất ngờ của Store 18/25 và chưa mở của Store 52).
2. **`Hydrogen` & `Argon`**: Rút gọn `PRUNED_FEATURES` xuống ~75 đặc trưng top-importance (cắt 30% RAM & thời gian chạy), cố định toàn bộ số cây / epoch đã hiệu chuẩn từ CV (zero early-stopping leakage).

### Phase 4: Đóng Gói & Thực Thi Toàn Bộ `store_sales_forecasting.ipynb`
1. **`Neon / Sonnet`**: Viết `src/build_notebook.py` sinh `store_sales_forecasting.ipynb` tự chứa hoàn toàn:
   - Tự động nhận diện Kaggle (`/kaggle/input/store-sales-time-series-forecasting`) vs Local (`./data`) và CUDA GPU vs CPU.
   - Đầy đủ biểu đồ EDA (động đất 04/2016, `SCHOOL AND OFFICE SUPPLIES` 2015–2017, payday Ecuador), bảng CV 3-fold + Fold 4 open-store-days, biểu đồ `h=1..16` Recursive vs Direct vs Ensemble, Top-10 Family RMSLE, Actual vs Predicted trên Fold 1, và biểu đồ kiểm tra phân phối dự báo Test (`2017-08-16..31`).
   - Ô xuất submission giữ điều kiện `IS_KAGGLE = os.path.exists('/kaggle/input/store-sales-time-series-forecasting')` (chỉ xuất `submission.csv` khi chạy trên Kaggle, cục bộ chỉ kiểm tra hợp lệ trong RAM).
2. **`Carbon`**: Chạy nghiệm thu đầu-cuối:
   ```powershell
   .venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 store_sales_forecasting.ipynb
   ```
   Xác minh exit code `0`, 0 cell lỗi, toàn bộ biểu đồ và số liệu `0.36xxx` RMSLE được lưu trong notebook.

---

## 4. Prompt Mẫu Khởi Chạy Nhanh Cho Phiên Tiếp Theo (`/agy-orchestrator`)

```text
Đọc `PLAN_NEXT_STEPS_AGY_ORCHESTRATOR.md` và skill `/agy-orchestrator`.
Hãy điều phối các subagent theo đúng phân quyền file (`Hydrogen`, `Neon`, `Argon`, bạn làm `Carbon` điều phối & kiểm chứng):
1. Chạy Phase 1 (`Rec + Dir + Ridge` với `lb=1216`) và tối ưu LOFO Ensemble SLSQP theo băng horizon (`h=1..4, 5..10, 11..16`).
2. Chạy Phase 2 (PyTorch Entity-Embedding Tabular ResNet trên GPU + Sparse/Zero-Inflated Specialist) cho tới khi Mean 2017 LOFO CV RMSLE đạt <= 0.3699 (0.36xxx).
3. Đóng gói và thực thi đầu-cuối `store_sales_forecasting.ipynb` (< 15 phút, không xuất `submission.csv` ở máy cục bộ).
```
