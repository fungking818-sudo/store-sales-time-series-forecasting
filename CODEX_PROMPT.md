# CODEX_PROMPT.md — Prompt Chuẩn Để Giao Cho Codex Chạy Tiếp

Chọn **1 trong 3 mẫu prompt** dưới đây tùy theo cách bạn muốn chạy Codex (tự động hoàn toàn, chia nhiều subagent song song, hoặc chạy từng pha kiểm tra).

---

## Mẫu 1: Autonomous End-to-End Prompt (Khuyên dùng — 1 lệnh chạy hết tới 0.36xxx & `.ipynb`)

```text
Đọc AGENTS.md và PLAN_CODEX.md trong thư mục dự án này, sau đó thực thi trọn vẹn từ Phase 0 đến Phase 4 để đạt mục tiêu Mean 2017 Out-of-Time CV RMSLE <= 0.3699 (0.36xxx) và xuất file notebook thực thi hoàn chỉnh store_sales_forecasting.ipynb.

Ràng buộc bắt buộc:
1. Luôn dùng Python tại .venv\Scripts\python.exe (chạy kèm cờ -u) và dữ liệu tại ./data/.
2. Tuân thủ mọi quy tắc trong AGENTS.md: lưu OOF bằng .to_pickle() (không dùng .to_parquet()), giữ nguyên max_ctr_complexity=1 & one_hot_max_size=60 cho CatBoost GPU, dùng fixed pd.Categorical categories, không dùng early_stopping peek trên validation fold.
3. Thực thi từng Phase đúng thứ tự và kiểm tra Acceptance Gate trước khi qua Phase tiếp theo:
   - Phase 1: Tạo và chạy src/train_phase1.py (Rec-XGB, Rec-LGBM, Rec-CB, Rec-Blend, Dir-XGB, Dir-CB, Dir-LGBM, Hybrid-Ridge với lb=1216), lưu src/oof_phase1.pkl, chạy src/ensemble_v2.py (LOFO Horizon-Banded SLSQP + dead-series post-processing). Gate: Mean 2017 <= 0.3740.
   - Phase 2: Cài PyTorch CUDA vào .venv nếu chưa có, triển khai Track 2A (src/nn_model.py — TabularResNet Entity-Embedding GPU) và Track 2B (src/sparse_specialist.py — Two-Stage Zero-Inflated / Tweedie cho nhóm thưa + đặc trưng fam_yoy_surge_ratio), gộp OOF vào src/oof_phase2.pkl và tối ưu LOFO Ensemble (thử thêm Track 2C nếu vẫn > 0.3699). Gate: Mean 2017 <= 0.3699 (0.36xxx).
   - Phase 3: Kiểm tra ensemble thắng cuộc trên Fold 4 (raw & open-store-days) và rút gọn feature để tổng runtime < 12 phút.
   - Phase 4: Tạo src/build_notebook.py, sinh store_sales_forecasting.ipynb tự chứa 100% (có EDA, biểu đồ chẩn đoán, CV table, retrain <= 2017-08-15, sanity check test_preds, và chỉ ghi submission.csv khi IS_KAGGLE=True), rồi chạy `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1200 store_sales_forecasting.ipynb`.
4. Xác minh exit code 0, không tạo submission.csv ở local, và báo cáo trung thực các con số đo được từ terminal.
```

---

## Mẫu 2: Multi-Agent Codex Prompt (Chạy song song nếu bật subagents của Codex)

```text
Đọc AGENTS.md và PLAN_CODEX.md. Bạn đóng vai trò Coordinator/Integrator chịu trách nhiệm điều phối các worker với phạm vi file không chồng lấn:
- Worker A (Phase 1 + Sparse Specialist): sở hữu src/train_phase1.py và src/sparse_specialist.py (chỉ đọc src/features.py, src/recursive.py, src/cv.py). Xuất OOF đúng schema contract vào src/oof_phase1.pkl và src/oof_sparse.pkl.
- Worker B (PyTorch GPU Tabular ResNet): cài torch CUDA vào .venv, sở hữu src/nn_model.py. Huấn luyện TabularResNet 1-step-ahead trên RTX 3050 GPU và rollout 16 ngày qua RecursiveDatasetBuilder, xuất src/oof_nn.pkl đúng schema contract.
- Worker C (Notebook & Visualizations): sở hữu src/build_notebook.py và store_sales_forecasting.ipynb (sau khi nhận danh sách mô hình & hyperparameters thắng cuộc từ Coordinator).
- Coordinator (bạn): sở hữu src/features.py, src/ensemble_v2.py, gộp các file OOF .pkl, chạy LOFO Horizon-Banded SLSQP để đạt Mean 2017 CV <= 0.3699 (0.36xxx), kiểm tra chéo diff và chạy lệnh cuối cùng `nbconvert --execute` trên store_sales_forecasting.ipynb. Không tạo local submission.csv.
```

---

## Mẫu 3: Interactive Phase-by-Phase Prompt (Nếu muốn duyệt sau mỗi Phase)

```text
Đọc AGENTS.md và PLAN_CODEX.md. Bây giờ CHỈ thực hiện Phase 0 và Phase 1:
1. Tạo src/train_phase1.py chạy 3 fold 2017 (Rec-XGB, Rec-LGBM, Rec-CB, Rec-Blend, Dir-XGB, Dir-CB, Dir-LGBM, Hybrid-Ridge với lb=1216) và lưu src/oof_phase1.pkl.
2. Chạy src/ensemble_v2.py trên src/oof_phase1.pkl để tính LOFO Global Ensemble, LOFO Horizon-Banded Ensemble (h=1..4, 5..10, 11..16), Dead-Series zero rule, ma trận tương quan sai số và Top-10 worst families.
3. Dừng lại báo cáo đầy đủ số liệu từng mô hình và ensemble trước khi sang Phase 2.
```
