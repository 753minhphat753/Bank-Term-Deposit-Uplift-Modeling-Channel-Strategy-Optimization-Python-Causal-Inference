# ✅ Project Checklist — Bank Term Deposit Uplift Modeling

---

## Bước 1 — EDA & Business Understanding

- [ ] Load `bank-additional-full.csv` và kiểm tra shape (rows, columns)
- [ ] Kiểm tra missing values — đặc biệt các giá trị `unknown` trong `job`, `education`, `default`
- [ ] Drop cột `duration` (data leakage)
- [ ] Map `contact` → `treatment` (cellular=1, telephone=0)
- [ ] Map `subscribed` → `outcome` (yes=1, no=0)
- [ ] Phân tích distribution của `treatment`: tỷ lệ cellular vs telephone
- [ ] Phân tích conversion rate thô (unadjusted) giữa 2 nhóm treatment
- [ ] Kiểm tra confounding: so sánh distribution của `age`, `job`, `education` giữa 2 nhóm treatment
- [ ] Vẽ correlation heatmap cho các numeric features
- [ ] Viết nhận xét business cho từng chart (ít nhất 8 charts)
- [ ] Kết luận: xác nhận có confounding cần xử lý ở bước tiếp theo

---

## Bước 2 — Propensity Model (Baseline)

- [ ] Encode toàn bộ categorical features (LabelEncoder hoặc OHE)
- [ ] Tách features `X`, treatment `T`, outcome `Y`
- [ ] Fit Logistic Regression dự đoán `outcome` → propensity model truyền thống (baseline)
- [ ] Fit Logistic Regression dự đoán `treatment` → propensity score model
- [ ] Đánh giá propensity score model bằng AUC-ROC
- [ ] Vẽ calibration curve để kiểm tra độ tin cậy của propensity score
- [ ] Tính IPW (Inverse Probability Weighting) cho từng observation
- [ ] Tính ATE trước IPW adjustment (raw ATE)
- [ ] Tính ATE sau IPW adjustment (adjusted ATE)
- [ ] So sánh và nhận xét mức độ confounding bias

---

## Bước 3 — Uplift Model (Core)

- [ ] Implement **T-Learner**: fit 2 model GradientBoosting riêng biệt trên treatment group và control group
- [ ] Tính uplift score T-Learner = `p_treated - p_control` cho toàn bộ dataset
- [ ] Implement **S-Learner**: fit 1 model với `treatment` là feature, predict 2 lần với T=1 và T=0
- [ ] Tính uplift score S-Learner = hiệu 2 predicted probability
- [ ] Implement **X-Learner** bằng `scikit-uplift` hoặc `causalml`
- [ ] So sánh distribution của uplift score giữa 3 approaches
- [ ] Chọn approach tốt nhất để dùng cho các bước tiếp theo (dựa trên AUUC)
- [ ] Lưu cột `uplift_score` vào DataFrame chính

---

## Bước 4 — Segment Customers by Uplift Score

- [ ] Xác định ngưỡng uplift: Q75 (high), Q25 (low), 0 (negative)
- [ ] Xác định ngưỡng propensity: median của `p_control`
- [ ] Gán segment label cho từng khách hàng (Persuadables / Sure Things / Lost Causes / Do Not Disturbs)
- [ ] Kiểm tra size của từng segment (số lượng và tỷ lệ %)
- [ ] Phân tích profile từng segment theo `age`, `job`, `education`, `poutcome`
- [ ] So sánh conversion rate thực tế (observed) theo từng segment
- [ ] Validate: Persuadables phải có conversion rate cao hơn khi T=1 so với T=0
- [ ] Vẽ pie chart phân bố 4 segments
- [ ] Vẽ grouped bar chart: conversion rate theo segment × treatment

---

## Bước 5 — Strategy Optimization & Business Recommendation

- [ ] Chia khách hàng thành 10 decile theo uplift score
- [ ] Tính observed ATE trong từng decile (Qate)
- [ ] Vẽ Qate bar chart và kiểm tra: decile cao → ATE cao (monotonic trend)
- [ ] Đặt giả định chi phí: cellular cost, telephone cost, revenue per conversion
- [ ] Tính profit của chiến lược **Random targeting** (baseline)
- [ ] Tính profit của chiến lược **Propensity-based targeting**
- [ ] Tính profit của chiến lược **Uplift-based targeting**
- [ ] So sánh 3 chiến lược trong một bảng tổng hợp
- [ ] Viết business recommendation 1 trang: target ai, dùng kênh nào, bỏ qua ai

---

## Bước 6 — Visualization & Storytelling

- [ ] Vẽ **Uplift Curve (Gain Chart)** và tính AUUC
- [ ] So sánh Uplift Curve của model vs random baseline trên cùng 1 chart
- [ ] Vẽ **Qate Bar Chart** theo 10 decile
- [ ] Vẽ **Customer Segment Bubble Chart** (X: propensity score, Y: uplift score, màu: segment)
- [ ] Tạo **Business Impact Summary Table** so sánh 3 chiến lược
- [ ] Đảm bảo tất cả charts có title, axis label, và chú thích rõ ràng
- [ ] Đóng gói notebook thành file HTML export sạch để share
- [ ] Chuẩn bị slide deck tóm tắt kết quả (tối đa 6 slides)
- [ ] Review toàn bộ: đảm bảo narrative từ EDA → Model → Recommendation liền mạch
