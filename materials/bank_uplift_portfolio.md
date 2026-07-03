# 🏦 Bank Term Deposit Campaign
## Uplift Modeling & Channel Strategy Optimization

---

## 1. Brief Từ Sếp

> **FROM:** Nguyễn Minh Khoa — Head of Retail Banking Analytics
> **TO:** Data Analyst / Data Scientist
> **DATE:** Q3 2025
> **SUBJECT:** Tối ưu hóa chiến lược tiếp cận khách hàng cho chiến dịch term deposit

---

### Bối cảnh business

Ngân hàng đang chạy chiến dịch telesales bán sản phẩm tiết kiệm kỳ hạn (term deposit) — một trong những nguồn thu chính của retail banking. Mỗi quý, call center liên hệ hàng chục nghìn khách hàng theo 2 kênh: gọi điện thoại cố định (telephone) và gọi di động (cellular).

### Pain point hiện tại

Propensity model hiện tại của team chỉ trả lời được câu hỏi: *"Khách hàng này có khả năng đăng ký không?"* — nhưng **không trả lời được** câu hỏi quan trọng hơn: *"Kênh tiếp cận nào sẽ tạo ra sự thay đổi hành vi lớn nhất cho từng khách hàng cụ thể?"*

Kết quả là call center đang tốn budget tiếp cận 3 nhóm không hiệu quả:

- **Sure Things:** Khách sẽ đăng ký dù dùng kênh nào — lãng phí chi phí cellular đắt hơn.
- **Lost Causes:** Khách không đăng ký dù tiếp cận bằng cách nào.
- **Do Not Disturbs:** Tiếp cận sai kênh khiến khách phản ứng tiêu cực, giảm conversion.

### Output mong muốn

1. Một Uplift Model xác định được **incremental effect** của từng kênh (cellular vs telephone) tới xác suất đăng ký của từng cá nhân.
2. Phân khúc khách hàng thành 4 nhóm uplift để ra quyết định phân bổ kênh tối ưu.
3. Dashboard hoặc báo cáo trình bày business recommendation rõ ràng, có thể đưa thẳng cho campaign manager.

**Deadline:** 3 tuần kể từ ngày nhận task.

---

## 2. Dataset

**Tên dataset:** Bank Marketing Dataset (UCI / Portuguese Bank)

| Nguồn | Link |
|---|---|
| Kaggle (chính) | https://www.kaggle.com/datasets/henriqueyamahata/bank-marketing |
| Kaggle (mirror) | https://www.kaggle.com/datasets/berkayalan/bank-marketing-data-set |
| UCI (luôn available) | https://archive.ics.uci.edu/dataset/222/bank+marketing |

**Kích thước:** 41,188 records × 20 features — file `bank-additional-full.csv`

---

### Mapping các cột vào bài toán Uplift

| Cột gốc | Vai trò trong Uplift | Ghi chú |
|---|---|---|
| `contact` | **Treatment variable** | `cellular` = treatment (1), `telephone` = control (0) |
| `y` | **Outcome variable** | `yes` = 1 (subscribed), `no` = 0 |
| `age` | Feature | Customer demographics |
| `job` | Feature | Nghề nghiệp |
| `marital` | Feature | Tình trạng hôn nhân |
| `education` | Feature | Trình độ học vấn |
| `default` | Feature | Có nợ xấu không |
| `housing` | Feature | Có vay mua nhà không |
| `loan` | Feature | Có vay cá nhân không |
| `campaign` | Feature | Số lần liên hệ trong chiến dịch này |
| `pdays` | Feature | Số ngày kể từ lần liên hệ trước |
| `previous` | Feature | Số lần liên hệ trước đây |
| `poutcome` | Feature | Kết quả chiến dịch trước |
| `emp.var.rate` | Feature | Kinh tế vĩ mô — biến động việc làm |
| `cons.price.idx` | Feature | Chỉ số giá tiêu dùng |
| `euribor3m` | Feature | Lãi suất liên ngân hàng 3 tháng |
| `duration` | **DROP** | Leakage — chỉ biết sau khi gọi xong |

---

### Tại sao `contact` là treatment assignment hợp lý?

Đây là **quasi-experimental design** (observational study). Trong thực tế, ngân hàng quyết định kênh liên hệ dựa trên thông tin khách hàng — không phải hoàn toàn ngẫu nhiên. Vì vậy project cần xử lý **confounding bias** bằng propensity score matching hoặc IPW (Inverse Probability Weighting) trước khi fit uplift model.

Một điểm thực tế quan trọng từ data: cellular contacts đạt subscription rate ~14.74% — gần gấp 3 lần so với telephone contacts ở mức ~5.23%. Câu hỏi uplift modeling đặt ra là: **sự chênh lệch đó đến từ kênh tốt hơn, hay từ việc cellular được dùng cho nhóm khách hàng tốt hơn từ đầu?**

---

## 3. Các Bước Thực Hiện

---

### Bước 1 — EDA & Business Understanding

**Mục tiêu:** Hiểu distribution của data, phát hiện imbalance, kiểm tra confounding, xây dựng business intuition trước khi modeling.

**Việc cần làm:**

- Load `bank-additional-full.csv`, kiểm tra missing values (`unknown` values trong job, education, default)
- Phân tích distribution của treatment variable: tỷ lệ cellular vs telephone
- Phân tích outcome by treatment: so sánh conversion rate giữa 2 nhóm thô (unadjusted)
- Phân tích confounding: kiểm tra xem các features như `age`, `job`, `education` có phân bố khác nhau giữa cellular và telephone group không
- Vẽ correlation heatmap để identify feature relationships
- Drop cột `duration` — data leakage, không dùng được để ra quyết định trước khi gọi

**Output:** EDA report (notebook) với ít nhất 8 charts, nhận xét business cho từng chart, xác nhận có confounding cần xử lý.

**Tool:** Python (pandas, matplotlib, seaborn), Jupyter Notebook.

---

### Bước 2 — Propensity Model (Baseline)

**Mục tiêu:** Ước tính propensity score P(treatment=1 | X) để (1) làm baseline so sánh với uplift model, và (2) dùng để điều chỉnh confounding bias.

**Khái niệm quan trọng:** Propensity score là xác suất một khách hàng được tiếp cận bằng cellular dựa trên đặc điểm của họ. Model truyền thống chỉ trả lời: *"Khách này có 70% khả năng đăng ký"* — nhưng **không** phân biệt được *"do cellular hay do họ vốn đã có intent cao."*

**Việc cần làm:**

- Encode categorical features (LabelEncoder hoặc OHE)
- Fit Logistic Regression dự đoán `outcome` → đây là propensity model truyền thống làm baseline
- Fit Logistic Regression dự đoán `treatment` → đây là propensity score model để xử lý confounding
- Đánh giá bằng AUC-ROC và vẽ calibration curve
- Dùng propensity score để tính **IPW (Inverse Probability Weighting)** — điều chỉnh selection bias
- So sánh ATE trước và sau IPW adjustment để thấy rõ mức độ confounding

**Output:** Propensity score distribution chart (so sánh cellular vs telephone), ATE trước và sau IPW adjustment, AUC của propensity model.

**Tool:** Python (scikit-learn, pandas).

---

### Bước 3 — Uplift Model (Core)

**Mục tiêu:** Ước tính CATE (Conditional Average Treatment Effect) — tức là uplift score **tại mức độ cá nhân**, không chỉ mức tổng hợp.

**Công thức core:**

```
Uplift(X) = P(Y=1 | T=1, X) - P(Y=1 | T=0, X)
```

**Các approach cần implement:**

**T-Learner (Two Model Approach)** — implement trước vì dễ hiểu nhất. Fit 2 model riêng biệt: một model trên treatment group (cellular), một model trên control group (telephone). Uplift score = hiệu của 2 predicted probability trên cùng một khách hàng.

**S-Learner (Single Model)** — dùng để cross-validate. Fit 1 model duy nhất, thêm `treatment` vào như một feature. Predict 2 lần với treatment=1 và treatment=0, lấy hiệu.

**X-Learner (Nâng cao)** — dùng `scikit-uplift` hoặc `causalml`. Phù hợp khi treatment và control group có size chênh lệch lớn. Là approach được dùng nhiều nhất trong production.

**Output:** DataFrame với cột `uplift_score` cho từng khách hàng, distribution plot của uplift scores, so sánh S-Learner vs T-Learner.

**Tool:** Python (scikit-learn, scikit-uplift hoặc causalml), Jupyter Notebook.

---

### Bước 4 — Segment Customers by Uplift Score

**Mục tiêu:** Phân khúc 41,188 khách hàng thành 4 nhóm chiến lược dựa trên uplift score và propensity score, ra được **action cụ thể** cho từng nhóm.

**4 nhóm khách hàng trong Uplift framework:**

| Nhóm | Uplift Score | Propensity | Ý nghĩa | Recommended Action |
|---|---|---|---|---|
| **Persuadables** | Cao | Thấp–Trung | Sẽ đăng ký NẾU được tiếp cận đúng kênh (cellular) | ✅ Ưu tiên gọi cellular |
| **Sure Things** | Thấp | Cao | Đăng ký dù kênh nào | 💡 Dùng telephone rẻ hơn |
| **Lost Causes** | Thấp | Thấp | Không đăng ký dù kênh nào | ❌ Loại khỏi campaign |
| **Do Not Disturbs** | Âm | Bất kỳ | Tiếp cận bằng cellular phản tác dụng | ⚠️ Tuyệt đối tránh cellular |

**Việc cần làm:**

- Phân ngưỡng uplift và propensity score bằng percentile (Q25, Q75, median)
- Gán segment label cho từng khách hàng
- Phân tích profile của từng segment: age, job, education, poutcome
- Validate bằng cách so sánh conversion rate thực tế theo segment

**Output:** Pie chart phân bố 4 segments, profile từng segment theo demographics, conversion rate thực tế theo segment.

**Tool:** Python (pandas, matplotlib, seaborn).

---

### Bước 5 — Strategy Optimization & Business Recommendation

**Mục tiêu:** Dùng kết quả uplift để tính toán ROI tiềm năng và đưa ra chiến lược phân bổ kênh tiếp cận cụ thể.

**Việc cần làm:**

- Tính **Qate (Quantile Average Treatment Effect):** chia khách hàng thành 10 decile theo uplift score, tính ATE thực tế trong từng decile. Nếu model tốt, decile 10 phải có ATE cao nhất.
- So sánh ROI của 3 chiến lược: Random targeting (baseline), Propensity-based targeting, Uplift-based targeting.
- Giả định chi phí và revenue (chi phí gọi cellular, chi phí gọi telephone, revenue per conversion) để tính profit cụ thể.
- Viết business recommendation 1 trang: nên tiếp cận bao nhiêu % khách hàng, ưu tiên segment nào, kênh nào.

**Output:** Bảng so sánh 3 chiến lược, Qate bar chart, business recommendation report.

**Tool:** Python (pandas, scikit-uplift), Power BI (optional).

---

### Bước 6 — Visualization & Storytelling

**Mục tiêu:** Đóng gói toàn bộ kết quả thành output có thể trình bày với manager.

**Các visualization bắt buộc:**

**① Uplift Curve (Gain Chart)** — Trục X: tỷ lệ khách hàng được target, Trục Y: tổng uplift tích lũy. So sánh uplift model với random baseline. Metric chính: **AUUC** (Area Under Uplift Curve).

**② Qate Bar Chart** — Uplift thực tế theo từng decile, thể hiện model đang rank đúng không. Decile 1 (uplift thấp nhất theo dự đoán) phải có observed lift thấp nhất.

**③ Customer Segment Bubble Chart** — Trục X: Propensity score, Trục Y: Uplift score, màu sắc = segment label, kích thước bubble = số lượng khách trong segment.

**④ Business Impact Summary Table** — So sánh 3 chiến lược cạnh nhau: tổng chi phí, tổng revenue, profit, và số lượng khách được target.

**Tool:** Python (matplotlib, seaborn, scikit-uplift), Power BI, slide deck để present.

---

## 4. Kiến Thức Cần Nắm

---

### Uplift = Incremental Effect

```
Uplift(X_i) = P(Y=1 | T=1, X_i) - P(Y=1 | T=0, X_i)
```

Đây không phải là "xác suất đăng ký" mà là **"xác suất đăng ký tăng thêm bao nhiêu"** khi dùng cellular so với telephone. Đây là điểm khác biệt cốt lõi so với propensity model thông thường: propensity model đo *ai có intent*, uplift model đo *ai thay đổi hành vi vì treatment*.

---

### 4 Nhóm Khách Hàng (Tứ phân vị Uplift)

```
                    P(Y=1|T=0) thấp      P(Y=1|T=0) cao
                  ┌────────────────────┬──────────────────┐
  Uplift cao      │   PERSUADABLES     │   SURE THINGS    │
                  │  Target bằng       │  Dùng kênh rẻ   │
                  │  cellular          │  hơn (telephone) │
                  ├────────────────────┼──────────────────┤
  Uplift thấp/âm  │   LOST CAUSES      │  DO NOT DISTURB  │
                  │  Bỏ qua,           │  Tránh cellular, │
                  │  tiết kiệm budget  │  có thể gây hại  │
                  └────────────────────┴──────────────────┘
```

---

### AUUC — Area Under Uplift Curve

Tương tự AUC-ROC nhưng dành riêng cho uplift model. Đo khả năng model **rank đúng**: khách hàng có uplift cao nhất theo dự đoán phải nằm ở top decile trong thực tế.

- AUUC > 0: Model tốt hơn random targeting
- AUUC = 0: Không khác gì chọn ngẫu nhiên
- AUUC < 0: Model tệ hơn random (đang dự đoán ngược chiều)

---

### Qate — Quantile Average Treatment Effect

Chia khách hàng thành 10 nhóm theo uplift score dự đoán, sau đó đo ATE thực tế trong từng nhóm. Nếu model tốt, nhóm decile 10 (uplift cao nhất theo dự đoán) phải có ATE thực tế cao nhất. Đây là cách validate model bằng **observed outcome**, không phải chỉ trên predicted score.

---

### Confounding Bias trong Observational Study

Dataset này không phải RCT hoàn toàn — ngân hàng có xu hướng dùng cellular cho khách hàng trẻ hơn, income cao hơn. Có systematic difference giữa 2 nhóm treatment cần xử lý bằng:

- **IPW (Inverse Probability Weighting):** Reweight observations để tạo pseudo-population không có confounding.
- **Propensity Score Matching:** Ghép cặp khách cellular/telephone có đặc điểm tương tự nhau trước khi so sánh.
- **Double ML (nâng cao):** Dùng residualization để tách causal effect khỏi confounding — phù hợp khi muốn đẩy project lên mức senior.
