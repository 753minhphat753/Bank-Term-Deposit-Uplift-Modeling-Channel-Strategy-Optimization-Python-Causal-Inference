# 📊 Uplift Modeling — Bank Term Deposit Campaign
## Optimizing Channel Allocation through Causal Inference

**Author:** Ducken  
**Tools Used:** Python (pandas, scikit-learn, matplotlib, seaborn)  
**Dataset:** UCI Bank Marketing Dataset  

---

## 📑 Table of Contents

[📌 1. Background & Overview](#1-background--overview)  
[📂 2. Dataset Description](#2-dataset-description)  
[🔍 3. Exploratory Analysis — What the Data Reveals](#3-exploratory-analysis--what-the-data-reveals)  
[🧮 4. Model Building](#4-model-building)  
[💡 5. Recommendations](#5-recommendations)  

---

## 1. 📌 Background & Overview

### Business Context

A Portuguese bank runs a telesales campaign for term deposit subscriptions, contacting customers through two channels: **cellular** and **telephone**. Looking at the raw numbers, the cellular channel appears to dramatically outperform telephone:

| Channel | Conversion Rate |
|---------|----------------|
| Cellular | **15.45%** |
| Telephone | **5.34%** |

At first glance, the conclusion seems obvious: invest more in cellular. But before making that call, a critical question must be answered —

> **Is the cellular channel genuinely more effective, or is the bank simply assigning its best customers to cellular from the start?**

If the answer is the latter, pouring more budget into cellular will yield diminishing returns. The bank needs a smarter strategy: identify *which specific customers* are actually influenced by the channel, and target only them.

### Business Questions

✔️ Does the cellular channel truly outperform telephone, or is the gap explained by customer quality differences?  
✔️ Which customers change their behavior *because of* the channel they receive?  
✔️ Which customers convert regardless of channel — and are therefore wasting the cellular budget?  
✔️ Are there customers for whom cellular contact is actively harmful?  
✔️ How can the bank reallocate its calling budget to maximize profit?

### Approach Overview

```
Raw data → Confounding Analysis → Propensity Score Model
       → IPW Adjustment → Uplift Model (T/S/X-Learner)
       → Customer Segmentation → Channel Recommendation
```

---

## 2. 📂 Dataset Description

### Data Source

- **Source:** UCI Machine Learning Repository — Bank Marketing Dataset  
- **Size:** 41,188 rows × 21 columns → after cleaning: **39,404 rows × 20 columns**  
- **Format:** CSV (semicolon-separated)  
- **Link Dataset**: https://www.kaggle.com/datasets/berkayalan/bank-marketing-data-set

### Column Reference

| Column | Type | Description |
|--------|------|-------------|
| `age` | int | Customer age |
| `job` | categorical | Type of job (admin, blue-collar, technician, etc.) |
| `marital` | categorical | Marital status (married, single, divorced) |
| `education` | categorical | Education level (basic.4y to university.degree) |
| `default` | categorical | Has credit in default? (yes/no/unknown) |
| `housing` | categorical | Has housing loan? (yes/no/unknown) |
| `loan` | categorical | Has personal loan? (yes/no/unknown) |
| `contact` | categorical | Contact channel — **our treatment variable** (cellular/telephone) |
| `month` | categorical | Month of last contact |
| `day_of_week` | categorical | Day of last contact |
| `campaign` | int | Number of contacts in this campaign |
| `pdays` | int | Days since last contact from previous campaign |
| `previous` | int | Number of contacts before this campaign |
| `poutcome` | categorical | Outcome of previous campaign (success/failure/nonexistent) |
| `emp.var.rate` | float | Employment variation rate (macro indicator) |
| `cons.price.idx` | float | Consumer price index |
| `cons.conf.idx` | float | Consumer confidence index |
| `euribor3m` | float | Euribor 3-month rate |
| `nr.employed` | float | Number of employees (quarterly indicator) |
| `subscribed` | categorical | **Target variable** — did client subscribe? (yes/no) |
| `duration` | int | ⚠️ **DROPPED** — call duration (known only after call ends → data leakage) |

### Key Variables for This Analysis

| Variable | Role | Value |
|----------|------|-------|
| `contact` | Treatment | cellular = 1, telephone = 0 |
| `subscribed` | Outcome | yes = 1, no = 0 |
| `propensity_score` | Derived | P(contact=cellular \| customer profile) |
| `CATE` | Model output | Estimated uplift score per customer |

### Data Cleaning Summary

| Issue | Finding | Action |
|-------|---------|--------|
| Duplicate rows | 1,784 rows (4.3%) | Removed |
| `duration` column | Post-outcome leakage | Dropped immediately |
| `default` unknown | 8,266 rows (20.9%) | Created binary flag `default_unknown` |
| Other unknowns (job, marital, education, housing, loan) | < 5% each | Retained as separate category |
| True NaN values | 0 | No action needed |

> ⚠️ **Why keep "unknown" as a category?** Customers who don't disclose their credit default status are behaviorally different from those who say "no default." The unknown status itself is a signal — it should not be replaced with a guess.

---

## 3. 🔍 Exploratory Analysis — What the Data Reveals

### The Core Problem: Is the 10pp Gap Real?

The bank currently sees a 10 percentage point gap in conversion rates. Before building any model, we need to determine how much of this gap is real channel uplift versus artificial inflation from customer selection.

We tested four hypotheses about whether the two channel groups start with fundamentally different customer profiles.

---

### H2a — Are the Two Groups Different in Age and Education?

> **![Age and Education by Channel](result/H2a_age_education.png)**
> *(Left: Boxplot of age by channel. Right: Bar chart of education distribution by channel.)*

**Statistical Tests:**
- Age (T-test): t = −0.323, **p = 0.7466** → No significant difference
- Education (Chi-square): χ² = 576.6, **p < 0.0001** → Highly significant

**📌 Observations:**
- Both groups have the same mean age (40.1 years) — age is not a confounding factor.
- The education distribution tells a different story: **cellular customers skew strongly toward university degrees**, while telephone customers are concentrated in basic education levels (4y/6y/9y).
- Customers with university degrees are more financially sophisticated and have stronger saving behaviors — this alone can explain part of the CR gap, independent of channel quality.

**💡 Business Insight:** The bank is not consciously targeting educated customers with cellular, but the pattern exists in the data. A university-degree customer placed in the telephone group would still convert at the telephone group's lower rate — not because telephone is worse, but because their profile is underrepresented in the telephone bucket.

---

### H2b — Do the Two Groups Have Different Job Profiles?

> **![Job Distribution by Channel](result/H2b_job.png)**
> *(Bar chart comparing job type distribution between cellular and telephone groups.)*

**Statistical Test:** Chi-square: χ² = 651.6, **p < 0.0001**

**📌 Observations:**

| Job Type | Cellular | Telephone | Direction |
|----------|----------|-----------|-----------|
| admin. | 27.0% | 21.9% | Cellular higher |
| blue-collar | 19.4% | **27.5%** | Telephone higher |
| technician | 17.6% | 14.0% | Cellular higher |
| services | 8.8% | **11.0%** | Telephone higher |
| student | 2.6% | 1.4% | Cellular higher |

**💡 Business Insight:** Cellular skews white-collar (admin, technician, management), while telephone skews blue-collar (blue-collar, services). This is the second confounding factor: white-collar workers typically have more stable incomes and a stronger propensity to save, making them inherently better candidates for a term deposit — regardless of which channel contacts them.

---

### H2d — Do the Two Groups Have Different Financial Status?

> **![Financial Status by Channel](result/H2d_financial.png)**
> *(Three bar charts: housing loan, personal loan, and credit default by channel.)*

**📌 Observations:**

| Variable | Finding | Practical Significance |
|----------|---------|----------------------|
| Housing loan | Cellular: 55.3% yes vs Telephone: 46.9% | ✅ Yes — homeowners signal middle-class profile |
| Personal loan | Cellular: 81.5% no vs Telephone: 82.3% | ❌ No — only 0.8% difference |
| Credit default | Cellular: 83.4% no vs Telephone: 71.7% | ✅ Yes — cellular group has cleaner credit |

> ⚡ **Important lesson:** With 39,404 rows, even a 0.8% difference in personal loans produces p < 0.0001. **Statistical significance ≠ practical significance.** Always look at the magnitude of the difference alongside the p-value.

**💡 Business Insight:** The bank is inadvertently assigning cellular to customers with cleaner financial profiles — more homeowners, fewer credit unknowns. Having a housing loan is not a negative signal here; it indicates a middle-class customer actively building assets, who also has disposable income for savings alongside the mortgage.

---

### H2c — Is the Bank Calling Its Best Leads via Cellular?

> **![Campaign History by Channel](result/H2c_poutcome.png)**
> *(Left: Previous campaign outcome distribution by channel. Right: Conversion rate by previous outcome and channel.)*

**Statistical Test:** Chi-square: χ² = **2,501.2** — the strongest signal in the entire analysis, **p < 0.0001**

**📌 Observations:**

| Previous Outcome | Cellular | Telephone |
|-----------------|----------|-----------|
| nonexistent (cold calls) | 79.2% | **97.3%** |
| failure | 15.7% | 2.0% |
| success (hot leads) | 5.1% | 0.7% |

And the conversion rates by group:

| Previous Outcome | CR Cellular | CR Telephone |
|-----------------|-------------|--------------|
| nonexistent | 12.4% | 4.8% |
| failure | 14.7% | 11.3% |
| **success** | **65.2%** | **64.1%** |

**💡 The Most Important Finding in This Analysis:**
When we control for previous campaign outcome, **cellular (65.2%) ≈ telephone (64.1%)** for customers with prior success. The channel itself adds almost nothing — the customer's prior experience is what drives conversion.

The bank uses cellular to follow up on hot leads (20.8% of cellular contacts had previous campaign history), while telephone is almost exclusively cold calls (97.3% nonexistent). **The 10pp raw gap is not a channel effect — it is a customer selection effect.**

---

### Confounding Factor Summary

**![Confounding Factor Summary](result/confounding_factors.png)**

**Conclusion from EDA:** The raw 15.45% vs 5.34% CR gap significantly overstates the true channel effect. The bank has been systematically assigning cellular to customers who are already better positioned to convert — better educated, white-collar, clean credit, and prior campaign successes. Before any model can be trusted, this bias must be corrected.

---

### Propensity Score Distribution — Verifying the Bias

The propensity score estimates the probability that each customer would be assigned to cellular based on their profile alone. A well-separated distribution confirms the confounding we found above.

> **![Propensity Score Distribution](result/propensity_distribution.png)**
> *(Left: Overlapping histogram of propensity scores by channel. Right: Boxplot of propensity score by group.)*

**📌 Observations:**
- Good overlap exists in the 0.3–0.75 range — these customers could plausibly be called by either channel.
- A distinct cluster at 0.85–0.97 contains almost exclusively cellular customers — these are the returning customers with prior campaign success (poutcome = success/failure) who the bank virtually always follows up via cellular.
- This cluster (2.78% of observations) constitutes a **positivity violation**: there are no comparable telephone customers at this propensity level, making causal comparison impossible. These customers were removed before modeling (trimmed).
- After adjustment, the true gap between cellular and telephone narrows from **10.11pp → 6.45pp** — a 36% reduction, confirming the confounding bias was substantial.

---

## 4. 🧮 Model Building

### What Problem Are We Solving?

Standard models ask: *"Who will subscribe?"* — these are **propensity models**, and they are not what we need here.

We need to ask: *"Who will subscribe **because** of cellular contact, and would not have subscribed with telephone?"* — this is an **uplift model**.

The difference in outcomes is called the **CATE (Conditional Average Treatment Effect)** — a score for each customer estimating how much their conversion probability increases when assigned cellular instead of telephone. A positive score means cellular helps; a negative score means cellular actively hurts.

### Models Compared

We tested three approaches, called **Meta-Learners**:

| Model | How It Works | Known Risk |
|-------|-------------|------------|
| **T-Learner** | Trains two separate models — one for cellular customers, one for telephone customers. Uplift = difference in predictions. | The telephone model has less data and noisier patterns → estimates can be unstable |
| **S-Learner** | Trains one model that treats channel as just another feature. Predicts outcome with and without cellular, takes the difference. | Tends to minimize the channel's influence (shrinkage) → underestimates who is truly persuadable |
| **X-Learner** | Uses each group's observed outcomes to estimate what *would have* happened under the other channel, then combines estimates weighted by propensity score. | More complex, but designed specifically for imbalanced group sizes |

All three models use **Gradient Boosting** as the underlying algorithm, and all incorporate the IPW weights to ensure they learn from a bias-corrected population.

### How We Measure Performance

**AUUC (Area Under Uplift Curve):** If we rank all customers from highest to lowest predicted uplift and progressively target them, does the actual uplift in those top customers stay high? A perfect model concentrates all genuinely persuadable customers at the top. AUUC > 0 means the model is better than random targeting.

**Qate Chart:** Divides customers into 10 groups (deciles) by predicted uplift score and measures the actual conversion rate difference in each group. A good model produces a staircase pattern — group 10 should have the highest actual uplift, group 1 the lowest (or negative).

**Qini Coefficient:** An alternative cumulative metric. Note: for observational data with unequal group sizes (63.5% cellular vs 36.5% telephone), Qini can produce misleading rankings — AUUC is the more reliable primary metric here.

### Model Comparison Results

| Metric | T-Learner | S-Learner | X-Learner |
|--------|-----------|-----------|-----------|
| Average CATE | 0.0464 | 0.0337 (−27%) | **0.0715** |
| CATE Variability (Std) | 0.1026 | 0.0632 (−38%) | 0.0830 |
| % Customers with Negative Uplift | 19.7% | **1.8%** | 14.3% |
| **AUUC** | 0.0673 | 0.0028 | **0.1586** |
| Qini Coefficient | 0.0173 | 0.0016 | −0.0009† |
| Qate Pattern | Noisy | Flat | **Monotonic ✅** |

> † X-Learner's negative Qini is a known artifact of observational data with imbalanced group sizes — it is not an indicator of poor performance. The AUUC tells the real story.

> **![Uplift Curve Comparison](result/uplift_curve.png)**
> *(Uplift Curve comparing T/S/X-Learner. X-Learner (green) sits well above the others and the random baseline throughout 0–60% of the population.)*

> **![Qate Chart Comparison](result/qate_chart.png)**
> *(Three Qate charts side by side. X-Learner's chart shows a clean staircase pattern — decile 10 at ~0.40 actual ATE, decile 1 negative. S-Learner is nearly flat. T-Learner is noisy.)*

> **![Qini Curve Comparison](result/qini_curve.png)**
> *(Qini curves for all three models. T-Learner leads here, but this reflects the metric's limitation with observational data — see note above.)*

### Why X-Learner Was Selected

**1. Best ranking quality (AUUC 0.1586 — 2.4× higher than T-Learner).** This means customers ranked in the top 20% by X-Learner's predicted uplift actually show 0.35–0.40 real conversion rate uplift, versus only 0.10 in the bottom-ranked group.

**2. Monotonic Qate chart — the gold standard of validation.** The staircase pattern from decile 1 to 10 confirms that the predicted scores genuinely correlate with actual treatment effects, not just noise.

**3. Purpose-built for this situation.** The bank's cellular group (63.5%) is nearly twice the size of the telephone group (36.5%). X-Learner was specifically designed for this imbalanced setting and uses the propensity score to intelligently blend estimates from both sides.

**4. S-Learner is dangerous here.** Its near-zero AUUC and 1.8% negative CATE rate means it essentially tells the bank to call everyone with cellular — including the 14% of customers for whom cellular is actively counterproductive.

---

## 5. 💡 Recommendations

### Understanding the Four Customer Groups

Using X-Learner's uplift scores combined with propensity scores, every customer in the dataset can be classified into one of four segments. The key insight: **the same channel does not work equally for all customers.**

> **![Customer Segment Profile](result/segment_profile.png)**
> *(Three charts: pie chart of segment distribution, CATE score distribution by segment, and actual conversion rate by segment.)*

---

### Group 1: Persuadables 🔴 — The Primary Target (20.5%)

**Who are they?** 7,844 customers with high uplift scores (CATE ~0.15) and moderate baseline conversion probability. Their current actual conversion rate is only 8.1%, but this is because they are receiving a mix of channels in the current setup.

**Why do they matter?** These are customers who genuinely convert *because* of cellular. Without the right channel, they are unlikely to subscribe. With it, the model predicts a meaningful increase in their conversion probability.

**🔹 Recommended Action: Prioritize these customers for CELLULAR calls.**

They are the true business case for the cellular channel — the customers whose behavior the channel actually changes.

---

### Group 2: Sure Things 🟡 — Save the Budget (5.2%)

**Who are they?** 2,007 customers who have a very high conversion rate (41.5%) regardless of channel. Their propensity scores are very high (mean 0.82), meaning they were almost always going to subscribe.

**Why do they matter?** These customers do not need cellular. They will subscribe if you call them with telephone — at half the cost. Spending cellular budget on them produces zero incremental return.

**🔹 Recommended Action: Switch these customers to TELEPHONE calls.**

The saving: 2,007 fewer cellular calls per campaign, with no loss in conversions.

---

### Group 3: Lost Causes ⚪ — Stop Spending (60.0%)

**Who are they?** 22,985 customers — the majority of the database — who show low uplift (CATE ~0.05) and a conversion rate of 9.3% regardless of what you do. Neither channel moves them significantly.

**Why do they matter?** This group is the single biggest drain on campaign resources. Calling 60% of your database with essentially no return is where most of the waste happens.

**🔹 Recommended Action: Exclude from active campaigns, or use lowest-cost touchpoints only.**

Reallocating the budget saved here funds higher-quality contacts with Persuadables and Sure Things.

---

### Group 4: Do Not Disturbs 🔴 — Handle with Extreme Care (14.3%)

**Who are they?** 5,473 customers with negative uplift scores (CATE = −0.03). Their actual conversion rate is 12.1% — which looks promising — but this rate is achieved when they are *not* targeted by cellular. Assigning them cellular contact reduces their conversion probability.

**Why do they matter?** This is the most dangerous group to misidentify. They look like reasonable prospects based on raw conversion rate, but cellular contact hurts them. This may be because they feel the cellular channel is intrusive, or because the act of being called disrupts an independent decision they were already making.

**🔹 Recommended Action: NEVER use cellular for this group.** If contact is warranted, use telephone or non-intrusive digital channels.

---

### ROI Impact

The financial case for uplift-based targeting is compelling. Under reasonable cost assumptions (cellular = 1 unit/call, telephone = 0.5 units/call, conversion value = 10 units):

| Strategy | Revenue | Cost | **Profit** | vs. Current |
|----------|---------|------|------------|-------------|
| Current: cellular for all | 42,640 | 38,309 | 4,331 | baseline |
| Uplift-based targeting | 21,310 | 8,848 | **12,462** | **+187.8%** 🚀 |

**What drives the +187.8% profit improvement?**

- Cost drops by **77%** — from 38,309 to 8,848 units — because cellular calls are concentrated on only 20.5% of customers (Persuadables) instead of everyone
- Sure Things are served by telephone at half the cost with no revenue loss
- 74.3% of the database (Lost Causes + Do Not Disturbs) is removed from cellular spend entirely

> ⚠️ **Note:** These ROI figures are based on cost assumptions since actual call costs were not available in the dataset. The profit improvement direction and magnitude are robust to reasonable changes in these assumptions.

---

### Campaign Decision Summary

| Segment | Size | Recommended Channel | Expected Outcome |
|---------|------|---------------------|-----------------|
| 🔴 Persuadables | 20.5% (7,844) | **Cellular — prioritize** | Higher conversion, true incremental gain |
| 🟡 Sure Things | 5.2% (2,007) | **Telephone — save cost** | Same conversion, lower cost |
| ⚪ Lost Causes | 60.0% (22,985) | **Exclude or minimal touch** | Poor ROI regardless of channel |
| 🔴 Do Not Disturbs | 14.3% (5,473) | **No cellular, ever** | Cellular actively reduces their conversion |

### The Bigger Picture

The analysis reveals that the bank's current approach — treating cellular as a universally superior channel — is a costly oversimplification. The data shows:

1. **60% of the customer base** (Lost Causes) simply does not respond meaningfully to either channel — calling them is largely wasted effort
2. **14% of customers** (Do Not Disturbs) are actively harmed by cellular contact — they convert better when left alone or reached by telephone
3. Only **20.5% of customers** are genuinely persuadable by cellular — and these are the only customers who justify the higher cellular cost
4. **5.2%** will subscribe regardless — and can be served cheaply

The recommended strategy concentrates cellular budget on the 1 in 5 customers where it actually makes a difference, eliminates waste on the 3 in 5 who don't respond, and avoids the 1 in 7 who are hurt by it.

---

*Dataset: UCI Bank Marketing | Methods: Chi-square Test, T-test, Logistic Regression (Propensity Score), IPW Trimming, T/S/X-Learner Meta-Learners, AUUC, Qate Chart, Customer Segmentation*
