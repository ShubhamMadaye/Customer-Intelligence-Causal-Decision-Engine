# Customer Intelligence & Causal Decision Engine

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Causal Inference: EconML / Uplift](https://img.shields.io/badge/Causal%20Inference-EconML%20%7C%20Uplift-green.svg)](https://github.com/microsoft/EconML)
[![Dashboard: Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red.svg)](https://streamlit.io/)

> **An Industry-Grade Customer Intelligence, Uplift Modeling, and Budget-Constrained Causal Decision Engine built on the Kevin Hillstrom Randomized Email Marketing Experiment.**

---

## 1. Executive Summary & Problem Formulation

In modern enterprise marketing analytics, standard machine learning pipelines formulate customer targeting as a **supervised classification problem**: predicting conversion probability $P(Y=1 \mid X)$.

This traditional approach suffers from a catastrophic conceptual flaw: **high propensity does not imply incremental lift**. High-propensity models disproportionately target *Sure Things* (customers who would have converted organically without an intervention). This results in wasted marketing capital, margin erosion via unnecessary discounting, and customer email fatigue.

This project implements a **Customer Intelligence & Causal Decision Engine** grounded in the **Neyman-Rubin Potential Outcomes Framework**. Instead of estimating baseline response, the engine estimates the **Conditional Average Treatment Effect (CATE)**:

$$\tau(X) = \mathbb{E}[Y(1) - Y(0) \mid X]$$

By identifying *Persuadables* (customers who only purchase when exposed to the campaign), the decision engine optimizes customer-level targeting policies under hard budget and margin constraints, maximizing net incremental revenue.

```
                             Treated (W = 1)
                           Purchases   Does Not Purchase
Control (W = 0)  Purchases   Sure Things    Sleeping Dogs
                            (Waste of $)   (Campaign Destroys Value)
                 Does Not    Persuadables   Lost Causes
                 Purchase   (TRUE TARGET)  (Zero Impact)
```

---

## 2. Dataset Architecture & Empirical Audit

The primary data foundation is the seminal **Kevin Hillstrom MineThatData E-Mail Analytics and Data Mining Challenge Dataset** (64,000 customers).

- **Data Provenance:** Original 2008 randomized e-mail marketing experiment across a 2-week observation window.
- **Integrity Check:** 0 missing values, 0 duplicate rows, 0 corrupted records.

### 2.1 Experimental Group Breakdown & Ground-Truth Metrics

| Experimental Arm | Customer Count ($N$) | Visits ($Y_{visit}=1$) | Visit Rate ($\%$) | Conversions ($Y_{conv}=1$) | Conversion Rate ($\%$) | Total Revenue (\$) | Mean Spend / Customer (\$) | Std Spend (\$) | Mean Spend / Converting Customer (\$) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **No E-Mail (Control)** | 21,306 | 2,262 | **10.62%** | 122 | **0.573%** | \$13,908.33 | \$0.6528 | \$11.59 | \$114.00 |
| **Womens E-Mail** | 21,387 | 3,238 | **15.14%** | 189 | **0.884%** | \$23,038.11 | \$1.0772 | \$15.12 | \$121.89 |
| **Mens E-Mail** | 21,307 | 3,894 | **18.28%** | 267 | **1.253%** | \$30,311.69 | \$1.4226 | \$17.75 | \$113.53 |
| **Overall Dataset** | **64,000** | **9,394** | **14.68%** | **578** | **0.903%** | **\$67,258.13** | **\$1.0509** | **\$15.02** | **\$116.36** |

### 2.2 Critical Empirical Properties
1. **Extreme Rare-Event Imbalance:** Only 578 of 64,000 customers converted ($0.903\%$). Control conversion is $0.573\%$. Models require class-imbalance resilience without calibration distortion.
2. **Extreme Zero-Inflation in Spend:** Spend is zero for $99.097\%$ of customers. When non-zero, spend ranges from \$29.99 to \$499.00 with heavy right-skew ($\mu = \$116.36, \text{median} = \$96.48$).
3. **Funnel Structure:**
   - $\text{Spend} > 0 \iff \text{Conversion} = 1$ (100% consistent across all 64,000 rows).
   - $\text{Conversion} = 1 \implies \text{Visit} = 1$ (no conversions occurred without an observed web visit).

---

## 3. Data Dictionary

| Variable Name | Type | Domain Role | Causal Category | Value Range / Categories | Description & Invariant Rules |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `recency` | Integer | Customer History | Pre-Treatment Covariate ($X_1$) | $[1, 12]$ (Months) | Months since last transaction before campaign launch. |
| `history_segment` | Categorical | Customer History | Pre-Treatment Covariate ($X_2$) | 7 bins (`$0 - $100` to `$1,000 +`) | Binned representation of `history`. |
| `history` | Float | Customer History | Pre-Treatment Covariate ($X_3$) | $[\$29.99, \$3,345.85]$ | Dollar spend in prior 12 months. |
| `mens` | Binary | Merchandising | Pre-Treatment Covariate ($X_4$) | $\{0, 1\}$ | $1$ if customer purchased Mens merchandise in prior year; $0$ otherwise. |
| `womens` | Binary | Merchandising | Pre-Treatment Covariate ($X_5$) | $\{0, 1\}$ | $1$ if customer purchased Womens merchandise in prior year; $0$ otherwise. |
| `zip_code` | Categorical | Geography | Pre-Treatment Covariate ($X_6$) | `{'Urban', 'Surburban', 'Rural'}` | Classification of customer zip code into urbanicity classes. |
| `newbie` | Binary | Tenure | Pre-Treatment Covariate ($X_7$) | $\{0, 1\}$ | $1$ if customer made their first purchase within past 12 months; $0$ if tenure $>12$ months. |
| `channel` | Categorical | Channel | Pre-Treatment Covariate ($X_8$) | `{'Web', 'Phone', 'Multichannel'}` | Purchase channel preference exhibited during baseline period. |
| `segment` | Categorical | Intervention | Treatment Variable ($W$) | `{'No E-Mail', 'Mens E-Mail', 'Womens E-Mail'}` | Randomized marketing intervention assigned to the customer. |
| `visit` | Binary | Funnel Step 1 | Post-Treatment Mediator ($M$) | $\{0, 1\}$ | Customer visited website within 2 weeks post-campaign. **Forbidden as model feature.** |
| `conversion` | Binary | Primary Target | Post-Treatment Outcome ($Y_{conv}$) | $\{0, 1\}$ | Customer purchased within 2 weeks post-campaign. |
| `spend` | Float | Financial Target | Post-Treatment Outcome ($Y_{spend}$) | $[\$0.00, \$499.00]$ | Revenue generated within 2 weeks post-campaign. |

---

## 4. Randomized Experimental Design & Causal Foundations

### 4.1 Neyman-Rubin Potential Outcomes
Let $W_i \in \{0, 1, 2\}$ represent treatment assignment (Control, Mens Email, Womens Email). Each customer has latent potential outcomes:
$$\left( Y_i(0), Y_i(1), Y_i(2) \right)$$

The observed outcome satisfies:
$$Y_i = \sum_{w=0}^2 Y_i(w) \cdot \mathbb{I}(W_i = w)$$

### 4.2 Causal Identification Assumptions
1. **SUTVA (Stable Unit Treatment Value Assumption):**
   - *No Interference:* Customer $i$'s decision is invariant to customer $j$'s treatment.
   - *No Hidden Treatment Variation:* Single, uniform creative dispatched per treatment arm.
2. **Unconfoundedness (Exchangeability):**
   $$(Y_i(0), Y_i(1), Y_i(2)) \perp W_i \mid X_i$$
   Guaranteed unconditionally via pseudorandom assignment ($W \perp X$).
3. **Positivity (Overlap):**
   $$0 < P(W_i = w \mid X_i = x) < 1 \quad \forall w, x$$
   Satisfied with $P(W=w) \approx \frac{1}{3}$ across all covariate slices.

### 4.3 Average Treatment Effects (ATE)
- **Mens E-Mail vs. Control (Conversion):**  
  $\widehat{\text{ATE}} = 1.2531\% - 0.5726\% = \mathbf{+0.6805\%}$ ($+118.8\%$ relative lift, $p = 1.15 \times 10^{-14}$)
- **Womens E-Mail vs. Control (Conversion):**  
  $\widehat{\text{ATE}} = 0.8837\% - 0.5726\% = \mathbf{+0.3111\%}$ ($+54.3\%$ relative lift, $p = 2.62 \times 10^{-4}$)
- **Mens E-Mail vs. Control (Spend per Customer):**  
  $\widehat{\text{ATE}} = \$1.4226 - \$0.6528 = \mathbf{+\$0.7698}$ per customer ($+117.9\%$ lift, $p = 9.40 \times 10^{-8}$)
- **Womens E-Mail vs. Control (Spend per Customer):**  
  $\widehat{\text{ATE}} = \$1.0772 - \$0.6528 = \mathbf{+\$0.4244}$ per customer ($+65.0\%$ lift, $p = 1.15 \times 10^{-3}$)

---

## 5. Causal Modeling & Machine Learning Methodology

### 5.1 Baseline Propensity Modeling
- **Models:** L2-Regularized Logistic Regression, Random Forest, LightGBM / XGBoost.
- **Imbalance Handling:** Stratified sampling, scale_pos_weight, PR-AUC loss alignment.
- **Probability Calibration:** Isotonic Regression & Platt Scaling evaluated by Brier Score and Expected Calibration Error (ECE).

### 5.2 Causal Uplift Meta-Learners
```
                        Pre-Treatment Covariates (X)
                                     │
           ┌─────────────────────────┼─────────────────────────┐
           ▼                         ▼                         ▼
      S-Learner                  T-Learner                 X-Learner
 (Single Model with W)      (Two Distinct Models)    (Imputed Counterfactuals)
  μ(X, W)                    μ₁(X) and μ₀(X)           Stage 1: μ₁(X), μ₀(X)
  τ(X) = μ(X,1) - μ(X,0)     τ(X) = μ₁(X) - μ₀(X)      Stage 2: D₁, D₀ imputed
                                                       Stage 3: Propensity Crossover
```

1. **S-Learner:** Single model $\mu(X, W)$; predicts uplift as $\hat{\tau}_S(X) = \hat{\mu}(X, 1) - \hat{\mu}(X, 0)$. Vulnerable to treatment regularization shrinkage.
2. **T-Learner:** Fits $\mu_1(X)$ and $\mu_0(X)$ independently. Avoids treatment shrinkage, but does not share common representations.
3. **X-Learner (Künzel et al., 2019):** Two-stage imputed counterfactual learner with propensity score crossover weighting. Specifically designed for extreme class imbalance.
4. **Causal Forest (EconML):** Non-parametric orthogonalized random forest estimating heterogeneous treatment effects with asymptotic confidence intervals.

### 5.3 Causal Evaluation Metrics
- **Cumulative Uplift Curve & AUUC:** Quantifies ranking efficiency of incremental responders.
- **Qini Curve & Qini Score ($Q$):** Corrects for local sample imbalance between treated and control arms in ranked percentiles.
- **Decile Monotonicity Verification:** Empirical confirmation that top-ranked deciles exhibit higher observed lift $(\bar{Y}_T - \bar{Y}_C)$ than bottom deciles.

---

## 6. Data Leakage Prevention Strategy

```
┌────────────────────────────────────────────────────────────────────────┐
│                        DATA LEAKAGE FIREWALL                           │
├──────────────────────────────────┬─────────────────────────────────────┤
│  Pre-Treatment Covariates (X)    │  Post-Treatment Variables (LEAKAGE) │
├──────────────────────────────────┼─────────────────────────────────────┤
│  recency                         │  visit      ──► COLLIDER / MEDIATOR │
│  history                         │  conversion ──► TARGET ONLY         │
│  mens, womens                    │  spend      ──► TARGET ONLY         │
│  zip_code                        │                                     │
│  newbie                          │  segment    ──► TREATMENT ASSIGNMENT│
│  channel                         │                 (Never a predictor  │
│                                  │                  in propensity)     │
└──────────────────────────────────┴─────────────────────────────────────┘
```

1. **Quarantine Post-Treatment Mediators:** `visit` occurs **after** treatment. Conditioning on `visit` when modeling conversion or uplift introduces collider stratification bias. `visit` is strictly quarantined.
2. **Out-of-Fold Preprocessing:** All encodings, scalings, and transformations reside inside `scikit-learn.pipeline.Pipeline` objects fitted strictly within training folds.
3. **Joint Stratified Splitting:** Splitting stratifies on the Cartesian product of treatment and conversion:
   $$S_i = (W_i, Y_i) \in \{0, 1, 2\} \times \{0, 1\}$$
   preserving marginal distributions across all folds.

---

## 7. Marketing Optimization & Decision Engine

Let:
- $\pi(X_i) \in \{0, 1, 2\}$ be the treatment allocation policy.
- $c_w$ be unit delivery cost ($c_1 = c_2 = \$0.05, c_0 = \$0.00$).
- $m$ be gross profit margin ($m = 40\%$).
- $\hat{\tau}_{spend}^{(w)}(X_i)$ be predicted continuous dollar uplift.
- $B$ be the marketing budget ceiling.

The engine solves a constrained Mixed-Integer Linear Program (MILP) / Greedy Knapsack:
$$\max_{\pi} \sum_{i=1}^N \sum_{w \in \{1, 2\}} \mathbb{I}(\pi(X_i) = w) \cdot \left[ m \cdot \hat{\tau}_{spend}^{(w)}(X_i) - c_w \right]$$
$$\text{subject to} \quad \sum_{i=1}^N \sum_{w \in \{1, 2\}} \mathbb{I}(\pi(X_i) = w) \cdot c_w \le B$$

Targeting is economically rational if and only if $\hat{\tau}_{spend}^{(w)}(X_i) > \frac{c_w}{m}$.

---

## 8. Repository Architecture

```
customer-intelligence-engine/
├── data/
│   ├── raw/
│   │   └── hillstrom_email_marketing.csv
│   └── processed/
├── notebooks/
│   ├── 01_data_quality.ipynb
│   ├── 02_exploratory_analysis.ipynb
│   ├── 03_statistical_analysis.ipynb
│   ├── 04_customer_segmentation.ipynb
│   ├── 05_conversion_prediction.ipynb
│   ├── 06_uplift_modelling.ipynb
│   └── 07_campaign_optimisation.ipynb
├── sql/
│   ├── schema.sql
│   └── customer_analysis.sql
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── ingestion.py
│   │   └── validation.py
│   ├── preprocessing/
│   │   └── pipeline.py
│   ├── features/
│   │   └── rfm.py
│   ├── analytics/
│   │   ├── eda.py
│   │   ├── stats.py
│   │   └── segmentation.py
│   ├── models/
│   │   ├── propensity.py
│   │   └── calibration.py
│   ├── causal/
│   │   ├── meta_learners.py
│   │   └── causal_forest.py
│   ├── optimisation/
│   │   └── budget_allocator.py
│   └── evaluation/
│       ├── uplift_metrics.py
│       └── curves.py
├── app/
│   ├── Home.py
│   └── pages/
│       ├── 01_Executive_Overview.py
│       ├── 02_Data_Quality_and_EDA.py
│       ├── 03_Customer_Segmentation.py
│       ├── 04_Conversion_Prediction.py
│       ├── 05_Uplift_and_Causal_Analysis.py
│       ├── 06_Campaign_Optimisation.py
│       ├── 07_Model_Evaluation.py
│       └── 08_Technical_Methodology.py
├── tests/
│   ├── test_data_ingestion.py
│   ├── test_causal_assumptions.py
│   ├── test_uplift_metrics.py
│   └── test_optimizer.py
├── configs/
│   └── config.yaml
├── requirements.txt
├── Dockerfile
├── README.md
└── .gitignore
```

---

## 9. Implementation Roadmap

- [x] **Phase 0: Research, Dataset Audit & Methodological Specification**
- [ ] **Phase 1: Environment, Data Engineering & SQL Schema**
  - Database schema (`sql/schema.sql`), integrity asserts, and window function SQL analytics (`sql/customer_analysis.sql`).
- [ ] **Phase 2: Exploratory Data Analysis & Statistical Testing**
  - Publication-grade EDA, covariate balance checks (ANOVA / $\chi^2$), hypothesis testing with multiple-comparison adjustments.
- [ ] **Phase 3: Customer Segmentation & Feature Engineering**
  - Pre-treatment RFM adaptation, PCA dimensionality reduction, and K-Means clustering with silhouette optimization.
- [ ] **Phase 4: Baseline Conversion Modeling (Propensity Engine)**
  - Regularized Logistic Regression, Random Forest, LightGBM/XGBoost, and probability calibration (Platt / Isotonic).
- [ ] **Phase 5: Uplift Modeling & Causal Inference**
  - Implementation of S-Learner, T-Learner, X-Learner, and Causal Forest; Qini and Cumulative Uplift curve generation.
- [ ] **Phase 6: Marketing Optimization & Budget Allocation Engine**
  - Knapsack / MILP optimization under financial constraints; comparison against propensity and random targeting baselines.
- [ ] **Phase 7: Model Explainability & Analytical Governance**
  - Global and local SHAP explanations; contrastive causal vs. predictive driver analysis.
- [ ] **Phase 8: Production Interactive Streamlit Application**
  - 8-page analytics dashboard with interactive budget and parameter scenario simulators.
- [ ] **Phase 9: Comprehensive Test Suite, Packaging & Final Review**
  - Pytest unit tests, Docker containerization, and final technical report.

---

## 10. Technical Risks & Mitigation Matrix

| Technical Risk | Methodological Implication | Production Mitigation Strategy |
| :--- | :--- | :--- |
| **Severe Class Imbalance ($0.9\%$ Conversion)** | Standard loss functions favor trivial majority predictions; high estimator variance. | Optimize for PR-AUC / Log-Loss; calibrate probabilities; deploy X-Learner designed for asymmetric sample distributions. |
| **Zero-Inflation in Spend ($99.1\%$ Zeros)** | Continuous regression models fail due to excessive point mass at zero. | Two-Part Hurdle Model: Part 1 predicts $P(\text{Conv}=1 \mid X, W)$, Part 2 predicts $E[\text{Spend} \mid \text{Conv}=1, X, W]$. |
| **Treatment Regularization Bias in S-Learner** | Tree models split predominantly on high-variance covariates $X$, shrinking treatment indicator $W$ to zero. | Benchmark against T-Learner and X-Learner; enforce explicit treatment splits where applicable. |
| **Short 2-Week Observation Window** | Data measures short-term campaign conversion, not multi-year customer lifetime value. | Explicitly bound problem scope; model observed historical monetary value ($M$) and short-term incremental profit without speculative extrapolation. |
| **Post-Treatment Conditioning (Collider Bias)** | Conditioning on intermediate visit behavior creates spurious correlations between treatment and outcome. | Strictly quarantine `visit` from the feature store ($X$). |

---

## 11. Authors & Academic Integrity

Built as an industry-grade Data Science, Applied Statistics, and Machine Learning Engineering flagship system.
Demonstrates:
- Causal Inference & Heterogeneous Treatment Effect Estimation
- Advanced SQL (CTEs, Window Functions, Analytical Aggregations)
- Probability Calibration & Rare-Event Machine Learning
- Constrained Mathematical Optimization
- Full Reproducibility & Software Engineering Best Practices
