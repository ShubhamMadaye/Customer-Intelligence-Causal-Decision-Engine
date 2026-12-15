# Technical Report: Customer Intelligence & Causal Decision Engine

## 1. Problem Statement & Business Context
Conventional marketing systems target customers by predicting baseline conversion probability $P(Y=1 \mid X)$. This wastes budget on *Sure Things* (customers who would purchase organically) and risks alienating *Sleeping Dogs*. This system reframes targeting as **heterogeneous treatment effect estimation** ($\tau(X) = \mathbb{E}[Y(1) - Y(0) \mid X]$) coupled with **budget-constrained profit optimization**.

## 2. Dataset & Experimental Design
- **Source:** Kevin Hillstrom MineThatData E-Mail Analytics Dataset ($N = 64,000$ customers).
- **Arms:** `No E-Mail` ($21,306$), `Mens E-Mail` ($21,307$), `Womens E-Mail` ($21,387$).
- **Data Quality:** 0 missing values, 0 duplicate rows, 0 funnel invariant violations ($\text{Spend} > 0 \iff \text{Conversion} = 1 \implies \text{Visit} = 1$).
- **Covariate Balance:** One-way ANOVA and $\chi^2$ tests confirm all 8 pre-treatment covariates are balanced across arms ($p \ge 0.05$), validating unconfoundedness.

## 3. Statistical Findings
- **Mens E-Mail vs. Control:** $+0.6805\%$ conversion lift ($+118.8\%$ relative, $p < 10^{-13}$); $+\$0.7698$ spend lift per customer.
- **Womens E-Mail vs. Control:** $+0.3111\%$ conversion lift ($+54.3\%$ relative, $p = 2.62 \times 10^{-4}$); $+\$0.4244$ spend lift per customer.
- All 9 pairwise comparisons remain statistically significant after Bonferroni and Benjamini-Hochberg FDR corrections.

## 4. Modeling & Causal Architecture
- **Data Leakage Firewall:** `visit` is quarantined as a post-treatment mediator; train/val/test splits use joint stratification over `(segment x conversion)`.
- **Propensity Baselines:** Calibrated Logistic Regression, Random Forest (`LGBMClassifier(boosting_type="rf")`), and LightGBM evaluated via ROC-AUC, PR-AUC, Log Loss, and Brier Score.
- **Causal Meta-Learners:** S-Learner, T-Learner, and X-Learner evaluated via Cumulative Uplift Curves (AUUC), Qini Coefficient, and empirical decile lift.
- **Optimization:** Ranks customers by expected incremental profit $m \cdot \text{AOV} \cdot \hat{\tau}_w(X_i) - c_w$ and allocates treatments under budget $B$.

## 5. Limitations & Future Improvements
- **2-Week Observation Window:** Captures short-term campaign response rather than multi-year Customer Lifetime Value (CLV).
- **Severe Class Imbalance ($0.903\%$):** Mitigated via probability calibration and X-Learner counterfactual imputation.
- **Future Work:** Incorporate multi-arm Doubly Robust (DR-Learner) estimators and continuous two-part hurdle spend models.
