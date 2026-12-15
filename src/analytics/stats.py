import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest

from src.utils.logger import get_logger

logger = get_logger(__name__)


def check_covariate_balance(df: pd.DataFrame) -> pd.DataFrame:
    """Verify randomized treatment assignment via ANOVA (numeric) and Chi-Square (categorical)."""
    results = []
    arms = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]

    numeric_cols = ["recency", "history", "mens", "womens", "newbie"]
    for col in numeric_cols:
        groups = [df.loc[df["segment"] == arm, col].values for arm in arms]
        f_stat, p_val = stats.f_oneway(*groups)
        results.append(
            {
                "feature": col,
                "test": "One-way ANOVA",
                "statistic": float(f_stat),
                "p_value": float(p_val),
                "balanced_at_0.05": bool(p_val >= 0.05),
            }
        )

    cat_cols = ["zip_code", "channel", "history_segment"]
    for col in cat_cols:
        contingency = pd.crosstab(df["segment"], df[col])
        chi2, p_val, _, _ = stats.chi2_contingency(contingency)
        results.append(
            {
                "feature": col,
                "test": "Chi-Square",
                "statistic": float(chi2),
                "p_value": float(p_val),
                "balanced_at_0.05": bool(p_val >= 0.05),
            }
        )

    return pd.DataFrame(results)


def compute_treatment_effects(df: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise ATE, 95% CIs, hypothesis tests, and multiple-testing corrections."""
    comparisons = [
        ("Mens E-Mail", "No E-Mail"),
        ("Womens E-Mail", "No E-Mail"),
        ("Mens E-Mail", "Womens E-Mail"),
    ]
    rows = []

    for trt, ctrl in comparisons:
        df_t = df[df["segment"] == trt]
        df_c = df[df["segment"] == ctrl]
        n_t, n_c = len(df_t), len(df_c)

        # Binary outcomes: visit and conversion
        for outcome in ["visit", "conversion"]:
            s_t, s_c = int(df_t[outcome].sum()), int(df_c[outcome].sum())
            p_t, p_c = s_t / n_t, s_c / n_c
            ate = p_t - p_c
            se = np.sqrt((p_t * (1 - p_t) / n_t) + (p_c * (1 - p_c) / n_c))
            ci_low, ci_high = ate - 1.96 * se, ate + 1.96 * se
            z_stat, p_val = proportions_ztest([s_t, s_c], [n_t, n_c])

            rows.append(
                {
                    "comparison": f"{trt} vs {ctrl}",
                    "outcome": outcome,
                    "test": "Two-Proportion Z-Test",
                    "mean_treated": float(p_t),
                    "mean_control": float(p_c),
                    "ate": float(ate),
                    "ci_95_low": float(ci_low),
                    "ci_95_high": float(ci_high),
                    "statistic": float(z_stat),
                    "p_value": float(p_val),
                }
            )

        # Continuous zero-inflated outcome: spend
        sp_t, sp_c = df_t["spend"].values, df_c["spend"].values
        m_t, m_c = float(np.mean(sp_t)), float(np.mean(sp_c))
        ate_sp = m_t - m_c
        se_sp = np.sqrt(np.var(sp_t, ddof=1) / n_t + np.var(sp_c, ddof=1) / n_c)
        ci_low_sp, ci_high_sp = ate_sp - 1.96 * se_sp, ate_sp + 1.96 * se_sp
        t_stat, p_val_t = stats.ttest_ind(sp_t, sp_c, equal_var=False)

        rows.append(
            {
                "comparison": f"{trt} vs {ctrl}",
                "outcome": "spend",
                "test": "Welch's t-test",
                "mean_treated": m_t,
                "mean_control": m_c,
                "ate": float(ate_sp),
                "ci_95_low": float(ci_low_sp),
                "ci_95_high": float(ci_high_sp),
                "statistic": float(t_stat),
                "p_value": float(p_val_t),
            }
        )

    res_df = pd.DataFrame(rows)
    _, p_bonf, _, _ = multipletests(res_df["p_value"], alpha=0.05, method="bonferroni")
    _, p_fdr, _, _ = multipletests(res_df["p_value"], alpha=0.05, method="fdr_bh")
    res_df["p_bonferroni"] = p_bonf
    res_df["p_fdr_bh"] = p_fdr
    res_df["significant_fdr_0.05"] = res_df["p_fdr_bh"] < 0.05

    logger.info("Computed %d pairwise treatment-effect hypothesis tests with Bonferroni & BH corrections.", len(res_df))
    return res_df
