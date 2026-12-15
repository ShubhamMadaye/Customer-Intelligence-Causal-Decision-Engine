import numpy as np
import pandas as pd


def evaluate_targeting_policies_ipw(
    test_df: pd.DataFrame,
    uplift_mens: np.ndarray,
    uplift_womens: np.ndarray,
    propensity_scores: np.ndarray,
    budget: float = 300.0,
    unit_cost: float = 0.05,
    gross_margin: float = 0.40,
    n_bootstrap: int = 200,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Unbiased out-of-sample policy evaluation on held-out randomized test data using IPW.
    Compares Random, Propensity, and Causal Uplift targeting under identical budget.
    """
    n = len(test_df)
    max_emails = min(n, int(budget // unit_cost) if unit_cost > 0 else n)
    rng = np.random.default_rng(random_state)

    # Empirical treatment probabilities in the randomized test set
    arm_probs = test_df["segment"].value_counts(normalize=True).to_dict()
    p_ctrl = arm_probs["No E-Mail"]
    p_mens = arm_probs["Mens E-Mail"]
    p_womens = arm_probs["Womens E-Mail"]

    w_obs = test_df["segment"].values
    conv_obs = test_df["conversion"].values.astype(float)
    spend_obs = test_df["spend"].values.astype(float)

    # Baseline (Control) expected conversion & spend per customer
    ctrl_mask = w_obs == "No E-Mail"
    base_conv_rate = float(conv_obs[ctrl_mask].mean())
    base_spend_mean = float(spend_obs[ctrl_mask].mean())

    # 1. Uplift policy: pick best arm (Mens=1, Womens=2) if expected profit > 0
    best_arm = np.where(uplift_mens >= uplift_womens, "Mens E-Mail", "Womens E-Mail")
    best_uplift = np.maximum(uplift_mens, uplift_womens)
    uplift_idx = np.argsort(-best_uplift)[:max_emails]
    uplift_policy = np.full(n, "No E-Mail", dtype=object)
    uplift_policy[uplift_idx] = best_arm[uplift_idx]

    # 2. Propensity policy: pick top propensity customers, assign Mens E-Mail (higher ATE arm)
    prop_idx = np.argsort(-propensity_scores)[:max_emails]
    prop_policy = np.full(n, "No E-Mail", dtype=object)
    prop_policy[prop_idx] = "Mens E-Mail"

    # 3. Random policy: pick random customers, assign Mens E-Mail
    rand_idx = rng.choice(n, size=max_emails, replace=False)
    rand_policy = np.full(n, "No E-Mail", dtype=object)
    rand_policy[rand_idx] = "Mens E-Mail"

    policies = {
        "Random Targeting": rand_policy,
        "Propensity Targeting": prop_policy,
        "Causal Uplift Targeting": uplift_policy,
    }

    prob_map = {"No E-Mail": p_ctrl, "Mens E-Mail": p_mens, "Womens E-Mail": p_womens}
    rows = []

    for name, policy in policies.items():
        matched = w_obs == policy
        weights = np.array([1.0 / prob_map[a] if m else 0.0 for a, m in zip(policy, matched)])

        # IPW estimates of total conversions & spend under the policy
        ipw_conv_per_cust = weights * conv_obs
        ipw_spend_per_cust = weights * spend_obs

        inc_conv = float((ipw_conv_per_cust.mean() - base_conv_rate) * n)
        inc_rev = float((ipw_spend_per_cust.mean() - base_spend_mean) * n)
        n_targeted = int((policy != "No E-Mail").sum())
        cost = float(n_targeted * unit_cost)
        inc_profit = float(gross_margin * inc_rev - cost)
        cost_per_inc_conv = float(cost / inc_conv) if inc_conv > 0 else float("inf")
        romi = float((inc_profit / cost) * 100.0) if cost > 0 else 0.0

        # Bootstrap 95% CI for Incremental Profit
        boot_profits = []
        for _ in range(n_bootstrap):
            b_idx = rng.integers(0, n, size=n)
            b_rev = (ipw_spend_per_cust[b_idx].mean() - base_spend_mean) * n
            boot_profits.append(gross_margin * b_rev - cost)
        ci_low, ci_high = np.percentile(boot_profits, [2.5, 97.5])

        rows.append(
            {
                "strategy": name,
                "n_targeted": n_targeted,
                "marketing_cost": cost,
                "inc_conversions": inc_conv,
                "inc_revenue": inc_rev,
                "inc_profit": inc_profit,
                "profit_ci_95_low": float(ci_low),
                "profit_ci_95_high": float(ci_high),
                "cost_per_inc_conv": cost_per_inc_conv,
                "romi_pct": romi,
            }
        )

    return pd.DataFrame(rows)
