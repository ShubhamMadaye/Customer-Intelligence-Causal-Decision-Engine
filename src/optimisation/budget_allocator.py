from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class OptimizationResult:
    assigned_arm: np.ndarray
    expected_incremental_conversions: float
    expected_incremental_revenue: float
    total_cost: float
    expected_incremental_profit: float
    budget_utilization: float
    n_targeted: int


def optimize_campaign_allocation(
    uplift_mens: np.ndarray,
    uplift_womens: np.ndarray,
    avg_order_value: float = 116.36,
    unit_cost: float = 0.05,
    gross_margin: float = 0.40,
    budget: float = 500.0,
) -> OptimizationResult:
    """Allocate Mens/Womens email treatments to maximize incremental profit under budget B."""
    n = len(uplift_mens)
    profit_mens = gross_margin * avg_order_value * uplift_mens - unit_cost
    profit_womens = gross_margin * avg_order_value * uplift_womens - unit_cost

    best_arm = np.where(profit_mens >= profit_womens, 1, 2)
    best_profit = np.maximum(profit_mens, profit_womens)
    best_uplift = np.where(best_arm == 1, uplift_mens, uplift_womens)

    # Only target customers with strictly positive expected incremental profit
    eligible_idx = np.where(best_profit > 0.0)[0]
    sorted_eligible = eligible_idx[np.argsort(-best_profit[eligible_idx])]

    max_emails = int(budget // unit_cost) if unit_cost > 0 else n
    selected_idx = sorted_eligible[:max_emails]

    assigned_arm = np.zeros(n, dtype=int)
    assigned_arm[selected_idx] = best_arm[selected_idx]

    n_targeted = len(selected_idx)
    total_cost = float(n_targeted * unit_cost)
    exp_inc_conv = float(best_uplift[selected_idx].sum())
    exp_inc_rev = float(exp_inc_conv * avg_order_value)
    exp_inc_profit = float(best_profit[selected_idx].sum())
    utilization = float(total_cost / budget) if budget > 0 else 0.0

    logger.info(
        "Optimized allocation: targeted=%d, cost=$%.2f (%.1f%% budget), exp_profit=$%.2f",
        n_targeted,
        total_cost,
        utilization * 100,
        exp_inc_profit,
    )

    return OptimizationResult(
        assigned_arm=assigned_arm,
        expected_incremental_conversions=exp_inc_conv,
        expected_incremental_revenue=exp_inc_rev,
        total_cost=total_cost,
        expected_incremental_profit=exp_inc_profit,
        budget_utilization=utilization,
        n_targeted=n_targeted,
    )


def compare_targeting_strategies(
    uplift_scores: np.ndarray,
    propensity_scores: np.ndarray,
    avg_order_value: float = 116.36,
    unit_cost: float = 0.05,
    gross_margin: float = 0.40,
    budget: float = 500.0,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare Causal Uplift vs Propensity vs Random targeting under identical budget."""
    n = len(uplift_scores)
    max_emails = min(n, int(budget // unit_cost) if unit_cost > 0 else n)
    rng = np.random.default_rng(random_state)

    strategies = {
        "Causal Uplift": np.argsort(-uplift_scores)[:max_emails],
        "Propensity Score": np.argsort(-propensity_scores)[:max_emails],
        "Random Targeting": rng.choice(n, size=max_emails, replace=False),
    }

    rows = []
    for name, idx in strategies.items():
        exp_conv = float(uplift_scores[idx].sum())
        exp_rev = exp_conv * avg_order_value
        cost = len(idx) * unit_cost
        exp_profit = gross_margin * exp_rev - cost
        rows.append(
            {
                "strategy": name,
                "n_targeted": len(idx),
                "total_cost": cost,
                "expected_inc_conversions": exp_conv,
                "expected_inc_revenue": exp_rev,
                "expected_inc_profit": exp_profit,
            }
        )

    return pd.DataFrame(rows).sort_values("expected_inc_profit", ascending=False).reset_index(drop=True)


def run_sensitivity_analysis(
    uplift_mens: np.ndarray,
    uplift_womens: np.ndarray,
    budget: float = 500.0,
    costs: list[float] | None = None,
    margins: list[float] | None = None,
) -> pd.DataFrame:
    """Evaluate expected incremental profit across unit cost and gross margin grids."""
    costs = costs or [0.02, 0.05, 0.10]
    margins = margins or [0.30, 0.40, 0.50]
    rows = []
    for c in costs:
        for m in margins:
            res = optimize_campaign_allocation(
                uplift_mens=uplift_mens,
                uplift_womens=uplift_womens,
                unit_cost=c,
                gross_margin=m,
                budget=budget,
            )
            rows.append(
                {
                    "unit_cost": c,
                    "gross_margin": m,
                    "n_targeted": res.n_targeted,
                    "total_cost": res.total_cost,
                    "expected_inc_profit": res.expected_incremental_profit,
                }
            )
    return pd.DataFrame(rows)
