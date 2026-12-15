import numpy as np
from src.optimisation.budget_allocator import (
    compare_targeting_strategies,
    optimize_campaign_allocation,
    run_sensitivity_analysis,
)


def test_optimizer_respects_budget_and_profitability():
    rng = np.random.default_rng(42)
    uplift_m = rng.normal(0.007, 0.01, size=1000)
    uplift_w = rng.normal(0.003, 0.01, size=1000)

    res = optimize_campaign_allocation(uplift_m, uplift_w, unit_cost=0.05, gross_margin=0.40, budget=10.0)
    assert res.total_cost <= 10.0 + 1e-9
    assert res.n_targeted <= 200
    assert res.expected_incremental_profit >= 0.0


def test_strategy_comparison_and_sensitivity():
    rng = np.random.default_rng(42)
    uplift = rng.normal(0.007, 0.01, size=1000)
    propensity = rng.uniform(0.001, 0.05, size=1000)

    comp = compare_targeting_strategies(uplift, propensity, budget=10.0)
    assert len(comp) == 3
    assert comp.iloc[0]["strategy"] == "Causal Uplift"

    sens = run_sensitivity_analysis(uplift, uplift * 0.5, budget=10.0)
    assert len(sens) == 9
