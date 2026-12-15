import numpy as np
from src.data.ingestion import load_config, load_raw_data
from src.evaluation.policy_evaluation import evaluate_targeting_policies_ipw
from src.preprocessing.pipeline import joint_stratified_split


def test_ipw_policy_evaluation_runs():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    splits = joint_stratified_split(df, test_size=0.2, val_size=0.2, random_state=42)
    n = len(splits.test)

    rng = np.random.default_rng(42)
    res = evaluate_targeting_policies_ipw(
        test_df=splits.test,
        uplift_mens=rng.normal(0.007, 0.01, size=n),
        uplift_womens=rng.normal(0.003, 0.01, size=n),
        propensity_scores=rng.uniform(0.0, 0.05, size=n),
        budget=200.0,
        n_bootstrap=30,
    )
    assert len(res) == 3
    assert set(res["strategy"]) == {"Random Targeting", "Propensity Targeting", "Causal Uplift Targeting"}
    assert (res["marketing_cost"] <= 200.0 + 1e-9).all()
