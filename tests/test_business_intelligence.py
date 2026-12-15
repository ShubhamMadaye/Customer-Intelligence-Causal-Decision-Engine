import numpy as np
from src.analytics.business_intelligence import run_business_diagnosis
from src.data.ingestion import load_config, load_raw_data
from src.evaluation.policy_evaluation import evaluate_targeting_policies_ipw
from src.preprocessing.pipeline import joint_stratified_split


def test_business_diagnosis_and_recommendations():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    splits = joint_stratified_split(df, test_size=0.2, val_size=0.2, random_state=42)
    n = len(splits.test)

    rng = np.random.default_rng(42)
    uplift_m = rng.normal(0.007, 0.01, size=n)
    uplift_w = rng.normal(0.003, 0.01, size=n)
    prop = rng.uniform(0.0, 0.05, size=n)

    policy_df = evaluate_targeting_policies_ipw(
        test_df=splits.test,
        uplift_mens=uplift_m,
        uplift_womens=uplift_w,
        propensity_scores=prop,
        budget=200.0,
        n_bootstrap=20,
    )

    diag = run_business_diagnosis(splits.test, uplift_m, uplift_w, prop, policy_df)
    assert len(diag.segment_performance) > 0
    assert len(diag.opportunity_summary) == 4
    assert len(diag.recommendations) >= 3
    assert len(diag.action_plan) == len(diag.recommendations)
    assert set(diag.action_plan.columns) >= {"priority", "problem_identified", "recommended_intervention", "kpi_to_monitor"}
