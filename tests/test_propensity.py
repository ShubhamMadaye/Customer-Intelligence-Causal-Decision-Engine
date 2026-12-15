from src.data.ingestion import load_config, load_raw_data
from src.models.propensity import train_and_evaluate_propensity_models
from src.preprocessing.pipeline import PRE_TREATMENT_COLS, joint_stratified_split


def test_joint_stratified_split_preserves_distributions():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    splits = joint_stratified_split(df, test_size=0.2, val_size=0.2, random_state=42)

    assert len(splits.train) + len(splits.val) + len(splits.test) == 64000
    assert abs(splits.train["conversion"].mean() - splits.test["conversion"].mean()) < 0.001
    for forbidden in ["visit", "conversion", "spend", "segment"]:
        assert forbidden not in PRE_TREATMENT_COLS


def test_propensity_models_train_and_calibrate():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    splits = joint_stratified_split(df, test_size=0.2, val_size=0.2, random_state=42)

    res = train_and_evaluate_propensity_models(splits.train, splits.test, random_state=42)
    assert len(res.metrics_df) == 3
    assert (res.metrics_df["roc_auc"] > 0.50).all()
    assert (res.metrics_df["brier_score"] < 0.05).all()
    for probs in res.test_predictions.values():
        assert len(probs) == len(splits.test)
        assert (probs >= 0.0).all() and (probs <= 1.0).all()
