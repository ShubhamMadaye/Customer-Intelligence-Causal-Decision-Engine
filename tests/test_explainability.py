from src.analytics.explainability import compute_tree_shap, explain_local_customer
from src.causal.meta_learners import TLearner
from src.data.ingestion import load_config, load_raw_data
from src.preprocessing.pipeline import PRE_TREATMENT_COLS, joint_stratified_split


def test_tree_shap_global_and_local():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    df_bin = df[df["segment"].isin(["Mens E-Mail", "No E-Mail"])].copy()
    df_bin["w_mens"] = (df_bin["segment"] == "Mens E-Mail").astype(int)

    splits = joint_stratified_split(df_bin, test_size=0.2, val_size=0.2, random_state=42)
    t_learner = TLearner(random_state=42).fit(splits.train, treatment_col="w_mens", target_col="conversion")

    X_test_t = t_learner.preprocessor.transform(splits.test[PRE_TREATMENT_COLS].head(200))
    feat_names = list(t_learner.preprocessor.get_feature_names_out())

    res = compute_tree_shap(t_learner.mu_1, X_test_t, feat_names)
    assert len(res.global_importance) == len(feat_names)
    assert res.shap_values.shape == (200, len(feat_names))

    local_df = explain_local_customer(res.shap_values, feat_names, row_idx=0)
    assert len(local_df) == len(feat_names)
