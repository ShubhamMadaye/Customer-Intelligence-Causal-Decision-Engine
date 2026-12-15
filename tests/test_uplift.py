import numpy as np
from src.causal.meta_learners import SLearner, TLearner, XLearner
from src.data.ingestion import load_config, load_raw_data
from src.evaluation.uplift_metrics import compute_decile_uplift, compute_uplift_and_qini_curves
from src.preprocessing.pipeline import joint_stratified_split


def test_meta_learners_and_uplift_curves():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    # Binary comparison: Mens E-Mail vs No E-Mail
    df_bin = df[df["segment"].isin(["Mens E-Mail", "No E-Mail"])].copy()
    df_bin["w_mens"] = (df_bin["segment"] == "Mens E-Mail").astype(int)

    splits = joint_stratified_split(df_bin, test_size=0.2, val_size=0.2, random_state=42)

    for learner_cls in [SLearner, TLearner, XLearner]:
        model = learner_cls(random_state=42).fit(splits.train, treatment_col="w_mens", target_col="conversion")
        preds = model.predict_uplift(splits.test)
        assert len(preds) == len(splits.test)
        assert np.isfinite(preds).all()

        res = compute_uplift_and_qini_curves(
            y_true=splits.test["conversion"].values,
            treatment=splits.test["w_mens"].values,
            uplift_scores=preds,
        )
        assert res.auuc > 0.0
        assert len(res.curve_df) == 21

        deciles = compute_decile_uplift(
            y_true=splits.test["conversion"].values,
            treatment=splits.test["w_mens"].values,
            uplift_scores=preds,
        )
        assert len(deciles) == 10
