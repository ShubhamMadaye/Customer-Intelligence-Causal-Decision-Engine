from src.analytics.segmentation import run_customer_segmentation
from src.data.ingestion import load_config, load_raw_data
from src.features.rfm import PRE_TREATMENT_RFM_COLS, build_rfm_features


def test_rfm_features_no_leakage():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"]).head(200)
    X_rfm = build_rfm_features(df)

    assert list(X_rfm.columns) == PRE_TREATMENT_RFM_COLS
    for forbidden in ["visit", "conversion", "spend", "segment"]:
        assert forbidden not in X_rfm.columns


def test_customer_segmentation_outputs():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    res = run_customer_segmentation(df, n_clusters=4, random_state=42)

    assert len(res.cluster_profiles) == 4
    assert res.cluster_profiles["n_customers"].sum() == 64000
    assert 0.0 < res.silhouette < 1.0
    assert len(res.pca_explained_variance_ratio) == 2
