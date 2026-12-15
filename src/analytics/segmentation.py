from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features.rfm import build_rfm_features
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class SegmentationResult:
    """Container for customer segmentation outputs."""

    df_segmented: pd.DataFrame
    cluster_profiles: pd.DataFrame
    silhouette: float
    pca_explained_variance_ratio: list[float]


def run_customer_segmentation(
    df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> SegmentationResult:
    """Segment customers using pre-treatment RFM features, StandardScaler, PCA, and K-Means."""
    X_rfm = build_rfm_features(df)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_rfm)

    pca = PCA(n_components=2, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    labels = kmeans.fit_predict(X_scaled)

    # Deterministic subsample for fast silhouette calculation on 64k rows
    sample_size = min(10000, len(X_scaled))
    sil = float(silhouette_score(X_scaled, labels, sample_size=sample_size, random_state=random_state))

    df_out = df.copy()
    df_out["cluster_id"] = labels
    df_out["pca_1"] = X_pca[:, 0]
    df_out["pca_2"] = X_pca[:, 1]

    profiles = (
        df_out.groupby("cluster_id")
        .agg(
            n_customers=("recency", "count"),
            mean_recency=("recency", "mean"),
            mean_history=("history", "mean"),
            pct_mens=("mens", "mean"),
            pct_womens=("womens", "mean"),
            pct_newbie=("newbie", "mean"),
            conversion_rate=("conversion", "mean"),
            mean_spend=("spend", "mean"),
        )
        .reset_index()
    )

    logger.info(
        "Completed K-Means segmentation (k=%d): Silhouette=%.4f, PCA_var=%.2f%%",
        n_clusters,
        sil,
        sum(pca.explained_variance_ratio_) * 100,
    )

    return SegmentationResult(
        df_segmented=df_out,
        cluster_profiles=profiles,
        silhouette=sil,
        pca_explained_variance_ratio=[float(v) for v in pca.explained_variance_ratio_],
    )
