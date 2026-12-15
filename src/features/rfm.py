import numpy as np
import pandas as pd

PRE_TREATMENT_RFM_COLS = [
    "recency",
    "log_history",
    "mens",
    "womens",
    "dual_category",
    "newbie",
    "is_multichannel",
    "is_web",
]


def build_rfm_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build strictly pre-treatment RFM-style features without inventing frequency."""
    feat = pd.DataFrame(index=df.index)
    feat["recency"] = df["recency"].astype(float)
    feat["log_history"] = np.log1p(df["history"].astype(float))
    feat["mens"] = df["mens"].astype(int)
    feat["womens"] = df["womens"].astype(int)
    feat["dual_category"] = (df["mens"].astype(int) & df["womens"].astype(int)).astype(int)
    feat["newbie"] = df["newbie"].astype(int)
    feat["is_multichannel"] = (df["channel"] == "Multichannel").astype(int)
    feat["is_web"] = (df["channel"] == "Web").astype(int)
    return feat[PRE_TREATMENT_RFM_COLS]
