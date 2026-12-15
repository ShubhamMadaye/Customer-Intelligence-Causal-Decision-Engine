from dataclasses import dataclass
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = ["recency", "history"]
BINARY_FEATURES = ["mens", "womens", "newbie"]
CATEGORICAL_FEATURES = ["zip_code", "channel"]
PRE_TREATMENT_COLS = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES


@dataclass
class DatasetSplits:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def joint_stratified_split(
    df: pd.DataFrame,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> DatasetSplits:
    """Split data into train/val/test preserving joint (treatment x conversion) distribution."""
    strat_key = df["segment"].astype(str) + "_" + df["conversion"].astype(str)

    train_val, test = train_test_split(
        df,
        test_size=test_size,
        stratify=strat_key,
        random_state=random_state,
    )

    strat_tv = train_val["segment"].astype(str) + "_" + train_val["conversion"].astype(str)
    relative_val_size = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val_size,
        stratify=strat_tv,
        random_state=random_state,
    )

    return DatasetSplits(
        train=train.reset_index(drop=True),
        val=val.reset_index(drop=True),
        test=test.reset_index(drop=True),
    )


def build_preprocessor() -> ColumnTransformer:
    """Build out-of-fold safe preprocessor for pre-treatment covariates."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("bin", "passthrough", BINARY_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
