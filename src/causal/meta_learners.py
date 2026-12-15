import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor

from src.preprocessing.pipeline import PRE_TREATMENT_COLS, build_preprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SLearner:
    """Single-model causal meta-learner: mu(X, W)."""

    def __init__(self, random_state: int = 42):
        self.preprocessor = build_preprocessor()
        self.model = LGBMClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=5, random_state=random_state, verbose=-1
        )

    def fit(self, df: pd.DataFrame, treatment_col: str, target_col: str = "conversion") -> "SLearner":
        X = self.preprocessor.fit_transform(df[PRE_TREATMENT_COLS])
        W = df[treatment_col].values.reshape(-1, 1)
        XW = np.hstack([X, W])
        y = df[target_col].values
        self.model.fit(XW, y)
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(df[PRE_TREATMENT_COLS])
        XW_1 = np.hstack([X, np.ones((len(X), 1))])
        XW_0 = np.hstack([X, np.zeros((len(X), 1))])
        return self.model.predict_proba(XW_1)[:, 1] - self.model.predict_proba(XW_0)[:, 1]


class TLearner:
    """Two-model causal meta-learner: mu_1(X) - mu_0(X)."""

    def __init__(self, random_state: int = 42):
        self.preprocessor = build_preprocessor()
        self.mu_1 = LGBMClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=5, random_state=random_state, verbose=-1
        )
        self.mu_0 = LGBMClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=5, random_state=random_state, verbose=-1
        )

    def fit(self, df: pd.DataFrame, treatment_col: str, target_col: str = "conversion") -> "TLearner":
        X = self.preprocessor.fit_transform(df[PRE_TREATMENT_COLS])
        w = df[treatment_col].values
        y = df[target_col].values

        self.mu_1.fit(X[w == 1], y[w == 1])
        self.mu_0.fit(X[w == 0], y[w == 0])
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(df[PRE_TREATMENT_COLS])
        return self.mu_1.predict_proba(X)[:, 1] - self.mu_0.predict_proba(X)[:, 1]


class XLearner:
    """Imputed counterfactual meta-learner (Kunzel et al., 2019) for imbalanced outcomes."""

    def __init__(self, random_state: int = 42):
        self.preprocessor = build_preprocessor()
        self.mu_1 = LGBMClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=5, random_state=random_state, verbose=-1
        )
        self.mu_0 = LGBMClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=5, random_state=random_state, verbose=-1
        )
        self.tau_1 = LGBMRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=random_state, verbose=-1
        )
        self.tau_0 = LGBMRegressor(
            n_estimators=150, learning_rate=0.05, max_depth=4, random_state=random_state, verbose=-1
        )
        self.propensity_w = 0.5

    def fit(self, df: pd.DataFrame, treatment_col: str, target_col: str = "conversion") -> "XLearner":
        X = self.preprocessor.fit_transform(df[PRE_TREATMENT_COLS])
        w = df[treatment_col].values
        y = df[target_col].values
        self.propensity_w = float(np.mean(w))

        # Stage 1: Outcome models
        self.mu_1.fit(X[w == 1], y[w == 1])
        self.mu_0.fit(X[w == 0], y[w == 0])

        # Stage 2: Impute counterfactual treatment effects
        d_1 = y[w == 1] - self.mu_0.predict_proba(X[w == 1])[:, 1]
        d_0 = self.mu_1.predict_proba(X[w == 0])[:, 1] - y[w == 0]

        # Stage 3: Second-stage CATE regressions
        self.tau_1.fit(X[w == 1], d_1)
        self.tau_0.fit(X[w == 0], d_0)
        return self

    def predict_uplift(self, df: pd.DataFrame) -> np.ndarray:
        X = self.preprocessor.transform(df[PRE_TREATMENT_COLS])
        e = self.propensity_w
        return e * self.tau_0.predict(X) + (1.0 - e) * self.tau_1.predict(X)
