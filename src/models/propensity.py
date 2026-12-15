from dataclasses import dataclass
from typing import Any
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

from src.preprocessing.pipeline import PRE_TREATMENT_COLS, build_preprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class PropensityBenchmarkResult:
    metrics_df: pd.DataFrame
    calibrated_models: dict[str, Any]
    test_predictions: dict[str, np.ndarray]


def train_and_evaluate_propensity_models(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    random_state: int = 42,
) -> PropensityBenchmarkResult:
    """Train, calibrate, and evaluate Logistic Regression, Random Forest, and LightGBM."""
    X_train = train_df[PRE_TREATMENT_COLS]
    y_train = train_df["conversion"].values
    X_test = test_df[PRE_TREATMENT_COLS]
    y_test = test_df["conversion"].values

    base_estimators = {
        "LogisticRegression": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=random_state),
        "RandomForest": LGBMClassifier(
            boosting_type="rf",
            n_estimators=150,
            max_depth=8,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=random_state,
            verbose=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=150, learning_rate=0.05, max_depth=5, class_weight="balanced", random_state=random_state, verbose=-1
        ),
    }

    rows = []
    calibrated_models: dict[str, Any] = {}
    test_predictions: dict[str, np.ndarray] = {}

    for name, est in base_estimators.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("clf", est)])
        # Calibrate probabilities via 3-fold isotonic/sigmoid CV on training data
        cal_method = "sigmoid" if name == "LogisticRegression" else "isotonic"
        cal_model = CalibratedClassifierCV(estimator=pipe, method=cal_method, cv=3)
        cal_model.fit(X_train, y_train)

        probs = cal_model.predict_proba(X_test)[:, 1]
        roc = float(roc_auc_score(y_test, probs))
        pr = float(average_precision_score(y_test, probs))
        ll = float(log_loss(y_test, probs))
        bs = float(brier_score_loss(y_test, probs))

        rows.append(
            {
                "model": name,
                "calibration": cal_method,
                "roc_auc": roc,
                "pr_auc": pr,
                "log_loss": ll,
                "brier_score": bs,
            }
        )
        calibrated_models[name] = cal_model
        test_predictions[name] = probs
        logger.info("%s (%s): ROC-AUC=%.4f, PR-AUC=%.4f, Brier=%.5f", name, cal_method, roc, pr, bs)

    return PropensityBenchmarkResult(
        metrics_df=pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True),
        calibrated_models=calibrated_models,
        test_predictions=test_predictions,
    )
