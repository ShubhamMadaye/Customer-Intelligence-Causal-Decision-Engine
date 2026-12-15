from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ShapExplanationResult:
    global_importance: pd.DataFrame
    shap_values: np.ndarray
    base_value: float


def compute_tree_shap(
    lgbm_model,
    X_transformed: np.ndarray,
    feature_names: list[str],
) -> ShapExplanationResult:
    """Compute exact TreeSHAP values using LightGBM's native pred_contrib=True."""
    raw_contrib = lgbm_model.booster_.predict(X_transformed, pred_contrib=True)
    shap_vals = raw_contrib[:, :-1]
    base_val = float(raw_contrib[0, -1])

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    global_df = (
        pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return ShapExplanationResult(
        global_importance=global_df,
        shap_values=shap_vals,
        base_value=base_val,
    )


def explain_local_customer(
    shap_values: np.ndarray,
    feature_names: list[str],
    row_idx: int,
) -> pd.DataFrame:
    """Return sorted feature contributions for a single customer prediction."""
    vals = shap_values[row_idx]
    return (
        pd.DataFrame({"feature": feature_names, "shap_value": vals, "abs_shap": np.abs(vals)})
        .sort_values("abs_shap", ascending=False)
        .drop(columns=["abs_shap"])
        .reset_index(drop=True)
    )
