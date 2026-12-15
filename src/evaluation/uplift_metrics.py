from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class UpliftCurveResult:
    curve_df: pd.DataFrame
    auuc: float
    qini_coefficient: float


def compute_uplift_and_qini_curves(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    n_bins: int = 20,
) -> UpliftCurveResult:
    """Compute Cumulative Uplift Curve, AUUC, Qini Curve, and Qini Coefficient."""
    df = pd.DataFrame({"y": y_true, "w": treatment, "score": uplift_scores})
    df = df.sort_values("score", ascending=False).reset_index(drop=True)

    n = len(df)
    indices = np.linspace(0, n, n_bins + 1, dtype=int)
    rows = [{"fraction": 0.0, "cum_uplift": 0.0, "qini": 0.0, "random_qini": 0.0}]

    total_t = (df["w"] == 1).sum()
    total_c = (df["w"] == 0).sum()
    total_y_t = df.loc[df["w"] == 1, "y"].sum()
    total_y_c = df.loc[df["w"] == 0, "y"].sum()
    overall_qini = float(total_y_t - total_y_c * (total_t / max(total_c, 1)))

    for idx in indices[1:]:
        sub = df.iloc[:idx]
        n_t = (sub["w"] == 1).sum()
        n_c = (sub["w"] == 0).sum()
        y_t = sub.loc[sub["w"] == 1, "y"].sum()
        y_c = sub.loc[sub["w"] == 0, "y"].sum()

        rate_t = y_t / n_t if n_t > 0 else 0.0
        rate_c = y_c / n_c if n_c > 0 else 0.0
        cum_uplift = (rate_t - rate_c) * (n_t + n_c)
        qini = y_t - y_c * (n_t / n_c) if n_c > 0 else 0.0
        frac = idx / n

        rows.append(
            {
                "fraction": float(frac),
                "cum_uplift": float(cum_uplift),
                "qini": float(qini),
                "random_qini": float(frac * overall_qini),
            }
        )

    curve_df = pd.DataFrame(rows)
    auuc = float(np.trapezoid(curve_df["cum_uplift"], curve_df["fraction"]))
    qini_area = float(np.trapezoid(curve_df["qini"] - curve_df["random_qini"], curve_df["fraction"]))

    return UpliftCurveResult(curve_df=curve_df, auuc=auuc, qini_coefficient=qini_area)


def compute_decile_uplift(
    y_true: np.ndarray,
    treatment: np.ndarray,
    uplift_scores: np.ndarray,
    n_deciles: int = 10,
) -> pd.DataFrame:
    """Compute observed empirical lift across predicted uplift deciles."""
    df = pd.DataFrame({"y": y_true, "w": treatment, "score": uplift_scores})
    df["decile"] = pd.qcut(df["score"].rank(method="first", ascending=False), q=n_deciles, labels=range(1, n_deciles + 1))

    rows = []
    for d, grp in df.groupby("decile", observed=True):
        t_grp = grp[grp["w"] == 1]["y"]
        c_grp = grp[grp["w"] == 0]["y"]
        obs_lift = float(t_grp.mean() - c_grp.mean()) if len(t_grp) > 0 and len(c_grp) > 0 else 0.0
        rows.append({"decile": int(d), "n_customers": len(grp), "observed_lift": obs_lift})

    return pd.DataFrame(rows)
