from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)


def generate_eda_figures(df: pd.DataFrame, output_dir: str | Path = "reports/figures") -> list[Path]:
    """Generate and save publication-grade EDA figures answering key analytical questions."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    saved_files: list[Path] = []

    # 1. Conversion Rate & Mean Spend by Treatment Arm
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    order = ["No E-Mail", "Womens E-Mail", "Mens E-Mail"]
    sns.barplot(data=df, x="segment", y="conversion", order=order, ax=axes[0], errorbar=("ci", 95), palette="viridis", hue="segment", legend=False)
    axes[0].set_title("Conversion Rate by Treatment Arm (95% CI)")
    axes[0].set_ylabel("Conversion Rate")
    axes[0].set_xlabel("")

    sns.barplot(data=df, x="segment", y="spend", order=order, ax=axes[1], errorbar=("ci", 95), palette="viridis", hue="segment", legend=False)
    axes[1].set_title("Mean Spend per Customer by Treatment Arm (95% CI)")
    axes[1].set_ylabel("Mean Spend ($)")
    axes[1].set_xlabel("")
    plt.tight_layout()
    p1 = out_path / "01_treatment_arm_outcomes.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved_files.append(p1)

    # 2. Category Affinity x Treatment Interaction
    df_plot = df.copy()
    df_plot["affinity"] = "Neither"
    df_plot.loc[(df_plot["mens"] == 1) & (df_plot["womens"] == 0), "affinity"] = "Mens Only"
    df_plot.loc[(df_plot["mens"] == 0) & (df_plot["womens"] == 1), "affinity"] = "Womens Only"
    df_plot.loc[(df_plot["mens"] == 1) & (df_plot["womens"] == 1), "affinity"] = "Both"

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=df_plot, x="affinity", y="conversion", hue="segment", order=["Mens Only", "Womens Only", "Both"], ax=ax, errorbar=("ci", 95))
    ax.set_title("Conversion Rate by Prior Category Affinity & Email Treatment")
    ax.set_ylabel("Conversion Rate")
    ax.set_xlabel("Prior 12-Month Category Affinity")
    plt.tight_layout()
    p2 = out_path / "02_category_affinity_interaction.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved_files.append(p2)

    # 3. Recency vs Conversion Rate across Arms
    fig, ax = plt.subplots(figsize=(10, 5))
    rec_agg = df.groupby(["recency", "segment"], as_index=False)["conversion"].mean()
    sns.lineplot(data=rec_agg, x="recency", y="conversion", hue="segment", marker="o", ax=ax)
    ax.set_title("Conversion Rate by Recency (Months Since Last Purchase)")
    ax.set_ylabel("Conversion Rate")
    ax.set_xlabel("Recency (Months)")
    plt.tight_layout()
    p3 = out_path / "03_recency_vs_conversion.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved_files.append(p3)

    logger.info("Generated %d EDA figures in %s.", len(saved_files), out_path)
    return saved_files
