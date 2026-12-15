from pathlib import Path
from src.analytics.eda import generate_eda_figures
from src.analytics.stats import check_covariate_balance, compute_treatment_effects
from src.data.ingestion import load_config, load_raw_data


def test_covariate_balance_holds():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    balance_df = check_covariate_balance(df)

    assert len(balance_df) == 8
    assert balance_df["balanced_at_0.05"].all()


def test_treatment_effects_and_fdr():
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    effects_df = compute_treatment_effects(df)

    assert len(effects_df) == 9
    assert effects_df["significant_fdr_0.05"].all()
    mens_conv = effects_df[(effects_df["comparison"] == "Mens E-Mail vs No E-Mail") & (effects_df["outcome"] == "conversion")].iloc[0]
    assert 0.006 < mens_conv["ate"] < 0.008


def test_eda_figure_generation(tmp_path):
    config = load_config("configs/config.yaml")
    df = load_raw_data(config["paths"]["raw_data"])
    files = generate_eda_figures(df, output_dir=tmp_path)

    assert len(files) == 3
    for f in files:
        assert Path(f).exists()
        assert Path(f).stat().st_size > 0
