from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results_phase4"
MATERIAL_DIR = ROOT / "项目文档" / "Scientific_Reports投稿材料"
FIG_DIR = MATERIAL_DIR / "figures"

COLORS = {
    "navy": "#0B1F33",
    "blue": "#2563EB",
    "teal": "#13A89E",
    "gold": "#F2B84B",
    "muted": "#64748B",
    "line": "#D9E4EC",
}


plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "axes.edgecolor": COLORS["line"],
        "axes.labelcolor": COLORS["navy"],
        "xtick.color": COLORS["navy"],
        "ytick.color": COLORS["navy"],
        "text.color": COLORS["navy"],
        "axes.titleweight": "bold",
    }
)


def save(fig: plt.Figure, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", bbox_inches="tight", facecolor="white")
    fig.savefig(FIG_DIR / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def load_best_cross_dataset() -> pd.DataFrame:
    df = pd.read_csv(RESULTS / "phase4a_cross_dataset_predictions.csv")
    keep = df[
        (df["direction"] == "FastCharge -> Severson")
        & (df["feature_set_name"] == "ee12")
        & (df["model_name"] == "Random Forest")
    ].copy()
    keep["abs_pct_error"] = (keep["pred_cycles"] - keep["actual_cycles"]).abs() / keep["actual_cycles"] * 100.0
    keep["signed_error_cycles"] = keep["pred_cycles"] - keep["actual_cycles"]
    keep["actual_log10"] = np.log10(keep["actual_cycles"])
    return keep


def load_best_protocol_holdout() -> tuple[pd.DataFrame, pd.DataFrame]:
    pred = pd.read_csv(RESULTS / "phase4c_protocol_holdout_predictions.csv")
    pred = pred[
        (pred["feature_set_name"] == "ee12")
        & (pred["model_name"] == "Phase2 Voting")
    ].copy()
    pred["signed_error_cycles"] = pred["pred_cycles"] - pred["actual_cycles"]

    per_protocol = pd.read_csv(RESULTS / "phase4c_protocol_holdout_per_protocol.csv")
    per_protocol = per_protocol[
        (per_protocol["feature_set_name"] == "ee12")
        & (per_protocol["model_name"] == "Phase2 Voting")
    ].copy()
    per_protocol = per_protocol.sort_values("mape_percent_protocol", ascending=True)
    return pred, per_protocol


def supplementary_figure_s1(cross_df: pd.DataFrame, holdout_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    panels = [
        (
            axes[0],
            cross_df,
            "Best cross-dataset transfer\nFastCharge -> Severson, Random Forest @ ee12",
            COLORS["blue"],
        ),
        (
            axes[1],
            holdout_df,
            "Best protocol holdout\nPhase2 Voting @ ee12",
            COLORS["gold"],
        ),
    ]
    for ax, df, title, color in panels:
        ax.scatter(df["actual_cycles"], df["pred_cycles"], s=26, alpha=0.75, color=color, edgecolor="white", linewidth=0.5)
        low = min(df["actual_cycles"].min(), df["pred_cycles"].min())
        high = max(df["actual_cycles"].max(), df["pred_cycles"].max())
        ax.plot([low, high], [low, high], linestyle="--", color=COLORS["muted"], linewidth=1.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Actual cycle life")
        ax.set_ylabel("Predicted cycle life")
        ax.set_title(title, fontsize=12)
        ax.grid(alpha=0.25, which="both")

        r2_log = 1 - np.sum((df["pred_log10"] - df["actual_log10"]) ** 2) / np.sum(
            (df["actual_log10"] - df["actual_log10"].mean()) ** 2
        )
        mape = ((df["pred_cycles"] - df["actual_cycles"]).abs() / df["actual_cycles"] * 100.0).mean()
        ax.text(
            0.04,
            0.96,
            f"n = {len(df)}\nR2(log10) = {r2_log:.4f}\nMAPE = {mape:.2f}%",
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": COLORS["line"]},
        )

    fig.suptitle("Supplementary Figure S1. Actual-versus-predicted scatter plots", fontsize=16, weight="bold", x=0.05, ha="left")
    save(fig, "Supplementary_Figure_S1_prediction_scatter")


def supplementary_figure_s2(cross_df: pd.DataFrame, holdout_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    fig.suptitle("Supplementary Figure S2. Error distributions for the best transfer settings", fontsize=16, weight="bold", x=0.05, ha="left")

    datasets = [
        ("Cross-dataset", cross_df, COLORS["blue"]),
        ("Protocol holdout", holdout_df, COLORS["gold"]),
    ]

    for row_idx, (title, df, color) in enumerate(datasets):
        ax_left = axes[row_idx, 0]
        ax_right = axes[row_idx, 1]

        ax_left.hist(df["signed_error_cycles"], bins=18, color=color, alpha=0.85, edgecolor="white")
        ax_left.axvline(0, linestyle="--", color=COLORS["muted"], linewidth=1.1)
        ax_left.set_title(f"{title}: signed residuals")
        ax_left.set_xlabel("Predicted - actual (cycles)")
        ax_left.set_ylabel("Count")
        ax_left.grid(alpha=0.2, axis="y")

        ax_right.hist(df["abs_pct_error"], bins=18, color=color, alpha=0.85, edgecolor="white")
        ax_right.axvline(df["abs_pct_error"].mean(), linestyle="--", color=COLORS["navy"], linewidth=1.1)
        ax_right.set_title(f"{title}: absolute percentage error")
        ax_right.set_xlabel("Absolute percentage error (%)")
        ax_right.set_ylabel("Count")
        ax_right.grid(alpha=0.2, axis="y")
        ax_right.text(
            0.97,
            0.92,
            f"mean = {df['abs_pct_error'].mean():.2f}%\nmedian = {df['abs_pct_error'].median():.2f}%",
            transform=ax_right.transAxes,
            ha="right",
            va="top",
            fontsize=9.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COLORS["line"]},
        )

    save(fig, "Supplementary_Figure_S2_residual_distribution")


def supplementary_figure_s3(per_protocol_df: pd.DataFrame) -> None:
    show_df = per_protocol_df.sort_values("mape_percent_protocol", ascending=False).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 7.0), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.suptitle("Supplementary Figure S3. Protocol-level error structure", fontsize=16, weight="bold", x=0.05, ha="left")

    ax = axes[0]
    y = np.arange(len(show_df))
    ax.barh(y, show_df["mape_percent_protocol"], color=COLORS["teal"])
    ax.set_yticks(y)
    ax.set_yticklabels(show_df["protocol_family"], fontsize=8)
    ax.set_xlabel("Protocol-level MAPE (%)")
    ax.set_title("Held-out protocol families ranked by MAPE")
    ax.grid(alpha=0.2, axis="x")

    ax2 = axes[1]
    ax2.scatter(
        show_df["sample_count"],
        show_df["mape_percent_protocol"],
        s=np.clip(show_df["actual_cycles_mean"] / 18.0, 40, 220),
        color=COLORS["gold"],
        alpha=0.8,
        edgecolor="white",
        linewidth=0.6,
    )
    ax2.set_xlabel("Samples in held-out protocol family")
    ax2.set_ylabel("Protocol-level MAPE (%)")
    ax2.set_title("Error versus protocol sample count")
    ax2.grid(alpha=0.22)
    ax2.text(
        0.03,
        0.97,
        "Bubble size ~ mean actual cycle life",
        transform=ax2.transAxes,
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": COLORS["line"]},
    )

    save(fig, "Supplementary_Figure_S3_protocol_error_rank")


def main() -> None:
    cross_df = load_best_cross_dataset()
    holdout_df, per_protocol_df = load_best_protocol_holdout()
    supplementary_figure_s1(cross_df, holdout_df)
    supplementary_figure_s2(cross_df, holdout_df)
    supplementary_figure_s3(per_protocol_df)
    print("Generated supplementary figures in:", FIG_DIR)


if __name__ == "__main__":
    main()
