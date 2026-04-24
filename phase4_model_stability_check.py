"""
phase4_model_stability_check.py
================================
多随机种子稳定性验证。

本脚本只评估当前 v2 部署 profile 的随机种子波动，不覆盖 model_artifacts 中
已经固化的部署模型。默认使用 Phase 4D 的 Leave-One-Protocol-Out 口径：

1. V2-100圈高精度版：100 圈窗口 + top12 特征 + ExtraTrees
2. V2-80圈平衡版：80 圈窗口 + full18 特征 + ExtraTrees
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import phase4d_protocol_early_windows as p4d


BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results_phase4"
FEATURE_DIR = RESULT_DIR / "phase4b_features"
MANIFEST_PATH = BASE_DIR / "model_artifacts" / "deployment_profiles_v2.json"

DETAIL_PATH = RESULT_DIR / "model_stability_detailed.csv"
SUMMARY_PATH = RESULT_DIR / "model_stability_summary.csv"
REPORT_PATH = RESULT_DIR / "model_stability_report.md"

DEFAULT_SEEDS = [7, 21, 42, 84, 2024]


def log(message: str) -> None:
    print(message, flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multi-random-seed stability validation for v2 deployment profiles.")
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="Comma-separated random seeds. Default: 7,21,42,84,2024",
    )
    return parser.parse_args()


def parse_seeds(raw: str) -> List[int]:
    seeds: List[int] = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        seeds.append(int(item))
    if not seeds:
        raise ValueError("至少需要一个随机种子")
    return seeds


def load_manifest_profiles() -> List[Dict[str, object]]:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"缺少部署 manifest: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    profiles = list(manifest.get("profiles", []))
    if not profiles:
        raise ValueError("deployment_profiles_v2.json 中没有 profiles")
    return profiles


def load_window_frame(window: int, protocol_df: pd.DataFrame) -> pd.DataFrame:
    path = FEATURE_DIR / f"phase4b_fastcharge_features_w{window:03d}.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少 Phase 4B 窗口特征文件: {path}")
    df = pd.read_csv(path)
    return p4d.attach_protocol_metadata(df, protocol_df)


def safe_r2(y_true: Iterable[float], y_pred: Iterable[float]) -> float:
    y_true_arr = np.asarray(list(y_true), dtype=float)
    y_pred_arr = np.asarray(list(y_pred), dtype=float)
    if len(y_true_arr) < 2:
        return float("nan")
    if np.allclose(y_true_arr, y_true_arr[0]):
        return float("nan")
    return float(r2_score(y_true_arr, y_pred_arr))


def build_extra_trees(seed: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=850,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        max_features=0.5,
        random_state=seed,
        n_jobs=1,
    )


def train_full_r2(df: pd.DataFrame, feature_names: List[str], seed: int) -> float:
    clean_df, _ = p4d.apply_train_fill(df, df.iloc[:0].copy(), feature_names)
    x_train = clean_df.loc[:, feature_names].to_numpy(dtype=float)
    y_log = np.log10(clean_df["cycle_life"].astype(float).values)
    model = build_extra_trees(seed)
    model.fit(x_train, y_log)
    return float(r2_score(y_log, model.predict(x_train)))


def evaluate_profile_seed(
    profile: Dict[str, object],
    df: pd.DataFrame,
    seed: int,
) -> Dict[str, object]:
    feature_names = list(profile["feature_names"])
    prediction_rows: List[Dict[str, object]] = []
    protocol_families = sorted(df["protocol_family"].astype(str).unique().tolist())

    for protocol_family in protocol_families:
        train_df = df[df["protocol_family"] != protocol_family].copy()
        test_df = df[df["protocol_family"] == protocol_family].copy()
        clean_train, clean_test = p4d.apply_train_fill(train_df, test_df, feature_names)

        x_train = clean_train.loc[:, feature_names].to_numpy(dtype=float)
        y_train_log = np.log10(clean_train["cycle_life"].astype(float).values)
        x_test = clean_test.loc[:, feature_names].to_numpy(dtype=float)
        y_test_cycles = clean_test["cycle_life"].astype(float).values
        y_test_log = np.log10(y_test_cycles)

        model = build_extra_trees(seed)
        model.fit(x_train, y_train_log)
        pred_log = model.predict(x_test)
        pred_cycles = np.power(10.0, pred_log)

        for idx in range(len(clean_test)):
            actual_cycles = float(y_test_cycles[idx])
            pred_cycles_i = float(pred_cycles[idx])
            prediction_rows.append(
                {
                    "protocol_family": protocol_family,
                    "battery_id": clean_test.iloc[idx]["battery_id"],
                    "actual_cycles": actual_cycles,
                    "actual_log10": float(y_test_log[idx]),
                    "pred_cycles": pred_cycles_i,
                    "pred_log10": float(pred_log[idx]),
                    "abs_pct_error": abs(pred_cycles_i - actual_cycles) / actual_cycles * 100.0,
                }
            )

    pred_df = pd.DataFrame(prediction_rows)
    per_protocol = (
        pred_df.groupby("protocol_family", dropna=False)
        .agg(
            sample_count=("battery_id", "count"),
            mape_percent=("abs_pct_error", "mean"),
            median_ape_percent=("abs_pct_error", "median"),
        )
        .reset_index()
    )

    actual_cycles = pred_df["actual_cycles"].to_numpy(dtype=float)
    actual_log = pred_df["actual_log10"].to_numpy(dtype=float)
    pred_cycles = pred_df["pred_cycles"].to_numpy(dtype=float)
    pred_log = pred_df["pred_log10"].to_numpy(dtype=float)

    return {
        "profile_key": profile["profile_key"],
        "display_name": profile["display_name"],
        "window_end_cycle": int(profile["window_end_cycle"]),
        "feature_set_name": profile["feature_set_name"],
        "feature_count": int(profile["feature_count"]),
        "model_name": profile["model_name"],
        "random_seed": int(seed),
        "sample_count": int(len(pred_df)),
        "protocol_count": int(per_protocol["protocol_family"].nunique()),
        "pooled_r2_log10": safe_r2(actual_log, pred_log),
        "pooled_r2_cycles": safe_r2(actual_cycles, pred_cycles),
        "pooled_mape_percent": float(mean_absolute_percentage_error(actual_cycles, pred_cycles) * 100.0),
        "pooled_median_ape_percent": float(np.median(pred_df["abs_pct_error"].to_numpy(dtype=float))),
        "protocol_mean_mape_percent": float(per_protocol["mape_percent"].mean()),
        "protocol_median_mape_percent": float(per_protocol["mape_percent"].median()),
        "protocol_max_mape_percent": float(per_protocol["mape_percent"].max()),
        "train_r2_full": train_full_r2(df, feature_names, seed),
    }


def summarize_detail(detail_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "pooled_r2_log10",
        "pooled_r2_cycles",
        "pooled_mape_percent",
        "pooled_median_ape_percent",
        "protocol_mean_mape_percent",
        "protocol_median_mape_percent",
        "protocol_max_mape_percent",
        "train_r2_full",
    ]
    rows: List[Dict[str, object]] = []
    group_cols = [
        "profile_key",
        "display_name",
        "window_end_cycle",
        "feature_set_name",
        "feature_count",
        "model_name",
        "sample_count",
        "protocol_count",
    ]
    for keys, group in detail_df.groupby(group_cols, dropna=False):
        row = dict(zip(group_cols, keys))
        row["seed_count"] = int(group["random_seed"].nunique())
        best_idx = group["pooled_r2_log10"].idxmax()
        worst_idx = group["pooled_r2_log10"].idxmin()
        row["best_seed_by_r2"] = int(detail_df.loc[best_idx, "random_seed"])
        row["worst_seed_by_r2"] = int(detail_df.loc[worst_idx, "random_seed"])
        for col in metric_cols:
            row[f"{col}_mean"] = float(group[col].mean())
            row[f"{col}_std"] = float(group[col].std(ddof=0))
            row[f"{col}_min"] = float(group[col].min())
            row[f"{col}_max"] = float(group[col].max())
            row[f"{col}_range"] = float(group[col].max() - group[col].min())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(by=["window_end_cycle", "profile_key"]).reset_index(drop=True)


def fmt(value: float, digits: int = 4) -> str:
    if pd.isna(value):
        return "-"
    return f"{float(value):.{digits}f}"


def write_report(detail_df: pd.DataFrame, summary_df: pd.DataFrame, seeds: List[int]) -> None:
    lines: List[str] = []
    lines.append("# Phase 4 部署模型多随机种子稳定性验证报告")
    lines.append("")
    lines.append(f"- 生成时间：`{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`")
    lines.append(f"- 随机种子：`{', '.join(str(seed) for seed in seeds)}`")
    lines.append("- 验证口径：固定当前 v2 部署 profile，使用 Phase 4D Leave-One-Protocol-Out 外推评估。")
    lines.append("- 重要说明：本脚本只生成稳定性结果，不覆盖 `model_artifacts/` 中已经固化的部署模型。")
    lines.append("")
    lines.append("## 一、汇总结果")
    lines.append("")
    lines.append("| 部署版本 | 窗口 | 特征集 | R2(log10) 均值±标准差 | R2 范围 | MAPE 均值±标准差 | MAPE 范围 | 最优种子 |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for _, row in summary_df.iterrows():
        r2_text = f"{fmt(row['pooled_r2_log10_mean'])} ± {fmt(row['pooled_r2_log10_std'])}"
        r2_range = f"{fmt(row['pooled_r2_log10_min'])} ~ {fmt(row['pooled_r2_log10_max'])}"
        mape_text = f"{fmt(row['pooled_mape_percent_mean'], 2)}% ± {fmt(row['pooled_mape_percent_std'], 2)}%"
        mape_range = f"{fmt(row['pooled_mape_percent_min'], 2)}% ~ {fmt(row['pooled_mape_percent_max'], 2)}%"
        lines.append(
            f"| {row['display_name']} | {int(row['window_end_cycle'])} | {row['feature_set_name']} | "
            f"{r2_text} | {r2_range} | {mape_text} | {mape_range} | {int(row['best_seed_by_r2'])} |"
        )
    lines.append("")
    lines.append("## 二、逐种子结果")
    lines.append("")
    lines.append("| 部署版本 | 种子 | R2(log10) | R2(cycles) | MAPE | 协议平均 MAPE | 训练集 R2 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for _, row in detail_df.sort_values(by=["window_end_cycle", "random_seed"]).iterrows():
        lines.append(
            f"| {row['display_name']} | {int(row['random_seed'])} | "
            f"{fmt(row['pooled_r2_log10'])} | {fmt(row['pooled_r2_cycles'])} | "
            f"{fmt(row['pooled_mape_percent'], 2)}% | {fmt(row['protocol_mean_mape_percent'], 2)}% | "
            f"{fmt(row['train_r2_full'])} |"
        )
    lines.append("")
    lines.append("## 三、结论")
    lines.append("")
    for _, row in summary_df.iterrows():
        lines.append(
            f"- `{row['display_name']}` 在 {int(row['seed_count'])} 个随机种子下 "
            f"`R2(log10)` 标准差为 `{fmt(row['pooled_r2_log10_std'])}`，"
            f"MAPE 标准差为 `{fmt(row['pooled_mape_percent_std'], 2)}%`。"
        )
    lines.append("- 若后续新增数据或修改特征工程，应重新运行本脚本，并与当前报告对比稳定性变化。")
    lines.append("")
    lines.append("## 四、输出文件")
    lines.append("")
    lines.append(f"- 逐种子明细：`{DETAIL_PATH.relative_to(BASE_DIR).as_posix()}`")
    lines.append(f"- 汇总表：`{SUMMARY_PATH.relative_to(BASE_DIR).as_posix()}`")
    lines.append(f"- 报告：`{REPORT_PATH.relative_to(BASE_DIR).as_posix()}`")
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    seeds = parse_seeds(args.seeds)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    profiles = load_manifest_profiles()
    protocol_df = p4d.load_protocol_table()
    frames_by_window = {
        int(profile["window_end_cycle"]): load_window_frame(int(profile["window_end_cycle"]), protocol_df)
        for profile in profiles
    }

    log("=" * 72)
    log("Phase 4 部署模型多随机种子稳定性验证")
    log("=" * 72)
    log(f"Seeds: {seeds}")
    log("注意：本脚本不会写入 model_artifacts，不会替换当前部署模型。")

    rows: List[Dict[str, object]] = []
    for profile in profiles:
        if str(profile.get("model_name")) != "ExtraTrees":
            log(f"[SKIP] {profile.get('profile_key')} | model={profile.get('model_name')} 非 ExtraTrees")
            continue
        window = int(profile["window_end_cycle"])
        df = frames_by_window[window]
        for seed in seeds:
            log(f"[RUN] {profile['profile_key']} | window={window} | seed={seed}")
            rows.append(evaluate_profile_seed(profile, df, seed))

    detail_df = pd.DataFrame(rows)
    summary_df = summarize_detail(detail_df)

    detail_df.to_csv(DETAIL_PATH, index=False)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    write_report(detail_df, summary_df, seeds)

    log("[DONE] 稳定性验证完成")
    log(f"  detail : {DETAIL_PATH}")
    log(f"  summary: {SUMMARY_PATH}")
    log(f"  report : {REPORT_PATH}")
    log("=" * 72)


if __name__ == "__main__":
    main()
