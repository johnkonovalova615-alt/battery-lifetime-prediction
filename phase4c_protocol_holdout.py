"""
Phase 4C: Protocol holdout generalization validation.

This experiment complements cross-dataset validation by evaluating whether the
FastCharge-derived public feature pipeline can generalize to unseen charging
protocol families inside the FastCharge dataset itself.
"""

from __future__ import annotations

import re
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score

warnings.filterwarnings("ignore")

import phase4_cross_dataset_generalization as p4


BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results_phase4"
FASTCHARGE_DIR = BASE_DIR / "FastCharge (1)"

GROUPS_PATH = RESULT_DIR / "phase4c_protocol_groups.csv"
DISTRIBUTION_PATH = RESULT_DIR / "phase4c_protocol_group_distribution.csv"
FOLD_FEATURE_PATH = RESULT_DIR / "phase4c_protocol_fold_feature_sets.csv"
FEATURE_STABILITY_PATH = RESULT_DIR / "phase4c_protocol_feature_stability.csv"
SUMMARY_PATH = RESULT_DIR / "phase4c_protocol_holdout_summary.csv"
PREDICTION_PATH = RESULT_DIR / "phase4c_protocol_holdout_predictions.csv"
PER_PROTOCOL_PATH = RESULT_DIR / "phase4c_protocol_holdout_per_protocol.csv"
REPORT_PATH = RESULT_DIR / "phase4c_protocol_holdout_report.md"

PROTOCOL_PATTERN = re.compile(r'"protocol"\s*:\s*"([^"]+)"')
FEATURE_SET_ORDER = ["base10", "ee12", "top8", "top10"]
FIXED_FEATURE_POLICIES = {
    "base10": p4.BASE10_FEATURES.copy(),
    "ee12": p4.BASE10_FEATURES + p4.EE_FEATURES,
}


def log(message: str) -> None:
    print(message, flush=True)


def ensure_dirs() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


def normalize_protocol_family(protocol: str) -> str:
    raw = str(protocol or "").strip()
    if not raw:
        return "UNKNOWN"

    name = raw.replace("\\", "/").split("/")[-1]
    name = re.sub(r"\.sdu$", "", name, flags=re.I)
    name = re.sub(r"_newstructure$", "", name, flags=re.I)
    name = re.sub(r"^\d{8}-", "", name)
    name = name.upper().replace("-", "_")
    name = name.replace("PER", "per")
    name = re.sub(r"_+", "_", name).strip("_")

    match = re.match(r"(?P<c1>\d+(?:_\d+)?C)_(?P<per>\d+)per_(?P<c2>\d+(?:_\d+)?C)$", name)
    if match:
        return f"{match.group('c1')}_{match.group('per')}per_{match.group('c2')}"
    return name or "UNKNOWN"


def read_protocol_from_head(path: Path, head_chars: int = 8192) -> str:
    try:
        with path.open("r", encoding="utf-8") as fh:
            head = fh.read(head_chars)
    except UnicodeDecodeError:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            head = fh.read(head_chars)

    match = PROTOCOL_PATTERN.search(head)
    return match.group(1) if match else ""


def attach_protocol_metadata(fastcharge_df: pd.DataFrame) -> pd.DataFrame:
    protocol_rows = []
    for path in sorted(FASTCHARGE_DIR.glob("*.json")):
        battery_id = path.stem
        raw_protocol = read_protocol_from_head(path)
        protocol_rows.append(
            {
                "battery_id": battery_id,
                "protocol_raw": raw_protocol,
                "protocol_family": normalize_protocol_family(raw_protocol),
            }
        )

    protocol_df = pd.DataFrame(protocol_rows)
    merged = fastcharge_df.merge(protocol_df, on="battery_id", how="left")

    missing = merged["protocol_family"].isna()
    if missing.any():
        missing_ids = merged.loc[missing, "battery_id"].tolist()
        raise RuntimeError(f"Missing protocol metadata for batteries: {missing_ids[:10]}")

    group_sizes = merged["protocol_family"].value_counts().rename("protocol_group_size")
    merged["protocol_group_size"] = merged["protocol_family"].map(group_sizes).astype(int)
    merged = merged.sort_values(by=["protocol_family", "battery_id"]).reset_index(drop=True)
    merged.to_csv(GROUPS_PATH, index=False)

    distribution = (
        merged.groupby("protocol_family", dropna=False)
        .agg(
            sample_count=("battery_id", "count"),
            cycle_life_mean=("cycle_life", "mean"),
            cycle_life_median=("cycle_life", "median"),
            battery_list=("battery_id", lambda x: ", ".join(sorted(x))),
        )
        .reset_index()
        .sort_values(by=["sample_count", "protocol_family"], ascending=[False, True])
        .reset_index(drop=True)
    )
    distribution.to_csv(DISTRIBUTION_PATH, index=False)
    return merged


def safe_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) < 2:
        return float("nan")
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if np.allclose(y_true, y_true[0]):
        return float("nan")
    return float(r2_score(y_true, y_pred))


def apply_train_fill(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: Iterable[str],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    feature_cols = list(feature_cols)
    clean_train = train_df.copy()
    clean_test = test_df.copy()

    for col in feature_cols:
        clean_train[col] = pd.to_numeric(clean_train[col], errors="coerce").astype(float)
        clean_test[col] = pd.to_numeric(clean_test[col], errors="coerce").astype(float)
        clean_train[col] = clean_train[col].replace([np.inf, -np.inf], np.nan)
        clean_test[col] = clean_test[col].replace([np.inf, -np.inf], np.nan)

        median = clean_train[col].median()
        fill_value = 0.0 if pd.isna(median) else float(median)
        clean_train[col] = clean_train[col].fillna(fill_value)
        clean_test[col] = clean_test[col].fillna(fill_value)

    clean_train["cycle_life"] = pd.to_numeric(clean_train["cycle_life"], errors="coerce").astype(float)
    clean_test["cycle_life"] = pd.to_numeric(clean_test["cycle_life"], errors="coerce").astype(float)
    return clean_train, clean_test


def rank_train_features(train_df: pd.DataFrame) -> List[str]:
    clean_train, _ = apply_train_fill(train_df, train_df.iloc[:0].copy(), p4.EXPANDED_PUBLIC_FEATURES)
    X = clean_train.loc[:, p4.EXPANDED_PUBLIC_FEATURES].to_numpy(dtype=float)
    y = np.log10(clean_train["cycle_life"].astype(float).values)

    selector = RandomForestRegressor(
        n_estimators=600,
        random_state=42,
        n_jobs=p4.MODEL_N_JOBS,
    )
    selector.fit(X, y)
    ranking = (
        pd.DataFrame(
            {
                "feature_name": p4.EXPANDED_PUBLIC_FEATURES,
                "importance": selector.feature_importances_,
            }
        )
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )
    return ranking["feature_name"].tolist()


def build_fold_feature_sets(train_df: pd.DataFrame) -> Dict[str, List[str]]:
    ranking = rank_train_features(train_df)
    return {
        "base10": FIXED_FEATURE_POLICIES["base10"].copy(),
        "ee12": FIXED_FEATURE_POLICIES["ee12"].copy(),
        "top8": ranking[:8],
        "top10": ranking[:10],
    }


def feature_policy_name(feature_set_name: str) -> str:
    return "fixed" if feature_set_name in FIXED_FEATURE_POLICIES else "train_only_selected"


def evaluate_protocol_holdout(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prediction_rows: List[Dict[str, object]] = []
    fold_feature_rows: List[Dict[str, object]] = []
    group_values = sorted(df["protocol_family"].astype(str).unique().tolist())
    model_names = list(p4.build_model_factories(len(p4.EXPANDED_PUBLIC_FEATURES)).keys())

    log(
        f"[Phase4C] Start LOGO evaluation: {len(df)} samples, "
        f"{len(group_values)} protocol families, {len(model_names)} models."
    )

    for fold_idx, held_out_group in enumerate(group_values, start=1):
        train_df = df[df["protocol_family"] != held_out_group].copy()
        test_df = df[df["protocol_family"] == held_out_group].copy()
        fold_feature_sets = build_fold_feature_sets(train_df)

        log(
            f"[Phase4C] Fold {fold_idx:02d}/{len(group_values)} | "
            f"holdout={held_out_group} | train={len(train_df)} | test={len(test_df)}"
        )

        for feature_set_name in FEATURE_SET_ORDER:
            feature_cols = fold_feature_sets[feature_set_name]
            fold_feature_rows.append(
                {
                    "fold_index": fold_idx,
                    "heldout_protocol_family": held_out_group,
                    "heldout_sample_count": int(len(test_df)),
                    "feature_set_name": feature_set_name,
                    "feature_policy": feature_policy_name(feature_set_name),
                    "feature_count": len(feature_cols),
                    "feature_list": ", ".join(feature_cols),
                }
            )

            clean_train, clean_test = apply_train_fill(train_df, test_df, feature_cols)
            X_train = clean_train.loc[:, feature_cols].to_numpy(dtype=float)
            y_train_log = np.log10(clean_train["cycle_life"].astype(float).values)
            X_test = clean_test.loc[:, feature_cols].to_numpy(dtype=float)
            y_test_cycles = clean_test["cycle_life"].astype(float).values
            y_test_log = np.log10(y_test_cycles)

            for model_name, factory in p4.build_model_factories(len(feature_cols)).items():
                try:
                    model = factory()
                    model.fit(X_train, y_train_log)
                    pred_log = model.predict(X_test)
                    pred_cycles = np.power(10.0, pred_log)

                    for idx in range(len(clean_test)):
                        actual_cycles = float(y_test_cycles[idx])
                        pred_cycles_i = float(pred_cycles[idx])
                        ape = abs(pred_cycles_i - actual_cycles) / actual_cycles * 100.0 if actual_cycles > 0 else np.nan
                        prediction_rows.append(
                            {
                                "fold_index": fold_idx,
                                "protocol_family": held_out_group,
                                "protocol_group_size": int(len(clean_test)),
                                "feature_set_name": feature_set_name,
                                "feature_policy": feature_policy_name(feature_set_name),
                                "feature_count": len(feature_cols),
                                "feature_list": ", ".join(feature_cols),
                                "model_name": model_name,
                                "battery_id": clean_test.iloc[idx]["battery_id"],
                                "actual_cycles": actual_cycles,
                                "actual_log10": float(y_test_log[idx]),
                                "pred_log10": float(pred_log[idx]),
                                "pred_cycles": pred_cycles_i,
                                "abs_pct_error": float(ape),
                            }
                        )
                except Exception as exc:
                    log(
                        f"[Phase4C] Failed | fold={fold_idx} | group={held_out_group} | "
                        f"feature_set={feature_set_name} | model={model_name} | error={exc}"
                    )

    prediction_df = pd.DataFrame(prediction_rows)
    fold_feature_df = pd.DataFrame(fold_feature_rows)
    fold_feature_df.to_csv(FOLD_FEATURE_PATH, index=False)

    feature_stability = (
        fold_feature_df[fold_feature_df["feature_set_name"].isin(["top8", "top10"])]
        .assign(feature_name=lambda x: x["feature_list"].str.split(", "))
        .explode("feature_name")
        .groupby(["feature_set_name", "feature_name"], dropna=False)
        .agg(selected_count=("feature_name", "count"))
        .reset_index()
    )
    if not feature_stability.empty:
        fold_counts = (
            fold_feature_df[fold_feature_df["feature_set_name"].isin(["top8", "top10"])]
            .groupby("feature_set_name", dropna=False)["heldout_protocol_family"]
            .nunique()
            .to_dict()
        )
        feature_stability["total_fold_count"] = feature_stability["feature_set_name"].map(fold_counts).astype(int)
        feature_stability["selection_rate"] = (
            feature_stability["selected_count"] / feature_stability["total_fold_count"]
        )
        feature_stability = feature_stability.sort_values(
            by=["feature_set_name", "selection_rate", "selected_count", "feature_name"],
            ascending=[True, False, False, True],
        ).reset_index(drop=True)
    feature_stability.to_csv(FEATURE_STABILITY_PATH, index=False)

    prediction_df.to_csv(PREDICTION_PATH, index=False)
    per_protocol_df = summarize_per_protocol(prediction_df)
    per_protocol_df.to_csv(PER_PROTOCOL_PATH, index=False)
    summary_df = summarize_configs(prediction_df, per_protocol_df)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    return prediction_df, per_protocol_df, summary_df, feature_stability


def summarize_per_protocol(prediction_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = prediction_df.groupby(["feature_set_name", "model_name", "protocol_family"], dropna=False)
    for (feature_set_name, model_name, protocol_family), group in grouped:
        actual_cycles = group["actual_cycles"].to_numpy(dtype=float)
        actual_log = group["actual_log10"].to_numpy(dtype=float)
        pred_cycles = group["pred_cycles"].to_numpy(dtype=float)
        pred_log = group["pred_log10"].to_numpy(dtype=float)
        rows.append(
            {
                "feature_set_name": feature_set_name,
                "model_name": model_name,
                "protocol_family": protocol_family,
                "sample_count": int(len(group)),
                "feature_policy": str(group["feature_policy"].iloc[0]),
                "feature_count": int(group["feature_count"].iloc[0]),
                "feature_list_example": str(group["feature_list"].iloc[0]),
                "r2_log10_protocol": safe_r2(actual_log, pred_log),
                "r2_cycles_protocol": safe_r2(actual_cycles, pred_cycles),
                "mape_percent_protocol": float(mean_absolute_percentage_error(actual_cycles, pred_cycles) * 100.0),
                "median_ape_percent_protocol": float(np.median(group["abs_pct_error"].to_numpy(dtype=float))),
                "actual_cycles_mean": float(np.mean(actual_cycles)),
                "actual_cycles_median": float(np.median(actual_cycles)),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(by=["feature_set_name", "model_name", "sample_count", "protocol_family"], ascending=[True, True, False, True])
        .reset_index(drop=True)
    )


def summarize_configs(prediction_df: pd.DataFrame, per_protocol_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = prediction_df.groupby(["feature_set_name", "model_name"], dropna=False)
    for (feature_set_name, model_name), group in grouped:
        actual_cycles = group["actual_cycles"].to_numpy(dtype=float)
        actual_log = group["actual_log10"].to_numpy(dtype=float)
        pred_cycles = group["pred_cycles"].to_numpy(dtype=float)
        pred_log = group["pred_log10"].to_numpy(dtype=float)
        protocol_slice = per_protocol_df[
            (per_protocol_df["feature_set_name"] == feature_set_name)
            & (per_protocol_df["model_name"] == model_name)
        ].copy()

        rows.append(
            {
                "feature_set_name": feature_set_name,
                "model_name": model_name,
                "feature_policy": str(group["feature_policy"].iloc[0]),
                "feature_count": int(group["feature_count"].iloc[0]),
                "sample_count": int(len(group)),
                "protocol_count": int(group["protocol_family"].nunique()),
                "pooled_r2_log10": float(r2_score(actual_log, pred_log)),
                "pooled_r2_cycles": float(r2_score(actual_cycles, pred_cycles)),
                "pooled_mape_percent": float(mean_absolute_percentage_error(actual_cycles, pred_cycles) * 100.0),
                "pooled_median_ape_percent": float(np.median(group["abs_pct_error"].to_numpy(dtype=float))),
                "protocol_r2_defined_count": int(protocol_slice["r2_log10_protocol"].notna().sum()),
                "mean_protocol_r2_log10": float(protocol_slice["r2_log10_protocol"].dropna().mean())
                if protocol_slice["r2_log10_protocol"].notna().any()
                else np.nan,
                "median_protocol_r2_log10": float(protocol_slice["r2_log10_protocol"].dropna().median())
                if protocol_slice["r2_log10_protocol"].notna().any()
                else np.nan,
                "mean_protocol_mape_percent": float(protocol_slice["mape_percent_protocol"].mean()),
                "median_protocol_mape_percent": float(protocol_slice["mape_percent_protocol"].median()),
                "max_protocol_mape_percent": float(protocol_slice["mape_percent_protocol"].max()),
                "feature_list_example": str(group["feature_list"].iloc[0]),
            }
        )

    summary_df = pd.DataFrame(rows)
    return summary_df.sort_values(
        by=[
            "pooled_r2_log10",
            "mean_protocol_mape_percent",
            "median_protocol_mape_percent",
        ],
        ascending=[False, True, True],
    ).reset_index(drop=True)


def markdown_table(df: pd.DataFrame, columns: List[str], float_cols: Optional[List[str]] = None) -> List[str]:
    float_cols = float_cols or []
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join([":---" for _ in columns]) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        values = []
        for col in columns:
            value = row[col]
            if col in float_cols and pd.notna(value):
                values.append(f"{float(value):.4f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return lines


def top_distribution_rows(distribution_df: pd.DataFrame, top_n: int = 12) -> pd.DataFrame:
    return distribution_df.head(top_n).copy()


def write_report(
    fastcharge_df: pd.DataFrame,
    distribution_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    per_protocol_df: pd.DataFrame,
    feature_stability_df: pd.DataFrame,
) -> None:
    lines: List[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    singleton_count = int((distribution_df["sample_count"] == 1).sum())
    multi_count = int((distribution_df["sample_count"] >= 2).sum())
    max_group = distribution_df.iloc[0]
    best_overall = summary_df.iloc[0]
    best_protocol_mean_mape = summary_df.sort_values(
        by=["mean_protocol_mape_percent", "median_protocol_mape_percent", "pooled_r2_log10"],
        ascending=[True, True, False],
    ).iloc[0]
    best_protocol_mape = summary_df.sort_values(
        by=["median_protocol_mape_percent", "pooled_r2_log10"],
        ascending=[True, False],
    ).iloc[0]
    delta_vs_phase4a = float(best_overall["pooled_r2_log10"]) - 0.8611

    lines.append("# 第四阶段 C 报告：协议留出泛化验证")
    lines.append("")
    lines.append(f"- 生成时间：`{now}`")
    lines.append(f"- FastCharge 样本数：`{len(fastcharge_df)}`")
    lines.append(f"- 协议家族数：`{len(distribution_df)}`")
    lines.append(f"- 单样本协议家族数：`{singleton_count}`")
    lines.append(f"- 多样本协议家族数：`{multi_count}`")
    lines.append(
        f"- 最大协议家族：`{max_group['protocol_family']}`（`{int(max_group['sample_count'])}` 个样本）"
    )
    lines.append("")
    lines.append("## 1. 实验目的")
    lines.append("- 本实验不再随机打乱样本，而是按充电协议家族做 `Leave-One-Protocol-Out`。")
    lines.append("- 每一折都把一个协议家族整组留出，训练集只能看到其他协议，测试集完全由未见协议构成。")
    lines.append("- 这样得到的是更接近“协议外推”能力的泛化指标，用来补齐第四阶段最后一块泛化论证。")
    lines.append("")
    lines.append("## 2. 评估口径")
    lines.append(f"- 输入特征池：沿用 Phase 4A 的 `{len(p4.EXPANDED_PUBLIC_FEATURES)}` 维扩展公共特征。")
    lines.append("- 固定特征集：`base10`、`ee12`。")
    lines.append("- 训练折内筛选特征集：`top8`、`top10`。每一折都只用训练集随机森林重要度选特征，避免把留出协议信息泄漏到筛选阶段。")
    lines.append("- 结果统计分为两层：")
    lines.append("  - 全样本汇总：把所有留出协议预测拼接后统一计算 `R2(log10)`、`R2(cycles)`、`MAPE`。")
    lines.append("  - 按协议统计：分别统计每个协议家族上的误差；由于存在大量单样本协议，协议内 `R2` 只在样本数 >= 2 时有定义。")
    lines.append("")
    lines.append("## 3. 协议分布")
    lines.extend(
        markdown_table(
            top_distribution_rows(distribution_df, top_n=12).rename(
                columns={
                    "protocol_family": "协议家族",
                    "sample_count": "样本数",
                    "cycle_life_mean": "平均寿命",
                    "cycle_life_median": "中位寿命",
                }
            ),
            columns=["协议家族", "样本数", "平均寿命", "中位寿命"],
            float_cols=["平均寿命", "中位寿命"],
        )
    )
    lines.append("")
    lines.append("## 4. 主结果")
    lines.append(
        f"- 最优全样本汇总结果：`{best_overall['model_name']}` @ `{best_overall['feature_set_name']}` "
        f"-> `R2(log10)={best_overall['pooled_r2_log10']:.4f}`，"
        f"`R2(cycles)={best_overall['pooled_r2_cycles']:.4f}`，"
        f"`MAPE={best_overall['pooled_mape_percent']:.2f}%`。"
    )
    lines.append(
        f"- 相比 Phase 4A 随机 5 折源域基线 `0.8611`，协议留出口径下仅下降 "
        f"`{delta_vs_phase4a:+.4f}`。"
    )
    lines.append(
        f"- 最优协议级平均误差结果：`{best_protocol_mean_mape['model_name']}` @ "
        f"`{best_protocol_mean_mape['feature_set_name']}` -> "
        f"`mean protocol MAPE={best_protocol_mean_mape['mean_protocol_mape_percent']:.2f}%`。"
    )
    lines.append(
        f"- 最优协议级稳健误差结果：`{best_protocol_mape['model_name']}` @ `{best_protocol_mape['feature_set_name']}` "
        f"-> `median protocol MAPE={best_protocol_mape['median_protocol_mape_percent']:.2f}%`。"
    )
    lines.append("")
    top_summary = summary_df.head(12).rename(
        columns={
            "feature_set_name": "特征集",
            "model_name": "模型",
            "feature_policy": "特征策略",
            "pooled_r2_log10": "汇总R2(log10)",
            "pooled_r2_cycles": "汇总R2(cycles)",
            "pooled_mape_percent": "汇总MAPE(%)",
            "mean_protocol_mape_percent": "协议平均MAPE(%)",
            "median_protocol_mape_percent": "协议中位MAPE(%)",
        }
    )
    lines.extend(
        markdown_table(
            top_summary,
            columns=[
                "特征集",
                "模型",
                "特征策略",
                "汇总R2(log10)",
                "汇总R2(cycles)",
                "汇总MAPE(%)",
                "协议平均MAPE(%)",
                "协议中位MAPE(%)",
            ],
            float_cols=[
                "汇总R2(log10)",
                "汇总R2(cycles)",
                "汇总MAPE(%)",
                "协议平均MAPE(%)",
                "协议中位MAPE(%)",
            ],
        )
    )
    lines.append("")
    lines.append("## 5. 训练折内特征筛选稳定性")
    if feature_stability_df.empty:
        lines.append("- 本次运行未生成 `top8/top10` 稳定性统计。")
    else:
        stability_table = feature_stability_df.head(16).rename(
            columns={
                "feature_set_name": "特征集",
                "feature_name": "特征名",
                "selected_count": "入选次数",
                "total_fold_count": "总折数",
                "selection_rate": "入选比例",
            }
        )
        lines.extend(
            markdown_table(
                stability_table,
                columns=["特征集", "特征名", "入选次数", "总折数", "入选比例"],
                float_cols=["入选比例"],
            )
        )
    lines.append("")
    lines.append("## 6. 结果解读")
    lines.append("- 这一步的难度明显高于普通随机 5 折，因为测试样本来自完整未见协议，而不是同协议样本被打散后的随机留出。")
    lines.append("- 大量协议家族只有 1 个样本，且不少多样本协议规模也很小，因此协议内 `R2` 会非常不稳定；本报告把全样本汇总指标和协议级 `MAPE` 作为主判据。")
    lines.append("- 如果 `top8/top10` 仍然稳定领先，说明第四阶段筛出的公共特征不仅能跨数据集，也能跨协议迁移。")
    lines.append("")
    lines.append("## 7. 输出文件")
    lines.append(f"- `{GROUPS_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{DISTRIBUTION_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{FOLD_FEATURE_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{FEATURE_STABILITY_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{SUMMARY_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{PREDICTION_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{PER_PROTOCOL_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{REPORT_PATH.relative_to(BASE_DIR)}`")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()

    log("[Phase4C] Loading FastCharge public features...")
    fastcharge_df = p4.load_fastcharge_public_features()
    fastcharge_df = attach_protocol_metadata(fastcharge_df)
    distribution_df = pd.read_csv(DISTRIBUTION_PATH)

    prediction_df, per_protocol_df, summary_df, feature_stability_df = evaluate_protocol_holdout(fastcharge_df)
    write_report(
        fastcharge_df=fastcharge_df,
        distribution_df=distribution_df,
        summary_df=summary_df,
        per_protocol_df=per_protocol_df,
        feature_stability_df=feature_stability_df,
    )

    best = summary_df.iloc[0]
    log("[Phase4C] Done.")
    log(
        "[Phase4C] Best config => "
        f"{best['model_name']} @ {best['feature_set_name']} | "
        f"pooled R2(log10)={best['pooled_r2_log10']:.4f} | "
        f"MAPE={best['pooled_mape_percent']:.2f}%"
    )


if __name__ == "__main__":
    main()
