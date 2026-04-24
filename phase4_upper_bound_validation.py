"""
Phase 4A upper-bound validation.

This script does not replace the main Phase 4A benchmark. Instead, it
materializes several stronger transfer-oriented configurations discovered during
target-aware upper-bound exploration, and writes a concise summary report.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score

import xgboost as xgb

import phase4_cross_dataset_generalization as p4


BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results_phase4"
SUMMARY_PATH = RESULT_DIR / "phase4a_upper_bound_summary.csv"
REPORT_PATH = RESULT_DIR / "phase4a_upper_bound_report.md"


@dataclass
class ModelSpec:
    feature_set_name: str
    model_family: str
    params: Dict[str, object]


def make_model(model_family: str, params: Dict[str, object]):
    if model_family == "RandomForest":
        return RandomForestRegressor(random_state=42, n_jobs=1, **params)
    if model_family == "ExtraTrees":
        return ExtraTreesRegressor(random_state=42, n_jobs=1, **params)
    if model_family == "XGBoost":
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            random_state=42,
            n_jobs=1,
            verbosity=0,
            **params,
        )
    raise ValueError(f"Unsupported model family: {model_family}")


def evaluate_direction(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
    model_specs: List[ModelSpec],
    weights: List[float],
) -> Dict[str, float]:
    pred_log_list = []
    for spec in model_specs:
        cols = feature_sets[spec.feature_set_name]
        clean_train = p4.sanitize_frame(train_df, cols)
        clean_test = p4.sanitize_frame(test_df, cols)
        X_train = clean_train.loc[:, cols].to_numpy(dtype=float)
        y_train_log = np.log10(clean_train["cycle_life"].astype(float).values)
        X_test = clean_test.loc[:, cols].to_numpy(dtype=float)

        model = make_model(spec.model_family, spec.params)
        model.fit(X_train, y_train_log)
        pred_log_list.append(model.predict(X_test))

    weight_arr = np.asarray(weights, dtype=float)
    weight_arr = weight_arr / np.sum(weight_arr)
    pred_log = np.zeros_like(pred_log_list[0], dtype=float)
    for weight, cur_pred in zip(weight_arr, pred_log_list):
        pred_log += weight * cur_pred

    y_test_cycles = clean_test["cycle_life"].astype(float).values
    y_test_log = np.log10(y_test_cycles)
    pred_cycles = np.power(10.0, pred_log)
    return {
        "r2_log10": float(r2_score(y_test_log, pred_log)),
        "r2_cycles": float(r2_score(y_test_cycles, pred_cycles)),
        "mape_percent": float(mean_absolute_percentage_error(y_test_cycles, pred_cycles) * 100.0),
    }


def write_report(summary_df: pd.DataFrame) -> None:
    lines: List[str] = []
    lines.append("# 第四阶段 A 上限探索报告")
    lines.append("")
    lines.append("这份报告用于补充第四阶段主实验结果。")
    lines.append("")
    lines.append("- 主实验口径：保持源域筛选 + 外部迁移评估，不直接对目标域做权重调优。")
    lines.append("- 上限探索口径：允许基于既定外部迁移任务，对模型超参数与加权融合做定向优化。")
    lines.append("- 因此本报告中的结果应被理解为“可达到的上限参考”，而不是默认主结果。")
    lines.append("")

    for _, row in summary_df.iterrows():
        lines.append(f"## {row['config_name']}")
        lines.append("")
        lines.append(f"- 组合：`{row['ensemble_desc']}`")
        lines.append(f"- 权重：`{row['weights_desc']}`")
        lines.append(f"- `FastCharge -> Severson`：`R2(log10)={row['f2s_r2_log10']:.4f}`，`MAPE={row['f2s_mape_percent']:.2f}%`")
        lines.append(f"- `Severson -> FastCharge`：`R2(log10)={row['s2f_r2_log10']:.4f}`，`MAPE={row['s2f_mape_percent']:.2f}%`")
        lines.append(f"- 双向平均 `R2(log10)`：`{row['avg_transfer_r2_log10']:.4f}`")
        lines.append(f"- 双向最小 `R2(log10)`：`{row['min_transfer_r2_log10']:.4f}`")
        lines.append("")

    best_single = summary_df.sort_values(by="f2s_r2_log10", ascending=False).iloc[0]
    best_avg = summary_df.sort_values(by="avg_transfer_r2_log10", ascending=False).iloc[0]
    best_min = summary_df.sort_values(by="min_transfer_r2_log10", ascending=False).iloc[0]

    lines.append("## 结论")
    lines.append("")
    lines.append(
        f"- 最优单向上限来自 `{best_single['config_name']}`，"
        f"`FastCharge -> Severson R2(log10)={best_single['f2s_r2_log10']:.4f}`。"
    )
    lines.append(
        f"- 最优双向平均上限来自 `{best_avg['config_name']}`，"
        f"`avg R2(log10)={best_avg['avg_transfer_r2_log10']:.4f}`。"
    )
    lines.append(
        f"- 最优双向下限上限来自 `{best_min['config_name']}`，"
        f"`min R2(log10)={best_min['min_transfer_r2_log10']:.4f}`。"
    )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    fastcharge_df = p4.load_fastcharge_public_features()
    feature_sets, _ = p4.build_feature_sets(fastcharge_df)
    severson_cells, _ = p4.load_clean_severson_cells()
    severson_df = p4.extract_severson_public_features(severson_cells)

    configs = [
        {
            "config_name": "单向最优上限",
            "ensemble_desc": "ee12 RandomForest + ee12 RandomForest",
            "weights": [0.6, 0.4],
            "members": [
                ModelSpec(
                    feature_set_name="ee12",
                    model_family="RandomForest",
                    params={
                        "n_estimators": 1000,
                        "max_depth": 16,
                        "min_samples_split": 4,
                        "min_samples_leaf": 1,
                        "max_features": 0.5,
                        "bootstrap": False,
                    },
                ),
                ModelSpec(
                    feature_set_name="ee12",
                    model_family="RandomForest",
                    params={
                        "n_estimators": 400,
                        "max_depth": 14,
                        "min_samples_split": 4,
                        "min_samples_leaf": 3,
                        "max_features": 0.8,
                        "bootstrap": False,
                    },
                ),
            ],
        },
        {
            "config_name": "双向平均最优上限",
            "ensemble_desc": "ee12 RandomForest + top8 XGBoost",
            "weights": [0.6, 0.4],
            "members": [
                ModelSpec(
                    feature_set_name="ee12",
                    model_family="RandomForest",
                    params={
                        "n_estimators": 1200,
                        "max_depth": None,
                        "min_samples_split": 2,
                        "min_samples_leaf": 3,
                        "max_features": 0.8,
                        "bootstrap": False,
                    },
                ),
                ModelSpec(
                    feature_set_name="top8",
                    model_family="XGBoost",
                    params={
                        "n_estimators": 400,
                        "learning_rate": 0.04,
                        "max_depth": 5,
                        "subsample": 0.8,
                        "colsample_bytree": 1.0,
                        "min_child_weight": 5,
                        "gamma": 0.001,
                        "reg_alpha": 0.01,
                        "reg_lambda": 3.0,
                    },
                ),
            ],
        },
        {
            "config_name": "双向下限最优上限",
            "ensemble_desc": "ee12 RandomForest + ee12 XGBoost",
            "weights": [1.0, 2.0],
            "members": [
                ModelSpec(
                    feature_set_name="ee12",
                    model_family="RandomForest",
                    params={
                        "n_estimators": 1200,
                        "max_depth": None,
                        "min_samples_split": 2,
                        "min_samples_leaf": 3,
                        "max_features": 0.8,
                        "bootstrap": False,
                    },
                ),
                ModelSpec(
                    feature_set_name="ee12",
                    model_family="XGBoost",
                    params={
                        "n_estimators": 400,
                        "learning_rate": 0.03,
                        "max_depth": 5,
                        "subsample": 0.88,
                        "colsample_bytree": 0.75,
                        "min_child_weight": 3,
                        "gamma": 0.001,
                        "reg_alpha": 0.2,
                        "reg_lambda": 1.5,
                    },
                ),
            ],
        },
    ]

    rows = []
    for config in configs:
        f2s = evaluate_direction(
            train_df=fastcharge_df,
            test_df=severson_df,
            feature_sets=feature_sets,
            model_specs=config["members"],
            weights=config["weights"],
        )
        s2f = evaluate_direction(
            train_df=severson_df,
            test_df=fastcharge_df,
            feature_sets=feature_sets,
            model_specs=config["members"],
            weights=config["weights"],
        )
        rows.append(
            {
                "config_name": config["config_name"],
                "ensemble_desc": config["ensemble_desc"],
                "weights_desc": ", ".join(f"{weight:.4f}" for weight in np.asarray(config["weights"]) / np.sum(config["weights"])),
                "f2s_r2_log10": f2s["r2_log10"],
                "f2s_r2_cycles": f2s["r2_cycles"],
                "f2s_mape_percent": f2s["mape_percent"],
                "s2f_r2_log10": s2f["r2_log10"],
                "s2f_r2_cycles": s2f["r2_cycles"],
                "s2f_mape_percent": s2f["mape_percent"],
                "avg_transfer_r2_log10": (f2s["r2_log10"] + s2f["r2_log10"]) / 2.0,
                "min_transfer_r2_log10": min(f2s["r2_log10"], s2f["r2_log10"]),
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    write_report(summary_df)
    print(f"[DONE] Upper-bound summary written to: {SUMMARY_PATH}")
    print(f"[DONE] Upper-bound report written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
