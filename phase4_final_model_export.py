"""
phase4_final_model_export.py
============================
最终版本固化：导出 Phase 4 v2 双版本部署模型。

对外只保留两条口径：
1. 100 圈高精度版：基于 Phase 4D 最优窗口，ExtraTrees @ top12
2. 80 圈平衡版：基于 Phase 4D 最佳平衡窗口，ExtraTrees @ full18
"""

from __future__ import annotations

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import phase4b_early_cycle_limits as p4b


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "model_artifacts"
FEATURE_DIR = BASE_DIR / "results_phase4" / "phase4b_features"
PHASE4D_SUMMARY_PATH = BASE_DIR / "results_phase4" / "phase4d_protocol_window_best_summary.csv"
MANIFEST_PATH = ARTIFACT_DIR / "deployment_profiles_v2.json"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_LABELS = {
    "F01_qd_delta_end_2": "Qd(end-2) 容量差",
    "F02_qd_slope_prefix": "放电容量前缀斜率",
    "F03_ee_slope_prefix": "能量效率前缀斜率",
    "F04_ir_slope_prefix": "内阻前缀斜率",
    "F05_chgtime_slope_prefix": "充电时长前缀斜率",
    "F06_ir_mean_prefix": "前期平均内阻",
    "F07_ee_mean_prefix": "前期平均能量效率",
    "F08_tmax_var_prefix": "前期最高温方差",
    "F09_qc_slope_prefix": "充电容量前缀斜率",
    "F10_tavg_mean_prefix": "前期平均温度",
    "F11_dq_var_end_2": "ΔQ(end-2) 方差",
    "F12_dq_min_end_2": "ΔQ(end-2) 最小值",
    "F13_dq_skew_end_2": "ΔQ(end-2) 偏度",
    "F14_dq_mean_end_2": "ΔQ(end-2) 均值",
    "F15_dq_var_end_mid": "ΔQ(end-mid) 方差",
    "F16_dq_min_end_mid": "ΔQ(end-mid) 最小值",
    "F17_dq_skew_end_mid": "ΔQ(end-mid) 偏度",
    "F18_dq_mean_end_mid": "ΔQ(end-mid) 均值",
}

PROFILE_SPECS: Dict[str, Dict[str, object]] = {
    "window100_high_accuracy": {
        "display_name": "V2-100圈高精度版",
        "description": "基于 Phase 4D 最优窗口的部署模型，适合已拥有 100 圈数据时追求更高精度。",
        "window_end_cycle": 100,
        "model_name": "ExtraTrees",
        "feature_set_name": "top12",
        "feature_names": [
            "F01_qd_delta_end_2",
            "F02_qd_slope_prefix",
            "F03_ee_slope_prefix",
            "F04_ir_slope_prefix",
            "F05_chgtime_slope_prefix",
            "F06_ir_mean_prefix",
            "F07_ee_mean_prefix",
            "F08_tmax_var_prefix",
            "F09_qc_slope_prefix",
            "F10_tavg_mean_prefix",
            "F11_dq_var_end_2",
            "F12_dq_min_end_2",
        ],
    },
    "window80_balanced": {
        "display_name": "V2-80圈平衡版",
        "description": "基于 Phase 4D 最佳平衡窗口的部署模型，适合未见协议场景下兼顾提前量与稳健性。",
        "window_end_cycle": 80,
        "model_name": "ExtraTrees",
        "feature_set_name": "full18",
        "feature_names": p4b.EARLY_FEATURES.copy(),
    },
}


def log(message: str) -> None:
    print(message, flush=True)


def load_window_frame(window: int) -> pd.DataFrame:
    path = FEATURE_DIR / f"phase4b_fastcharge_features_w{window:03d}.csv"
    if not path.exists():
        raise FileNotFoundError(f"缺少 Phase 4B 特征文件: {path}")
    return pd.read_csv(path)


def sanitize_frame(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in feature_names:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)
        median = out[col].median()
        fill_value = 0.0 if pd.isna(median) else float(median)
        out[col] = out[col].fillna(fill_value)
    out["cycle_life"] = pd.to_numeric(out["cycle_life"], errors="coerce").astype(float)
    return out


def compute_feature_fill_values(df: pd.DataFrame, feature_names: List[str]) -> Dict[str, float]:
    fill_values: Dict[str, float] = {}
    for name in feature_names:
        series = pd.to_numeric(df[name], errors="coerce").astype(float)
        series = series.replace([np.inf, -np.inf], np.nan)
        median = series.median()
        fill_values[name] = 0.0 if pd.isna(median) else round(float(median), 10)
    return fill_values


def build_model(model_name: str):
    factories = p4b.build_model_factories()
    if model_name not in factories:
        raise KeyError(f"未找到模型工厂: {model_name}")
    return factories[model_name]()


def build_manifest_entry(
    profile_key: str,
    spec: Dict[str, object],
    model_path: Path,
    train_r2: float,
    train_samples: int,
    feature_count: int,
    feature_fill_values: Dict[str, float],
    phase4d_window_row: pd.Series,
) -> Dict[str, object]:
    feature_names = list(spec["feature_names"])
    feature_labels = {name: FEATURE_LABELS.get(name, name) for name in feature_names}
    return {
        "profile_key": profile_key,
        "display_name": spec["display_name"],
        "description": spec["description"],
        "window_end_cycle": int(spec["window_end_cycle"]),
        "model_name": spec["model_name"],
        "feature_set_name": spec["feature_set_name"],
        "feature_count": feature_count,
        "feature_names": feature_names,
        "feature_labels": feature_labels,
        "feature_fill_values": feature_fill_values,
        "target": "log10(cycle_life)",
        "artifact_path": model_path.relative_to(BASE_DIR).as_posix(),
        "train_samples": train_samples,
        "train_r2_full": round(train_r2, 6),
        "phase4d_reference_r2_log10": round(float(phase4d_window_row["best_overall_r2_log10"]), 6),
        "phase4d_reference_r2_cycles": round(float(phase4d_window_row["best_overall_r2_cycles"]), 6),
        "phase4d_reference_mape_percent": round(float(phase4d_window_row["best_overall_mape_percent"]), 6),
        "phase4d_reference_protocol_mean_mape": round(float(phase4d_window_row["best_overall_protocol_mean_mape"]), 6),
        "phase4d_reference_protocol_median_mape": round(float(phase4d_window_row["best_overall_protocol_median_mape"]), 6),
    }


def main() -> None:
    log("=" * 64)
    log("最终版本固化：导出 Phase 4 v2 双版本部署模型")
    log("=" * 64)

    if not PHASE4D_SUMMARY_PATH.exists():
        raise FileNotFoundError(
            f"缺少 Phase 4D 汇总结论文件: {PHASE4D_SUMMARY_PATH}\n请先运行 phase4d_protocol_early_windows.py"
        )
    phase4d_summary = pd.read_csv(PHASE4D_SUMMARY_PATH)

    manifest = {
        "deployment_version": "v2",
        "project_phase": "Phase 4 Final Deployment",
        "created_at": datetime.now().isoformat(),
        "default_profile": "window100_high_accuracy",
        "profiles": [],
    }

    for profile_key, spec in PROFILE_SPECS.items():
        window = int(spec["window_end_cycle"])
        model_name = str(spec["model_name"])
        feature_names = list(spec["feature_names"])

        log(f"[EXPORT] {profile_key} | window={window} | model={model_name} | features={len(feature_names)}")
        df = load_window_frame(window)
        df = sanitize_frame(df, feature_names)
        fill_values = compute_feature_fill_values(df, feature_names)

        x_train = df.loc[:, feature_names].to_numpy(dtype=float)
        y_log = np.log10(df["cycle_life"].astype(float).values)

        model = build_model(model_name)
        model.fit(x_train, y_log)
        train_r2 = float(r2_score(y_log, model.predict(x_train)))

        model_path = ARTIFACT_DIR / f"{profile_key}_v2.pkl"
        joblib.dump(model, model_path, compress=0, protocol=3)
        log(f"  saved model: {model_path.name} | train_r2={train_r2:.4f}")

        phase4d_window_row = phase4d_summary[phase4d_summary["window_end_cycle"] == window]
        if phase4d_window_row.empty:
            raise ValueError(f"Phase 4D 汇总中缺少窗口 {window} 的结果")
        phase4d_window_row = phase4d_window_row.iloc[0]

        manifest["profiles"].append(
            build_manifest_entry(
                profile_key=profile_key,
                spec=spec,
                model_path=model_path,
                train_r2=train_r2,
                train_samples=int(len(df)),
                feature_count=len(feature_names),
                feature_fill_values=fill_values,
                phase4d_window_row=phase4d_window_row,
            )
        )

    with MANIFEST_PATH.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)
    log(f"[DONE] Manifest saved to: {MANIFEST_PATH}")
    log("=" * 64)


if __name__ == "__main__":
    main()
