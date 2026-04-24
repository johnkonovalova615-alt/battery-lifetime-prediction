"""
Phase 4B: Early-cycle limit validation.

Goal
----
Quantify how prediction quality changes when we only use the first
5 / 10 / 20 / 50 / 80 / 100 cycles, and identify the earliest window that
reaches a practically stable accuracy range.
"""

from __future__ import annotations

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVR

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
except Exception:  # pragma: no cover
    xgb = None

import phase4_cross_dataset_generalization as p4


BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results_phase4"
FEATURE_DIR = RESULT_DIR / "phase4b_features"

WINDOWS = [5, 10, 20, 50, 80, 100]
CV = KFold(n_splits=5, shuffle=True, random_state=42)

SOURCE_DETAIL_PATH = RESULT_DIR / "phase4b_source_cv_detailed.csv"
TRANSFER_DETAIL_PATH = RESULT_DIR / "phase4b_transfer_detailed.csv"
SUMMARY_PATH = RESULT_DIR / "phase4b_summary.csv"
REPORT_PATH = RESULT_DIR / "phase4b_early_cycle_report.md"

EARLY_FEATURES = [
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
    "F13_dq_skew_end_2",
    "F14_dq_mean_end_2",
    "F15_dq_var_end_mid",
    "F16_dq_min_end_mid",
    "F17_dq_skew_end_mid",
    "F18_dq_mean_end_mid",
]

FEATURE_SET_ORDER = ["full18", "top8", "top12"]


def log(message: str) -> None:
    print(message, flush=True)


def ensure_dirs() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FEATURE_DIR.mkdir(parents=True, exist_ok=True)


def prefix_slice(values: Iterable[float], end_cycle: int, start_cycle: int = 2) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) < end_cycle:
        return np.asarray([], dtype=float)
    window = arr[start_cycle - 1 : end_cycle]
    return window[np.isfinite(window)]


def safe_prefix_slope(values: Iterable[float], end_cycle: int, start_cycle: int = 2) -> float:
    window = prefix_slice(values, end_cycle=end_cycle, start_cycle=start_cycle)
    if len(window) < 2 or np.allclose(window, window[0], equal_nan=True):
        return np.nan if len(window) == 0 else 0.0
    x = np.arange(start_cycle, start_cycle + len(window), dtype=float)
    return float(np.polyfit(x, window, 1)[0])


def safe_prefix_mean(values: Iterable[float], end_cycle: int, start_cycle: int = 2) -> float:
    window = prefix_slice(values, end_cycle=end_cycle, start_cycle=start_cycle)
    if len(window) == 0:
        return np.nan
    return float(np.mean(window))


def safe_prefix_var(values: Iterable[float], end_cycle: int, start_cycle: int = 2) -> float:
    window = prefix_slice(values, end_cycle=end_cycle, start_cycle=start_cycle)
    if len(window) == 0:
        return np.nan
    return float(np.var(window))


def middle_cycle(end_cycle: int) -> int:
    return max(3, end_cycle // 2)


def fastcharge_curve_for_cycle(
    cycle_index: np.ndarray,
    discharge_capacity: np.ndarray,
    cycle_number: int,
) -> Optional[np.ndarray]:
    unique_cycles = np.unique(cycle_index)
    if len(unique_cycles) < cycle_number:
        return None
    cycle_value = unique_cycles[cycle_number - 1]
    mask = np.where(cycle_index == cycle_value)[0]
    if len(mask) < 500:
        return None
    arr = np.asarray(discharge_capacity[mask], dtype=float)
    arr = arr[np.isfinite(arr)]
    return arr if len(arr) >= 500 else None


def severson_curve_for_cycle(cycles: Dict[str, dict], cycle_number: int) -> Optional[np.ndarray]:
    ordered_keys = p4.sorted_cycle_keys(cycles)
    if len(ordered_keys) < cycle_number:
        return None
    cycle_data = cycles[ordered_keys[cycle_number - 1]]
    if "Qdlin" in cycle_data:
        arr = np.asarray(cycle_data["Qdlin"], dtype=float)
    elif "Qd" in cycle_data:
        arr = np.asarray(cycle_data["Qd"], dtype=float)
    else:
        return None
    arr = arr[np.isfinite(arr)]
    return arr if len(arr) >= 500 else None


def curve_pair_features(
    q_ref: Optional[np.ndarray],
    q_end: Optional[np.ndarray],
    prefix: str,
) -> Dict[str, float]:
    if q_ref is None or q_end is None:
        return {
            f"{prefix}_var": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_skew": np.nan,
            f"{prefix}_mean": np.nan,
        }

    dq = q_end[: min(len(q_end), len(q_ref))] - q_ref[: min(len(q_end), len(q_ref))]
    dq = dq[np.isfinite(dq)]
    if len(dq) < 500:
        return {
            f"{prefix}_var": np.nan,
            f"{prefix}_min": np.nan,
            f"{prefix}_skew": np.nan,
            f"{prefix}_mean": np.nan,
        }

    series = pd.Series(dq)
    return {
        f"{prefix}_var": float(np.log10(np.var(dq) + 1e-10)),
        f"{prefix}_min": float(np.log10(abs(np.min(dq)) + 1e-10)),
        f"{prefix}_skew": float(series.skew()),
        f"{prefix}_mean": float(np.mean(dq)),
    }


def normalize_early_frame(df: pd.DataFrame, dataset: str, end_cycle: int) -> pd.DataFrame:
    out = df.copy()
    out["dataset"] = dataset
    out["end_cycle"] = end_cycle
    for col in EARLY_FEATURES:
        if col not in out.columns:
            out[col] = np.nan
    ordered = ["dataset", "end_cycle", "battery_id", "cycle_life", *EARLY_FEATURES]
    out = out.loc[:, ordered]
    out = out.replace([np.inf, -np.inf], np.nan)
    for col in EARLY_FEATURES:
        median = out[col].median()
        fill_value = 0.0 if pd.isna(median) else float(median)
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float).fillna(fill_value)
    out["cycle_life"] = pd.to_numeric(out["cycle_life"], errors="coerce").astype(float)
    return out


def sanitize_frame(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for col in feature_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
        out[col] = out[col].replace([np.inf, -np.inf], np.nan)
        median = out[col].median()
        fill_value = 0.0 if pd.isna(median) else float(median)
        out[col] = out[col].fillna(fill_value)
    out["cycle_life"] = pd.to_numeric(out["cycle_life"], errors="coerce").astype(float)
    return out


def extract_fastcharge_window_rows(data: dict, battery_id: str, end_cycle: int) -> Optional[Dict[str, float]]:
    summary = data.get("summary", {})
    n_cycles = len(summary.get("cycle_index", []))
    if n_cycles < end_cycle:
        return None

    charge_key = "charge_duration" if "charge_duration" in summary else "charge_time"
    required_summary = [
        "discharge_capacity",
        "charge_capacity",
        "dc_internal_resistance",
        "temperature_average",
        "temperature_maximum",
        "energy_efficiency",
        charge_key,
    ]
    if any(key not in summary or len(summary.get(key, [])) < end_cycle for key in required_summary):
        return None

    mid_cycle = middle_cycle(end_cycle)
    row = {
        "battery_id": battery_id,
        "cycle_life": float(n_cycles),
        "F01_qd_delta_end_2": float(summary["discharge_capacity"][end_cycle - 1] - summary["discharge_capacity"][1]),
        "F02_qd_slope_prefix": safe_prefix_slope(summary["discharge_capacity"], end_cycle=end_cycle),
        "F03_ee_slope_prefix": safe_prefix_slope(summary["energy_efficiency"], end_cycle=end_cycle),
        "F04_ir_slope_prefix": safe_prefix_slope(summary["dc_internal_resistance"], end_cycle=end_cycle),
        "F05_chgtime_slope_prefix": safe_prefix_slope(summary[charge_key], end_cycle=end_cycle),
        "F06_ir_mean_prefix": safe_prefix_mean(summary["dc_internal_resistance"], end_cycle=end_cycle),
        "F07_ee_mean_prefix": safe_prefix_mean(summary["energy_efficiency"], end_cycle=end_cycle),
        "F08_tmax_var_prefix": safe_prefix_var(summary["temperature_maximum"], end_cycle=end_cycle),
        "F09_qc_slope_prefix": safe_prefix_slope(summary["charge_capacity"], end_cycle=end_cycle),
        "F10_tavg_mean_prefix": safe_prefix_mean(summary["temperature_average"], end_cycle=end_cycle),
    }

    cycles = data.get("cycles_interpolated", {})
    if "cycle_index" not in cycles or "discharge_capacity" not in cycles:
        row.update({col: np.nan for col in EARLY_FEATURES if col.startswith("F1")})
        return row

    cycle_index = np.asarray(cycles["cycle_index"], dtype=int)
    discharge_capacity = np.asarray(cycles["discharge_capacity"], dtype=float)

    q2 = fastcharge_curve_for_cycle(cycle_index, discharge_capacity, cycle_number=2)
    qmid = fastcharge_curve_for_cycle(cycle_index, discharge_capacity, cycle_number=mid_cycle)
    qend = fastcharge_curve_for_cycle(cycle_index, discharge_capacity, cycle_number=end_cycle)

    row.update(curve_pair_features(q2, qend, prefix="F11_dq"))
    row.update(curve_pair_features(qmid, qend, prefix="F15_dq"))
    return row


def extract_severson_window_rows(cell_id: str, cell: dict, end_cycle: int) -> Optional[Dict[str, float]]:
    summary = cell.get("summary", {})
    qd = np.asarray(summary.get("QD", []), dtype=float)
    qc = np.asarray(summary.get("QC", []), dtype=float)
    ir = np.asarray(summary.get("IR", []), dtype=float)
    chargetime = np.asarray(summary.get("chargetime", []), dtype=float)
    tavg = np.asarray(summary.get("Tavg", []), dtype=float)
    tmax = np.asarray(summary.get("Tmax", []), dtype=float)
    cycle_life = float(cell.get("cycle_life", len(summary.get("cycle", []))))

    if min(len(qd), len(qc), len(ir), len(chargetime), len(tavg), len(tmax)) < end_cycle:
        return None

    cycles = cell.get("cycles", {})
    ordered_keys = p4.sorted_cycle_keys(cycles)
    if len(ordered_keys) < end_cycle:
        return None

    ee_series = np.asarray(
        [p4.cycle_energy_efficiency(cycles[cycle_key]) for cycle_key in ordered_keys[:end_cycle]],
        dtype=float,
    )
    mid_cycle = middle_cycle(end_cycle)

    row = {
        "battery_id": cell_id,
        "cycle_life": cycle_life,
        "F01_qd_delta_end_2": float(qd[end_cycle - 1] - qd[1]),
        "F02_qd_slope_prefix": safe_prefix_slope(qd, end_cycle=end_cycle),
        "F03_ee_slope_prefix": safe_prefix_slope(ee_series, end_cycle=end_cycle),
        "F04_ir_slope_prefix": safe_prefix_slope(ir, end_cycle=end_cycle),
        "F05_chgtime_slope_prefix": safe_prefix_slope(chargetime, end_cycle=end_cycle),
        "F06_ir_mean_prefix": safe_prefix_mean(ir, end_cycle=end_cycle),
        "F07_ee_mean_prefix": safe_prefix_mean(ee_series, end_cycle=end_cycle),
        "F08_tmax_var_prefix": safe_prefix_var(tmax, end_cycle=end_cycle),
        "F09_qc_slope_prefix": safe_prefix_slope(qc, end_cycle=end_cycle),
        "F10_tavg_mean_prefix": safe_prefix_mean(tavg, end_cycle=end_cycle),
    }

    q2 = severson_curve_for_cycle(cycles, cycle_number=2)
    qmid = severson_curve_for_cycle(cycles, cycle_number=mid_cycle)
    qend = severson_curve_for_cycle(cycles, cycle_number=end_cycle)

    row.update(curve_pair_features(q2, qend, prefix="F11_dq"))
    row.update(curve_pair_features(qmid, qend, prefix="F15_dq"))
    return row


def extract_fastcharge_all_windows() -> Dict[int, pd.DataFrame]:
    rows_by_window: Dict[int, List[Dict[str, float]]] = {window: [] for window in WINDOWS}
    json_files = sorted(p4.FASTCHARGE_DIR.glob("*.json"))
    log(f"[FastCharge] Extracting early-cycle features from {len(json_files)} JSON files...")

    for idx, path in enumerate(json_files, start=1):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except Exception:
            continue

        for window in WINDOWS:
            row = extract_fastcharge_window_rows(data, battery_id=path.stem, end_cycle=window)
            if row is not None:
                rows_by_window[window].append(row)

        if idx % 20 == 0:
            log(f"  parsed {idx}/{len(json_files)} FastCharge files...")

    frames = {}
    for window in WINDOWS:
        frame = normalize_early_frame(pd.DataFrame(rows_by_window[window]), dataset="FastCharge", end_cycle=window)
        frame.to_csv(FEATURE_DIR / f"phase4b_fastcharge_features_w{window:03d}.csv", index=False)
        frames[window] = frame
    return frames


def extract_severson_all_windows() -> Dict[int, pd.DataFrame]:
    cells, status = p4.load_clean_severson_cells()
    if cells is None:
        raise FileNotFoundError(status)
    log(f"[Severson] {status}")

    rows_by_window: Dict[int, List[Dict[str, float]]] = {window: [] for window in WINDOWS}
    ordered_items = list(cells.items())
    for idx, (cell_id, cell) in enumerate(ordered_items, start=1):
        for window in WINDOWS:
            row = extract_severson_window_rows(cell_id=cell_id, cell=cell, end_cycle=window)
            if row is not None:
                rows_by_window[window].append(row)
        if idx % 25 == 0:
            log(f"  parsed {idx}/{len(ordered_items)} Severson cells...")

    frames = {}
    for window in WINDOWS:
        frame = normalize_early_frame(pd.DataFrame(rows_by_window[window]), dataset="Severson", end_cycle=window)
        frame.to_csv(FEATURE_DIR / f"phase4b_severson_features_w{window:03d}.csv", index=False)
        frames[window] = frame
    return frames


def build_feature_sets(source_df: pd.DataFrame, window: int) -> Tuple[Dict[str, List[str]], pd.DataFrame]:
    clean_source = sanitize_frame(source_df, EARLY_FEATURES)
    X = clean_source.loc[:, EARLY_FEATURES]
    y = np.log10(clean_source["cycle_life"].astype(float).values)

    selector = RandomForestRegressor(n_estimators=600, random_state=42, n_jobs=1)
    selector.fit(X, y)

    importance = (
        pd.DataFrame(
            {
                "window_end_cycle": window,
                "feature_name": EARLY_FEATURES,
                "importance": selector.feature_importances_,
            }
        )
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(FEATURE_DIR / f"phase4b_feature_importance_w{window:03d}.csv", index=False)

    ranking = importance["feature_name"].tolist()
    feature_sets = {
        "full18": EARLY_FEATURES.copy(),
        "top8": ranking[:8],
        "top12": ranking[:12],
    }
    pd.DataFrame(
        [
            {
                "window_end_cycle": window,
                "feature_set_name": name,
                "feature_count": len(cols),
                "feature_list": ", ".join(cols),
            }
            for name, cols in feature_sets.items()
        ]
    ).to_csv(FEATURE_DIR / f"phase4b_feature_sets_w{window:03d}.csv", index=False)
    return feature_sets, importance


def build_model_factories():
    def make_svr():
        return make_pipeline(
            PowerTransformer(),
            SVR(kernel="rbf", C=1.435, gamma=0.0484, epsilon=0.0196),
        )

    def make_rf():
        return RandomForestRegressor(
            n_estimators=450,
            max_depth=8,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=1,
        )

    def make_et():
        return ExtraTreesRegressor(
            n_estimators=850,
            max_depth=10,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features=0.5,
            random_state=42,
            n_jobs=1,
        )

    factories = {
        "Random Forest": make_rf,
        "ExtraTrees": make_et,
        "SVR": make_svr,
    }

    if xgb is not None:
        def make_xgb():
            return xgb.XGBRegressor(
                objective="reg:squarederror",
                n_estimators=750,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.75,
                colsample_bytree=0.82,
                reg_alpha=0.1,
                reg_lambda=1.5,
                random_state=42,
                n_jobs=1,
                verbosity=0,
            )

        def make_tree_vote():
            return VotingRegressor(
                [("rf", make_rf()), ("et", make_et()), ("xgb", make_xgb())],
                weights=[1.0, 1.3, 1.1],
            )

        factories["XGBoost"] = make_xgb
        factories["Tree Voting"] = make_tree_vote

    return factories


def evaluate_source_window(window: int, df: pd.DataFrame, feature_sets: Dict[str, List[str]]) -> Tuple[pd.DataFrame, pd.Series]:
    rows = []
    best_row: Optional[pd.Series] = None

    for feature_set_name in FEATURE_SET_ORDER:
        feature_cols = feature_sets[feature_set_name]
        clean_df = sanitize_frame(df, feature_cols)
        X = clean_df.loc[:, feature_cols].to_numpy(dtype=float)
        y_log = np.log10(clean_df["cycle_life"].astype(float).values)
        y_cycles = clean_df["cycle_life"].astype(float).values

        for model_name, factory in build_model_factories().items():
            try:
                model = factory()
                scores = cross_val_score(model, X, y_log, cv=CV, scoring="r2", n_jobs=1)
                pred_log = cross_val_predict(model, X, y_log, cv=CV, n_jobs=1)
                pred_cycles = np.power(10.0, pred_log)
                row = {
                    "window_end_cycle": window,
                    "feature_set_name": feature_set_name,
                    "feature_count": len(feature_cols),
                    "feature_list": ", ".join(feature_cols),
                    "model_name": model_name,
                    "mean_r2_log10_cv5": float(np.mean(scores)),
                    "std_r2_log10_cv5": float(np.std(scores)),
                    "mape_percent_oof": float(mean_absolute_percentage_error(y_cycles, pred_cycles) * 100.0),
                    "status": "ok",
                    "error_message": "",
                }
                rows.append(row)
                if best_row is None or row["mean_r2_log10_cv5"] > float(best_row["mean_r2_log10_cv5"]):
                    best_row = pd.Series(row)
            except Exception as exc:
                rows.append(
                    {
                        "window_end_cycle": window,
                        "feature_set_name": feature_set_name,
                        "feature_count": len(feature_cols),
                        "feature_list": ", ".join(feature_cols),
                        "model_name": model_name,
                        "mean_r2_log10_cv5": np.nan,
                        "std_r2_log10_cv5": np.nan,
                        "mape_percent_oof": np.nan,
                        "status": "failed",
                        "error_message": str(exc).replace("\n", " ")[:240],
                    }
                )

    detail_df = pd.DataFrame(rows).sort_values(
        by=["window_end_cycle", "mean_r2_log10_cv5", "mape_percent_oof"],
        ascending=[True, False, True],
    )
    return detail_df, best_row if best_row is not None else pd.Series(dtype=object)


def evaluate_transfer_window(
    window: int,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    direction: str,
    feature_sets: Dict[str, List[str]],
) -> pd.DataFrame:
    rows = []
    for feature_set_name in FEATURE_SET_ORDER:
        feature_cols = feature_sets[feature_set_name]
        clean_train = sanitize_frame(train_df, feature_cols)
        clean_test = sanitize_frame(test_df, feature_cols)
        X_train = clean_train.loc[:, feature_cols].to_numpy(dtype=float)
        y_train_log = np.log10(clean_train["cycle_life"].astype(float).values)
        X_test = clean_test.loc[:, feature_cols].to_numpy(dtype=float)
        y_test_cycles = clean_test["cycle_life"].astype(float).values
        y_test_log = np.log10(y_test_cycles)

        for model_name, factory in build_model_factories().items():
            try:
                model = factory()
                model.fit(X_train, y_train_log)
                pred_log = model.predict(X_test)
                pred_cycles = np.power(10.0, pred_log)
                rows.append(
                    {
                        "window_end_cycle": window,
                        "direction": direction,
                        "feature_set_name": feature_set_name,
                        "feature_count": len(feature_cols),
                        "feature_list": ", ".join(feature_cols),
                        "model_name": model_name,
                        "train_samples": int(len(clean_train)),
                        "test_samples": int(len(clean_test)),
                        "r2_log10_test": float(r2_score(y_test_log, pred_log)),
                        "r2_cycles_test": float(r2_score(y_test_cycles, pred_cycles)),
                        "mape_percent_test": float(mean_absolute_percentage_error(y_test_cycles, pred_cycles) * 100.0),
                        "status": "ok",
                        "error_message": "",
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "window_end_cycle": window,
                        "direction": direction,
                        "feature_set_name": feature_set_name,
                        "feature_count": len(feature_cols),
                        "feature_list": ", ".join(feature_cols),
                        "model_name": model_name,
                        "train_samples": int(len(clean_train)),
                        "test_samples": int(len(clean_test)),
                        "r2_log10_test": np.nan,
                        "r2_cycles_test": np.nan,
                        "mape_percent_test": np.nan,
                        "status": "failed",
                        "error_message": str(exc).replace("\n", " ")[:240],
                    }
                )

    return pd.DataFrame(rows)


def summarize_bidirectional(cross_df: pd.DataFrame, window: int) -> pd.DataFrame:
    ok_df = cross_df[(cross_df["window_end_cycle"] == window) & (cross_df["status"] == "ok")].copy()
    if ok_df.empty:
        return pd.DataFrame()
    grouped = (
        ok_df.groupby(["feature_set_name", "model_name"])
        .agg(
            direction_count=("direction", "nunique"),
            avg_r2_log10=("r2_log10_test", "mean"),
            min_r2_log10=("r2_log10_test", "min"),
            avg_mape_percent=("mape_percent_test", "mean"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["direction_count"] == 2].sort_values(
        by=["avg_r2_log10", "min_r2_log10", "avg_mape_percent"],
        ascending=[False, False, True],
    )
    return grouped.reset_index(drop=True)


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


def earliest_window(summary_df: pd.DataFrame, column: str, threshold: float) -> Optional[int]:
    subset = summary_df[summary_df[column] >= threshold].copy()
    if subset.empty:
        return None
    return int(subset.sort_values(by="window_end_cycle").iloc[0]["window_end_cycle"])


def write_report(summary_df: pd.DataFrame) -> None:
    lines: List[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    source_080 = earliest_window(summary_df, column="best_source_r2_log10", threshold=0.80)
    source_085 = earliest_window(summary_df, column="best_source_r2_log10", threshold=0.85)
    bidi_080 = earliest_window(summary_df, column="best_bidirectional_min_r2_log10", threshold=0.80)

    lines.append("# 第四阶段 B 报告：早期圈数极限验证")
    lines.append("")
    lines.append(f"- 生成时间：`{now}`")
    lines.append(f"- 评估窗口：`{', '.join(str(window) for window in WINDOWS)}`")
    lines.append(f"- 前缀公共特征池维度：`{len(EARLY_FEATURES)}`")
    lines.append("")
    lines.append("## 1. 问题定义")
    lines.append("")
    lines.append("本阶段希望回答：只使用前若干圈数据时，寿命预测性能如何变化，以及最早从第几圈开始进入相对稳定区间。")
    lines.append("")
    lines.append("为了给出一个明确口径，本报告把 `R2(log10) >= 0.80` 视为“已经进入可靠区间”的经验阈值。")
    lines.append("")
    lines.append("## 2. 窗口汇总结果")
    lines.append("")
    summary_table = summary_df.rename(
        columns={
            "window_end_cycle": "结束圈数",
            "fastcharge_samples": "FastCharge样本数",
            "severson_samples": "Severson样本数",
            "best_source_model": "源域最优模型",
            "best_source_feature_set": "源域特征集",
            "best_source_r2_log10": "源域R2(log10)",
            "best_source_mape_percent": "源域MAPE(%)",
            "best_f2s_model": "F->S最优模型",
            "best_f2s_feature_set": "F->S特征集",
            "best_f2s_r2_log10": "F->S R2(log10)",
            "best_f2s_mape_percent": "F->S MAPE(%)",
            "best_bidirectional_model": "双向最优模型",
            "best_bidirectional_feature_set": "双向特征集",
            "best_bidirectional_avg_r2_log10": "双向平均R2(log10)",
            "best_bidirectional_min_r2_log10": "双向最小R2(log10)",
        }
    )
    lines.extend(
        markdown_table(
            summary_table,
            columns=[
                "结束圈数",
                "FastCharge样本数",
                "Severson样本数",
                "源域最优模型",
                "源域特征集",
                "源域R2(log10)",
                "F->S最优模型",
                "F->S特征集",
                "F->S R2(log10)",
                "双向最优模型",
                "双向特征集",
                "双向平均R2(log10)",
                "双向最小R2(log10)",
            ],
            float_cols=[
                "源域R2(log10)",
                "F->S R2(log10)",
                "双向平均R2(log10)",
                "双向最小R2(log10)",
            ],
        )
    )
    lines.append("")
    lines.append("## 3. 最早达到稳定区间的窗口")
    lines.append("")
    lines.append(f"- 源域最优结果首次达到 `R2(log10) >= 0.80` 的窗口：`{source_080 if source_080 is not None else '未达到'}`")
    lines.append(f"- 源域最优结果首次达到 `R2(log10) >= 0.85` 的窗口：`{source_085 if source_085 is not None else '未达到'}`")
    lines.append(f"- 双向迁移最小值首次达到 `R2(log10) >= 0.80` 的窗口：`{bidi_080 if bidi_080 is not None else '未达到'}`")
    lines.append("")
    lines.append("## 4. 结论")
    lines.append("")
    best_source = summary_df.sort_values(by="best_source_r2_log10", ascending=False).iloc[0]
    best_transfer = summary_df.sort_values(by="best_f2s_r2_log10", ascending=False).iloc[0]
    best_bidi = summary_df.sort_values(by="best_bidirectional_avg_r2_log10", ascending=False).iloc[0]
    lines.append(
        f"- 源域最强窗口出现在 `{int(best_source['window_end_cycle'])}` 圈，"
        f"`{best_source['best_source_model']} @ {best_source['best_source_feature_set']}`，"
        f"`R2(log10)={best_source['best_source_r2_log10']:.4f}`。"
    )
    lines.append(
        f"- `FastCharge -> Severson` 最强窗口出现在 `{int(best_transfer['window_end_cycle'])}` 圈，"
        f"`{best_transfer['best_f2s_model']} @ {best_transfer['best_f2s_feature_set']}`，"
        f"`R2(log10)={best_transfer['best_f2s_r2_log10']:.4f}`。"
    )
    lines.append(
        f"- 双向最稳窗口出现在 `{int(best_bidi['window_end_cycle'])}` 圈，"
        f"`{best_bidi['best_bidirectional_model']} @ {best_bidi['best_bidirectional_feature_set']}`，"
        f"`avg R2(log10)={best_bidi['best_bidirectional_avg_r2_log10']:.4f}`，"
        f"`min R2(log10)={best_bidi['best_bidirectional_min_r2_log10']:.4f}`。"
    )
    lines.append("")
    lines.append("## 5. 输出文件")
    lines.append("")
    lines.append(f"- `{SOURCE_DETAIL_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{TRANSFER_DETAIL_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{SUMMARY_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{REPORT_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{FEATURE_DIR.relative_to(BASE_DIR)}`")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    log("=" * 72)
    log("Phase 4B: Early-cycle limit validation")
    log("=" * 72)

    fastcharge_frames = extract_fastcharge_all_windows()
    severson_frames = extract_severson_all_windows()

    source_rows = []
    transfer_rows = []
    summary_rows = []

    for window in WINDOWS:
        log(f"[Window {window}] Building feature sets...")
        fast_df = fastcharge_frames[window]
        sev_df = severson_frames[window]
        feature_sets, _ = build_feature_sets(fast_df, window=window)

        source_detail_df, best_source_row = evaluate_source_window(window=window, df=fast_df, feature_sets=feature_sets)
        source_rows.append(source_detail_df)

        transfer_rows.append(
            evaluate_transfer_window(
                window=window,
                train_df=fast_df,
                test_df=sev_df,
                direction="FastCharge -> Severson",
                feature_sets=feature_sets,
            )
        )
        transfer_rows.append(
            evaluate_transfer_window(
                window=window,
                train_df=sev_df,
                test_df=fast_df,
                direction="Severson -> FastCharge",
                feature_sets=feature_sets,
            )
        )

        current_transfer_df = pd.concat(transfer_rows, ignore_index=True)
        ok_transfer = current_transfer_df[
            (current_transfer_df["window_end_cycle"] == window) & (current_transfer_df["status"] == "ok")
        ].copy()

        fast_to_sev = ok_transfer[ok_transfer["direction"] == "FastCharge -> Severson"].sort_values(
            by=["r2_log10_test", "mape_percent_test"],
            ascending=[False, True],
        )
        sev_to_fast = ok_transfer[ok_transfer["direction"] == "Severson -> FastCharge"].sort_values(
            by=["r2_log10_test", "mape_percent_test"],
            ascending=[False, True],
        )
        bidirectional = summarize_bidirectional(current_transfer_df, window=window)

        best_f2s = fast_to_sev.iloc[0] if not fast_to_sev.empty else pd.Series(dtype=object)
        best_s2f = sev_to_fast.iloc[0] if not sev_to_fast.empty else pd.Series(dtype=object)
        best_bidi = bidirectional.iloc[0] if not bidirectional.empty else pd.Series(dtype=object)

        summary_rows.append(
            {
                "window_end_cycle": window,
                "fastcharge_samples": int(len(fast_df)),
                "severson_samples": int(len(sev_df)),
                "best_source_model": best_source_row.get("model_name", ""),
                "best_source_feature_set": best_source_row.get("feature_set_name", ""),
                "best_source_r2_log10": best_source_row.get("mean_r2_log10_cv5", np.nan),
                "best_source_mape_percent": best_source_row.get("mape_percent_oof", np.nan),
                "best_f2s_model": best_f2s.get("model_name", ""),
                "best_f2s_feature_set": best_f2s.get("feature_set_name", ""),
                "best_f2s_r2_log10": best_f2s.get("r2_log10_test", np.nan),
                "best_f2s_mape_percent": best_f2s.get("mape_percent_test", np.nan),
                "best_s2f_model": best_s2f.get("model_name", ""),
                "best_s2f_feature_set": best_s2f.get("feature_set_name", ""),
                "best_s2f_r2_log10": best_s2f.get("r2_log10_test", np.nan),
                "best_s2f_mape_percent": best_s2f.get("mape_percent_test", np.nan),
                "best_bidirectional_model": best_bidi.get("model_name", ""),
                "best_bidirectional_feature_set": best_bidi.get("feature_set_name", ""),
                "best_bidirectional_avg_r2_log10": best_bidi.get("avg_r2_log10", np.nan),
                "best_bidirectional_min_r2_log10": best_bidi.get("min_r2_log10", np.nan),
                "best_bidirectional_avg_mape_percent": best_bidi.get("avg_mape_percent", np.nan),
            }
        )

        log(
            f"[Window {window}] source best={best_source_row.get('model_name', '?')} @ "
            f"{best_source_row.get('feature_set_name', '?')} | "
            f"R2={best_source_row.get('mean_r2_log10_cv5', np.nan):.4f}"
        )
        if not best_f2s.empty:
            log(
                f"[Window {window}] FastCharge -> Severson best="
                f"{best_f2s['model_name']} @ {best_f2s['feature_set_name']} | "
                f"R2={best_f2s['r2_log10_test']:.4f}"
            )
        if not best_bidi.empty:
            log(
                f"[Window {window}] bidirectional best="
                f"{best_bidi['model_name']} @ {best_bidi['feature_set_name']} | "
                f"avg={best_bidi['avg_r2_log10']:.4f} | min={best_bidi['min_r2_log10']:.4f}"
            )

    source_detail_all = pd.concat(source_rows, ignore_index=True)
    transfer_detail_all = pd.concat(transfer_rows, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows).sort_values(by="window_end_cycle").reset_index(drop=True)

    source_detail_all.to_csv(SOURCE_DETAIL_PATH, index=False)
    transfer_detail_all.to_csv(TRANSFER_DETAIL_PATH, index=False)
    summary_df.to_csv(SUMMARY_PATH, index=False)
    write_report(summary_df)

    log(f"[DONE] Source detail written to: {SOURCE_DETAIL_PATH}")
    log(f"[DONE] Transfer detail written to: {TRANSFER_DETAIL_PATH}")
    log(f"[DONE] Summary written to: {SUMMARY_PATH}")
    log(f"[DONE] Report written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
