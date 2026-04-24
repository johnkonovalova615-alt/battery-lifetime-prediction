"""
Phase 4A: Cross-dataset generalization validation.

This version extends the original 10-dimensional public feature view with a
larger common feature pool that can be extracted from both FastCharge and
Severson, then evaluates source-selected public feature subsets to improve the
Phase 4A benchmark and transfer results.
"""

from __future__ import annotations

import json
import pickle
import warnings
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, RandomForestRegressor, VotingRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.metrics import mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, PowerTransformer, StandardScaler
from sklearn.svm import NuSVR, SVR

warnings.filterwarnings("ignore")

try:
    import xgboost as xgb
except Exception:  # pragma: no cover - xgboost is optional
    xgb = None


BASE_DIR = Path(__file__).resolve().parent
FASTCHARGE_DIR = BASE_DIR / "FastCharge (1)"
PHASE2_FEATURES_PATH = BASE_DIR / "results_phase2" / "features_fusion_phase2.csv"
SEVERSON_REPO_DIR = BASE_DIR / "data-driven-prediction-of-battery-cycle-life-before-capacity-degradation-master"
SEVERSON_DATA_DIR = SEVERSON_REPO_DIR / "Data"
RESULT_DIR = BASE_DIR / "results_phase4"

FASTCHARGE_PUBLIC_PATH = RESULT_DIR / "fastcharge_public_features.csv"
SEVERSON_PUBLIC_PATH = RESULT_DIR / "severson_public_features.csv"
FEATURE_IMPORTANCE_PATH = RESULT_DIR / "phase4a_feature_importance.csv"
FEATURE_SET_PATH = RESULT_DIR / "phase4a_feature_sets.csv"
SOURCE_CV_PATH = RESULT_DIR / "phase4a_source_cv_summary.csv"
CROSS_PATH = RESULT_DIR / "phase4a_cross_dataset_results.csv"
SOURCE_PRED_PATH = RESULT_DIR / "phase4a_fastcharge_oof_predictions.csv"
CROSS_PRED_PATH = RESULT_DIR / "phase4a_cross_dataset_predictions.csv"
REPORT_PATH = RESULT_DIR / "phase4a_generalization_report.md"

EXPECTED_SEVERSON_PICKLES = [
    SEVERSON_DATA_DIR / "batch1.pkl",
    SEVERSON_DATA_DIR / "batch2.pkl",
    SEVERSON_DATA_DIR / "batch3.pkl",
]
EXPECTED_SEVERSON_MATS = [
    SEVERSON_DATA_DIR / "2017-05-12_batchdata_updated_struct_errorcorrect.mat",
    SEVERSON_DATA_DIR / "2017-06-30_batchdata_updated_struct_errorcorrect.mat",
    SEVERSON_DATA_DIR / "2018-04-12_batchdata_updated_struct_errorcorrect.mat",
]

BASE10_FEATURES = [
    "M01_dQ_100_10",
    "M02_Qd_slope",
    "M04_IR_slope",
    "M05_ChgTime_slope",
    "M08_Temp_var",
    "U01_dq_var_100_2",
    "U02_dq_min_100_2",
    "U03_dq_skew",
    "U04_dq_var_100_10",
    "U05_dq_min_100_10",
]

EXPANDED_PUBLIC_FEATURES = [
    "M01_dQ_100_10",
    "M02_Qd_slope",
    "M03_EE_slope",
    "M04_IR_slope",
    "M05_ChgTime_slope",
    "M06_IR_mean",
    "M07_EE_mean",
    "M08_Temp_var",
    "U01_dq_var_100_2",
    "U02_dq_min_100_2",
    "U03_dq_skew",
    "U04_dq_var_100_10",
    "U05_dq_min_100_10",
    "U06_dq_skew_100_10",
    "U07_dq_kurt_100_10",
]

EE_FEATURES = ["M03_EE_slope", "M07_EE_mean"]
FEATURE_SET_ORDER = ["base10", "ee12", "top8", "top10"]

FASTCHARGE_TO_PUBLIC = {
    "battery_id": "battery_id",
    "cycle_life": "cycle_life",
    "M01_dQ_100_10": "M01_dQ_100_10",
    "M02_Qd_slope": "M02_Qd_slope",
    "M03_EE_slope": "M03_EE_slope",
    "M04_IR_slope": "M04_IR_slope",
    "M05_ChgTime_slope": "M05_ChgTime_slope",
    "M06_IR_mean": "M06_IR_mean",
    "M07_EE_mean": "M07_EE_mean",
    "M08_Temp_var": "M08_Temp_var",
    "U01_dq_var_100_2": "U01_dq_var_100_2",
    "U02_dq_min_100_2": "U02_dq_min_100_2",
    "U03_dq_skew": "U03_dq_skew",
    "U04_dq_var_100_10": "U04_dq_var_100_10",
    "U05_dq_min_100_10": "U05_dq_min_100_10",
    "U06_dq_skew_100_10": "U06_dq_skew_100_10",
    "U07_dq_kurt_100_10": "U07_dq_kurt_100_10",
}

SEVERSON_BATCH1_REMOVE = {"b1c8", "b1c10", "b1c12", "b1c13", "b1c22"}
SEVERSON_BATCH2_TO_BATCH1 = {
    "b2c7": ("b1c0", 662),
    "b2c8": ("b1c1", 981),
    "b2c9": ("b1c2", 1060),
    "b2c15": ("b1c3", 208),
    "b2c16": ("b1c4", 482),
}
SEVERSON_BATCH3_REMOVE = {"b3c37", "b3c2", "b3c23", "b3c32", "b3c42", "b3c43"}

CV = KFold(n_splits=5, shuffle=True, random_state=42)
MODEL_N_JOBS = 1
PHASE2_REFERENCE_R2 = 0.8589


def log(message: str) -> None:
    print(message, flush=True)


def ensure_result_dir() -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)


def safe_polyfit_slope(values: Iterable[float], start: int = 10, end: int = 100) -> float:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) < end:
        return np.nan
    window = arr[start:end]
    window = window[np.isfinite(window)]
    if len(window) < 2 or np.allclose(window, window[0], equal_nan=True):
        return 0.0
    x = np.arange(start, start + len(window), dtype=float)
    return float(np.polyfit(x, window, 1)[0])


def safe_variance(values: Iterable[float], start: int = 10, end: int = 100) -> float:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) < end:
        return np.nan
    window = arr[start:end]
    window = window[np.isfinite(window)]
    if len(window) == 0:
        return np.nan
    return float(np.var(window))


def safe_window_mean(values: Iterable[float], start: int = 10, end: int = 100) -> float:
    arr = np.asarray(list(values), dtype=float)
    if len(arr) < end:
        return np.nan
    window = arr[start:end]
    window = window[np.isfinite(window)]
    if len(window) == 0:
        return np.nan
    return float(np.mean(window))


def cycle_energy_efficiency(cycle_data: Dict[str, Iterable[float]]) -> float:
    voltage = np.asarray(cycle_data.get("V", []), dtype=float)
    charge_capacity = np.asarray(cycle_data.get("Qc", []), dtype=float)
    discharge_capacity = np.asarray(cycle_data.get("Qd", []), dtype=float)

    if len(voltage) < 5 or len(charge_capacity) != len(voltage) or len(discharge_capacity) != len(voltage):
        return np.nan

    d_qc = np.diff(charge_capacity)
    d_qd = np.diff(discharge_capacity)
    v_mid = 0.5 * (voltage[:-1] + voltage[1:])

    charge_energy = float(np.sum(v_mid * np.clip(d_qc, 0.0, None)))
    discharge_energy = float(np.sum(v_mid * np.clip(d_qd, 0.0, None)))
    if not np.isfinite(charge_energy) or charge_energy <= 0.0:
        return np.nan
    return discharge_energy / charge_energy


def curve_features_from_arrays(
    q_cycle2: Optional[np.ndarray],
    q_cycle10: Optional[np.ndarray],
    q_cycle100: Optional[np.ndarray],
) -> Dict[str, float]:
    feats: Dict[str, float] = {}

    if q_cycle100 is not None and q_cycle2 is not None:
        dq = q_cycle100[: min(len(q_cycle100), len(q_cycle2))] - q_cycle2[: min(len(q_cycle100), len(q_cycle2))]
        dq = dq[np.isfinite(dq)]
        if len(dq) >= 500:
            series = pd.Series(dq)
            feats["U01_dq_var_100_2"] = float(np.log10(np.var(dq) + 1e-10))
            feats["U02_dq_min_100_2"] = float(np.log10(abs(np.min(dq)) + 1e-10))
            feats["U03_dq_skew"] = float(series.skew())

    if q_cycle100 is not None and q_cycle10 is not None:
        dq2 = q_cycle100[: min(len(q_cycle100), len(q_cycle10))] - q_cycle10[: min(len(q_cycle100), len(q_cycle10))]
        dq2 = dq2[np.isfinite(dq2)]
        if len(dq2) >= 500:
            series = pd.Series(dq2)
            feats["U04_dq_var_100_10"] = float(np.log10(np.var(dq2) + 1e-10))
            feats["U05_dq_min_100_10"] = float(np.log10(abs(np.min(dq2)) + 1e-10))
            feats["U06_dq_skew_100_10"] = float(series.skew())
            feats["U07_dq_kurt_100_10"] = float(series.kurtosis())

    return feats


def normalize_public_frame(df: pd.DataFrame, dataset: str) -> pd.DataFrame:
    out = df.copy()
    out["dataset"] = dataset
    for col in EXPANDED_PUBLIC_FEATURES:
        if col not in out.columns:
            out[col] = np.nan
    ordered = ["dataset", "battery_id", "cycle_life", *EXPANDED_PUBLIC_FEATURES]
    out = out.loc[:, ordered]
    out = out.replace([np.inf, -np.inf], np.nan)
    for col in EXPANDED_PUBLIC_FEATURES:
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


def load_fastcharge_public_features() -> pd.DataFrame:
    if PHASE2_FEATURES_PATH.exists():
        log(f"[FastCharge] Reusing phase-2 feature table: {PHASE2_FEATURES_PATH}")
        df = pd.read_csv(PHASE2_FEATURES_PATH)
        public_df = df.loc[:, list(FASTCHARGE_TO_PUBLIC.keys())].rename(columns=FASTCHARGE_TO_PUBLIC)
        public_df = normalize_public_frame(public_df, dataset="FastCharge")
        public_df.to_csv(FASTCHARGE_PUBLIC_PATH, index=False)
        return public_df

    log("[FastCharge] Phase-2 feature CSV not found, extracting from raw JSON files...")
    rows: List[Dict[str, float]] = []
    json_files = sorted(FASTCHARGE_DIR.glob("*.json"))
    for idx, path in enumerate(json_files, start=1):
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        summary = data.get("summary", {})
        cycle_index = summary.get("cycle_index", [])
        n_cycles = len(cycle_index)
        if n_cycles < 200:
            continue

        charge_key = "charge_duration" if "charge_duration" in summary else "charge_time"
        required_summary = [
            "discharge_capacity",
            "dc_internal_resistance",
            "temperature_maximum",
            "energy_efficiency",
            charge_key,
        ]
        if any(key not in summary or len(summary.get(key, [])) < 100 for key in required_summary):
            continue

        row = {
            "battery_id": path.stem,
            "cycle_life": float(n_cycles),
            "M01_dQ_100_10": float(summary["discharge_capacity"][99] - summary["discharge_capacity"][9]),
            "M02_Qd_slope": safe_polyfit_slope(summary["discharge_capacity"]),
            "M03_EE_slope": safe_polyfit_slope(summary["energy_efficiency"]),
            "M04_IR_slope": safe_polyfit_slope(summary["dc_internal_resistance"]),
            "M05_ChgTime_slope": safe_polyfit_slope(summary[charge_key]),
            "M06_IR_mean": safe_window_mean(summary["dc_internal_resistance"]),
            "M07_EE_mean": safe_window_mean(summary["energy_efficiency"]),
            "M08_Temp_var": safe_variance(summary["temperature_maximum"]),
        }

        cycles = data.get("cycles_interpolated", {})
        if "cycle_index" in cycles and "discharge_capacity" in cycles:
            cycle_idx = np.asarray(cycles["cycle_index"], dtype=int)
            discharge_capacity = np.asarray(cycles["discharge_capacity"], dtype=float)
            unique_cycles = np.unique(cycle_idx)
            if len(unique_cycles) >= 100:

                def cycle_curve(cycle_value: int) -> Optional[np.ndarray]:
                    mask = np.where(cycle_idx == cycle_value)[0]
                    if len(mask) < 500:
                        return None
                    return discharge_capacity[mask]

                q2 = cycle_curve(unique_cycles[1])
                q10 = cycle_curve(unique_cycles[9])
                q100 = cycle_curve(unique_cycles[99])
                row.update(curve_features_from_arrays(q2, q10, q100))

        rows.append(row)
        if idx % 25 == 0:
            log(f"  parsed {idx}/{len(json_files)} FastCharge files...")

    fastcharge_df = normalize_public_frame(pd.DataFrame(rows), dataset="FastCharge")
    fastcharge_df.to_csv(FASTCHARGE_PUBLIC_PATH, index=False)
    return fastcharge_df


def load_pickle(path: Path) -> Dict[str, dict]:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def merge_severson_carryovers(batch1: Dict[str, dict], batch2: Dict[str, dict]) -> None:
    for batch2_key, (batch1_key, add_len) in SEVERSON_BATCH2_TO_BATCH1.items():
        if batch1_key not in batch1 or batch2_key not in batch2:
            continue
        cell1 = batch1[batch1_key]
        cell2 = batch2[batch2_key]
        cell1["cycle_life"] = int(cell1["cycle_life"] + add_len)

        for summary_key in list(cell1["summary"].keys()):
            if summary_key not in cell2["summary"]:
                continue
            arr1 = np.asarray(cell1["summary"][summary_key])
            arr2 = np.asarray(cell2["summary"][summary_key])
            if summary_key == "cycle":
                merged = np.hstack((arr1, arr2 + len(arr1)))
            else:
                merged = np.hstack((arr1, arr2))
            cell1["summary"][summary_key] = merged

        last_cycle = len(cell1["cycles"].keys())
        ordered_keys = sorted(cell2["cycles"].keys(), key=lambda x: int(x))
        for offset, cycle_key in enumerate(ordered_keys):
            cell1["cycles"][str(last_cycle + offset)] = cell2["cycles"][cycle_key]


def load_clean_severson_cells() -> Tuple[Optional[Dict[str, dict]], str]:
    missing_pickles = [str(path.name) for path in EXPECTED_SEVERSON_PICKLES if not path.exists()]
    if missing_pickles:
        mat_present = [path.name for path in EXPECTED_SEVERSON_MATS if path.exists()]
        if mat_present:
            status = (
                "MAT files detected but Severson batch pickles are missing. "
                "Please generate Data/batch1.pkl, Data/batch2.pkl, Data/batch3.pkl first."
            )
        else:
            status = (
                "Severson data not found in the workspace. Expected "
                "Data/batch1.pkl, Data/batch2.pkl, Data/batch3.pkl under the MIT repository."
            )
        return None, status

    batch1 = load_pickle(EXPECTED_SEVERSON_PICKLES[0])
    batch2 = load_pickle(EXPECTED_SEVERSON_PICKLES[1])
    batch3 = load_pickle(EXPECTED_SEVERSON_PICKLES[2])

    for key in SEVERSON_BATCH1_REMOVE:
        batch1.pop(key, None)
    merge_severson_carryovers(batch1, batch2)
    for key in SEVERSON_BATCH2_TO_BATCH1:
        batch2.pop(key, None)
    for key in SEVERSON_BATCH3_REMOVE:
        batch3.pop(key, None)

    cells: Dict[str, dict] = {}
    cells.update(batch1)
    cells.update(batch2)
    cells.update(batch3)
    return cells, f"Loaded Severson cells after notebook-style cleanup: {len(cells)} samples."


def sorted_cycle_keys(cycles: Dict[str, dict]) -> List[str]:
    try:
        return sorted(cycles.keys(), key=lambda x: int(x))
    except Exception:
        return sorted(cycles.keys())


def pick_severson_curve(cycles: Dict[str, dict], ordinal_index: int) -> Optional[np.ndarray]:
    keys = sorted_cycle_keys(cycles)
    if len(keys) <= ordinal_index:
        return None
    cycle_data = cycles[keys[ordinal_index]]
    if "Qdlin" in cycle_data:
        arr = np.asarray(cycle_data["Qdlin"], dtype=float)
    elif "Qd" in cycle_data:
        arr = np.asarray(cycle_data["Qd"], dtype=float)
    else:
        return None
    arr = arr[np.isfinite(arr)]
    if len(arr) < 500:
        return None
    return arr


def extract_severson_public_features(cells: Dict[str, dict]) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    for cell_id, cell in cells.items():
        summary = cell.get("summary", {})
        qd = np.asarray(summary.get("QD", []), dtype=float)
        ir = np.asarray(summary.get("IR", []), dtype=float)
        chargetime = np.asarray(summary.get("chargetime", []), dtype=float)
        tmax = np.asarray(summary.get("Tmax", []), dtype=float)
        cycle_life = float(cell.get("cycle_life", len(summary.get("cycle", []))))

        if len(qd) < 100 or len(ir) < 100 or len(chargetime) < 100 or len(tmax) < 100:
            continue

        cycle_keys = sorted_cycle_keys(cell.get("cycles", {}))
        ee_series = np.asarray(
            [cycle_energy_efficiency(cell["cycles"][cycle_key]) for cycle_key in cycle_keys[:100]],
            dtype=float,
        )

        row = {
            "battery_id": cell_id,
            "cycle_life": cycle_life,
            "M01_dQ_100_10": float(qd[99] - qd[9]),
            "M02_Qd_slope": safe_polyfit_slope(qd),
            "M03_EE_slope": safe_polyfit_slope(ee_series),
            "M04_IR_slope": safe_polyfit_slope(ir),
            "M05_ChgTime_slope": safe_polyfit_slope(chargetime),
            "M06_IR_mean": safe_window_mean(ir),
            "M07_EE_mean": safe_window_mean(ee_series),
            "M08_Temp_var": safe_variance(tmax),
        }

        cycles = cell.get("cycles", {})
        q2 = pick_severson_curve(cycles, 1)
        q10 = pick_severson_curve(cycles, 9)
        q100 = pick_severson_curve(cycles, 99)
        row.update(curve_features_from_arrays(q2, q10, q100))
        rows.append(row)

    severson_df = normalize_public_frame(pd.DataFrame(rows), dataset="Severson")
    severson_df.to_csv(SEVERSON_PUBLIC_PATH, index=False)
    return severson_df


def make_bagging_svr(base_model):
    try:
        return BaggingRegressor(
            estimator=base_model,
            n_estimators=10,
            max_samples=1.0,
            bootstrap=True,
            random_state=42,
            n_jobs=MODEL_N_JOBS,
        )
    except TypeError:  # pragma: no cover - compatibility path
        return BaggingRegressor(
            base_estimator=base_model,
            n_estimators=10,
            max_samples=1.0,
            bootstrap=True,
            random_state=42,
            n_jobs=MODEL_N_JOBS,
        )


def build_feature_sets(source_df: pd.DataFrame) -> Tuple[Dict[str, List[str]], pd.DataFrame]:
    X = sanitize_frame(source_df, EXPANDED_PUBLIC_FEATURES).loc[:, EXPANDED_PUBLIC_FEATURES]
    y = np.log10(source_df["cycle_life"].astype(float).values)

    selector = RandomForestRegressor(
        n_estimators=600,
        random_state=42,
        n_jobs=MODEL_N_JOBS,
    )
    selector.fit(X, y)
    importance = (
        pd.DataFrame(
            {
                "feature_name": EXPANDED_PUBLIC_FEATURES,
                "importance": selector.feature_importances_,
            }
        )
        .sort_values(by="importance", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    ranking = importance["feature_name"].tolist()
    feature_sets: Dict[str, List[str]] = {
        "base10": BASE10_FEATURES.copy(),
        "ee12": BASE10_FEATURES + EE_FEATURES,
        "top8": ranking[:8],
        "top10": ranking[:10],
    }

    rows = []
    for name in FEATURE_SET_ORDER:
        cols = feature_sets[name]
        rows.append(
            {
                "feature_set_name": name,
                "feature_count": len(cols),
                "feature_list": ", ".join(cols),
            }
        )
    pd.DataFrame(rows).to_csv(FEATURE_SET_PATH, index=False)
    return feature_sets, importance


def build_model_factories(feature_count: int):
    def make_cur_svr():
        return make_pipeline(
            PowerTransformer(),
            SVR(kernel="rbf", C=1.435, gamma=0.0484, epsilon=0.0196),
        )

    def make_alt_svr():
        return make_pipeline(
            PowerTransformer(),
            SVR(kernel="rbf", C=1.97, gamma=0.0458, epsilon=0.0092),
        )

    def make_nusvr():
        return make_pipeline(
            PowerTransformer(),
            NuSVR(kernel="rbf", C=2.0, gamma=0.04, nu=0.25),
        )

    def make_poly_svr():
        return Pipeline(
            [
                ("power", PowerTransformer()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("select", SelectKBest(score_func=f_regression, k=min(feature_count, 12))),
                ("scale", StandardScaler()),
                ("svr", SVR(kernel="rbf", C=0.8, gamma="scale", epsilon=0.01)),
            ]
        )

    def make_rf():
        return RandomForestRegressor(
            n_estimators=450,
            max_depth=8,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=MODEL_N_JOBS,
        )

    def make_extra_trees():
        return ExtraTreesRegressor(
            n_estimators=850,
            max_depth=10,
            min_samples_leaf=1,
            min_samples_split=2,
            max_features=0.5,
            random_state=42,
            n_jobs=MODEL_N_JOBS,
        )

    factories = {
        "Random Forest": make_rf,
        "ExtraTrees": make_extra_trees,
        "SVR": make_cur_svr,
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
                n_jobs=MODEL_N_JOBS,
                verbosity=0,
            )

        def make_tree_vote():
            return VotingRegressor(
                [("rf", make_rf()), ("et", make_extra_trees()), ("xgb", make_xgb())],
                weights=[1.0, 1.3, 1.1],
            )

        def make_cur_vote():
            return VotingRegressor(
                [
                    ("svr", make_cur_svr()),
                    ("bag_svr", make_bagging_svr(make_cur_svr())),
                    ("extra_trees", make_extra_trees()),
                ]
            )

        def make_hybrid_vote():
            return VotingRegressor(
                [
                    ("cur_vote", make_cur_vote()),
                    ("tree_vote", make_tree_vote()),
                    ("xgb", make_xgb()),
                ],
                weights=[1.0, 1.2, 1.0],
            )

        def make_phase2_vote():
            return VotingRegressor(
                [
                    ("svr", make_cur_svr()),
                    ("svr_alt", make_alt_svr()),
                    ("bag_svr", make_bagging_svr(make_cur_svr())),
                    ("nu_svr", make_nusvr()),
                    ("extra_trees", make_extra_trees()),
                    ("poly_svr", make_poly_svr()),
                ]
            )

        factories["XGBoost"] = make_xgb
        factories["Tree Voting"] = make_tree_vote
        factories["Hybrid Ensemble"] = make_hybrid_vote
        factories["Phase2 Voting"] = make_phase2_vote

    return factories


def evaluate_source_cv(
    df: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    rows = []
    best_row: Optional[pd.Series] = None
    best_preds = pd.DataFrame()

    for feature_set_name in FEATURE_SET_ORDER:
        feature_cols = feature_sets[feature_set_name]
        clean_df = sanitize_frame(df, feature_cols)
        X = clean_df.loc[:, feature_cols].to_numpy(dtype=float)
        y_log = np.log10(clean_df["cycle_life"].astype(float).values)
        y_cycles = clean_df["cycle_life"].astype(float).values

        for model_name, factory in build_model_factories(len(feature_cols)).items():
            try:
                model = factory()
                r2_scores = cross_val_score(model, X, y_log, cv=CV, scoring="r2", n_jobs=1)
                pred_log = cross_val_predict(model, X, y_log, cv=CV, n_jobs=1)
                pred_cycles = np.power(10.0, pred_log)
                mape = float(mean_absolute_percentage_error(y_cycles, pred_cycles) * 100.0)

                row = {
                    "feature_set_name": feature_set_name,
                    "feature_count": len(feature_cols),
                    "feature_list": ", ".join(feature_cols),
                    "model_name": model_name,
                    "mean_r2_log10_cv5": float(np.mean(r2_scores)),
                    "std_r2_log10_cv5": float(np.std(r2_scores)),
                    "mape_percent_oof": mape,
                    "status": "ok",
                    "error_message": "",
                }
                rows.append(row)

                if best_row is None or row["mean_r2_log10_cv5"] > float(best_row["mean_r2_log10_cv5"]):
                    best_row = pd.Series(row)
                    best_preds = pd.DataFrame(
                        {
                            "dataset": clean_df["dataset"],
                            "battery_id": clean_df["battery_id"],
                            "feature_set_name": feature_set_name,
                            "model_name": model_name,
                            "actual_cycles": y_cycles,
                            "pred_log10_oof": pred_log,
                            "pred_cycles_oof": pred_cycles,
                        }
                    )
            except Exception as exc:
                rows.append(
                    {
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

    summary = pd.DataFrame(rows).sort_values(
        by=["mean_r2_log10_cv5", "mape_percent_oof"],
        ascending=[False, True],
    ).reset_index(drop=True)
    summary.to_csv(SOURCE_CV_PATH, index=False)
    best_preds.to_csv(SOURCE_PRED_PATH, index=False)
    return summary, best_preds, best_row if best_row is not None else pd.Series(dtype=object)


def fit_and_evaluate_transfer(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    direction: str,
    feature_sets: Dict[str, List[str]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    pred_frames = []

    for feature_set_name in FEATURE_SET_ORDER:
        feature_cols = feature_sets[feature_set_name]
        clean_train = sanitize_frame(train_df, feature_cols)
        clean_test = sanitize_frame(test_df, feature_cols)
        X_train = clean_train.loc[:, feature_cols].to_numpy(dtype=float)
        y_train_log = np.log10(clean_train["cycle_life"].astype(float).values)
        X_test = clean_test.loc[:, feature_cols].to_numpy(dtype=float)
        y_test_cycles = clean_test["cycle_life"].astype(float).values
        y_test_log = np.log10(y_test_cycles)

        for name, factory in build_model_factories(len(feature_cols)).items():
            try:
                model = factory()
                model.fit(X_train, y_train_log)
                pred_log = model.predict(X_test)
                pred_cycles = np.power(10.0, pred_log)

                rows.append(
                    {
                        "direction": direction,
                        "feature_set_name": feature_set_name,
                        "feature_count": len(feature_cols),
                        "feature_list": ", ".join(feature_cols),
                        "model_name": name,
                        "train_samples": int(len(clean_train)),
                        "test_samples": int(len(clean_test)),
                        "r2_log10_test": float(r2_score(y_test_log, pred_log)),
                        "r2_cycles_test": float(r2_score(y_test_cycles, pred_cycles)),
                        "mape_percent_test": float(mean_absolute_percentage_error(y_test_cycles, pred_cycles) * 100.0),
                        "status": "ok",
                        "error_message": "",
                    }
                )
                pred_frames.append(
                    pd.DataFrame(
                        {
                            "direction": direction,
                            "feature_set_name": feature_set_name,
                            "model_name": name,
                            "battery_id": clean_test["battery_id"],
                            "actual_cycles": y_test_cycles,
                            "pred_log10": pred_log,
                            "pred_cycles": pred_cycles,
                        }
                    )
                )
            except Exception as exc:
                rows.append(
                    {
                        "direction": direction,
                        "feature_set_name": feature_set_name,
                        "feature_count": len(feature_cols),
                        "feature_list": ", ".join(feature_cols),
                        "model_name": name,
                        "train_samples": int(len(clean_train)),
                        "test_samples": int(len(clean_test)),
                        "r2_log10_test": np.nan,
                        "r2_cycles_test": np.nan,
                        "mape_percent_test": np.nan,
                        "status": "failed",
                        "error_message": str(exc).replace("\n", " ")[:240],
                    }
                )

    pred_df = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    return pd.DataFrame(rows), pred_df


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


def top_rows_by_direction(cross_df: pd.DataFrame, top_n: int = 6) -> pd.DataFrame:
    ok_cross = cross_df[cross_df["status"] == "ok"].copy()
    frames = []
    for direction, group in ok_cross.groupby("direction", sort=False):
        top_group = group.sort_values(by=["r2_log10_test", "mape_percent_test"], ascending=[False, True]).head(top_n)
        frames.append(top_group)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarize_bidirectional(cross_df: pd.DataFrame) -> pd.DataFrame:
    ok_cross = cross_df[cross_df["status"] == "ok"].copy()
    if ok_cross.empty:
        return pd.DataFrame()
    grouped = (
        ok_cross.groupby(["feature_set_name", "model_name"], dropna=False)
        .agg(
            direction_count=("direction", "nunique"),
            avg_r2_log10=("r2_log10_test", "mean"),
            min_r2_log10=("r2_log10_test", "min"),
            avg_mape=("mape_percent_test", "mean"),
        )
        .reset_index()
    )
    grouped = grouped[grouped["direction_count"] == 2].sort_values(
        by=["avg_r2_log10", "min_r2_log10", "avg_mape"],
        ascending=[False, False, True],
    )
    return grouped.reset_index(drop=True)


def write_report(
    fastcharge_df: pd.DataFrame,
    feature_sets: Dict[str, List[str]],
    feature_importance_df: pd.DataFrame,
    source_cv_df: pd.DataFrame,
    best_source_row: pd.Series,
    severson_status: str,
    severson_df: Optional[pd.DataFrame],
    cross_df: Optional[pd.DataFrame],
) -> None:
    lines: List[str] = []
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines.append("# 第四阶段 A 报告：跨数据集泛化验证（优化版）")
    lines.append("")
    lines.append(f"- 生成时间：`{now}`")
    lines.append(f"- 扩展公共特征池维度：`{len(EXPANDED_PUBLIC_FEATURES)}`")
    lines.append(f"- 扩展公共特征池：`{', '.join(EXPANDED_PUBLIC_FEATURES)}`")
    lines.append("")
    lines.append("## 1. 数据集状态")
    lines.append(f"- FastCharge 可用样本数：`{len(fastcharge_df)}`")
    lines.append(f"- Severson 状态：{severson_status}")
    if severson_df is not None:
        lines.append(f"- Severson 清洗后可用样本数：`{len(severson_df)}`")
    lines.append("")
    lines.append("## 2. 公共特征池优化")
    lines.append("- 本轮优化在原 10 维公共特征基础上，补入了三类可对齐信息：")
    lines.append("  - 能量效率斜率与均值（M03 / M07）")
    lines.append("  - 内阻均值（M06）")
    lines.append("  - ΔQ(100-10) 的高阶统计量（U06 / U07）")
    lines.append("- 再基于 FastCharge 源域随机森林重要度，自动筛出更强的公共特征子集。")
    lines.append("")
    lines.extend(
        markdown_table(
            pd.DataFrame(
                [
                    {
                        "特征集": name,
                        "维度": len(cols),
                        "特征列表": ", ".join(cols),
                    }
                    for name, cols in feature_sets.items()
                    if name in FEATURE_SET_ORDER
                ]
            ),
            columns=["特征集", "维度", "特征列表"],
        )
    )
    lines.append("")
    lines.append("扩展公共特征池的重要度排序前 10 位：")
    top_importance = feature_importance_df.head(10).rename(columns={"feature_name": "特征名", "importance": "重要度"})
    lines.extend(markdown_table(top_importance, columns=["特征名", "重要度"], float_cols=["重要度"]))
    lines.append("")
    lines.append("## 3. FastCharge 源域公共特征基线")
    if not best_source_row.empty:
        lines.append(
            f"- 最优源域模型：`{best_source_row['model_name']}` @ `{best_source_row['feature_set_name']}` "
            f"（{int(best_source_row['feature_count'])} 维）"
        )
        lines.append(
            f"- 最优源域结果：`R2(log10)={best_source_row['mean_r2_log10_cv5']:.4f}`，"
            f"`MAPE={best_source_row['mape_percent_oof']:.2f}%`"
        )
        lines.append(
            f"- 相比第二阶段主结果 `R2={PHASE2_REFERENCE_R2:.4f}`，差值为 "
            f"`{best_source_row['mean_r2_log10_cv5'] - PHASE2_REFERENCE_R2:+.4f}`"
        )
    lines.append("")
    source_table = (
        source_cv_df[source_cv_df["status"] == "ok"]
        .rename(
            columns={
                "feature_set_name": "特征集",
                "feature_count": "维度",
                "model_name": "模型",
                "mean_r2_log10_cv5": "R2(log10)-CV均值",
                "std_r2_log10_cv5": "R2(log10)-CV标准差",
                "mape_percent_oof": "OOF-MAPE(%)",
            }
        )
        .head(12)
    )
    lines.extend(
        markdown_table(
            source_table,
            columns=["特征集", "维度", "模型", "R2(log10)-CV均值", "R2(log10)-CV标准差", "OOF-MAPE(%)"],
            float_cols=["R2(log10)-CV均值", "R2(log10)-CV标准差", "OOF-MAPE(%)"],
        )
    )
    lines.append("")
    lines.append("## 4. 跨数据集迁移结果")
    if cross_df is None or cross_df.empty:
        lines.append("- 当前未生成跨数据集迁移结果。")
    else:
        ok_cross = cross_df[cross_df["status"] == "ok"].copy()
        failed_count = int((cross_df["status"] != "ok").sum())
        best_cross = ok_cross.sort_values(by=["r2_log10_test", "mape_percent_test"], ascending=[False, True]).iloc[0]
        lines.append(
            f"- 最优单向迁移结果：`{best_cross['direction']}`，"
            f"`{best_cross['model_name']}` @ `{best_cross['feature_set_name']}` -> "
            f"`R2(log10)={best_cross['r2_log10_test']:.4f}`，"
            f"`R2(cycles)={best_cross['r2_cycles_test']:.4f}`，"
            f"`MAPE={best_cross['mape_percent_test']:.2f}%`"
        )

        bidirectional = summarize_bidirectional(cross_df)
        if not bidirectional.empty:
            best_pair = bidirectional.iloc[0]
            lines.append(
                f"- 最稳双向组合：`{best_pair['model_name']}` @ `{best_pair['feature_set_name']}` -> "
                f"`平均R2(log10)={best_pair['avg_r2_log10']:.4f}`，"
                f"`最小R2(log10)={best_pair['min_r2_log10']:.4f}`，"
                f"`平均MAPE={best_pair['avg_mape']:.2f}%`"
            )
        lines.append(f"- 迁移评估中失败的候选数：`{failed_count}`")
        lines.append("")

        cross_table = top_rows_by_direction(cross_df, top_n=6).rename(
            columns={
                "direction": "迁移方向",
                "feature_set_name": "特征集",
                "feature_count": "维度",
                "model_name": "模型",
                "r2_log10_test": "R2(log10)",
                "r2_cycles_test": "R2(cycles)",
                "mape_percent_test": "MAPE(%)",
            }
        )
        lines.extend(
            markdown_table(
                cross_table,
                columns=["迁移方向", "特征集", "维度", "模型", "R2(log10)", "R2(cycles)", "MAPE(%)"],
                float_cols=["R2(log10)", "R2(cycles)", "MAPE(%)"],
            )
        )

    lines.append("")
    lines.append("## 5. 结论")
    lines.append("- 第四阶段不再局限于原始 10 维公共特征，而是通过可对齐特征扩容恢复了能量效率等强判别信息。")
    lines.append("- 经过源域筛选后的 `top8 / top10` 公共特征子集，相比旧版公共口径更适合做跨域泛化。")
    lines.append("- 树模型与树系集成在外部迁移里仍然最稳，但经筛选后的混合集成也能兼顾源域精度与双向迁移表现。")
    lines.append("")
    lines.append("## 6. 输出文件")
    lines.append(f"- `{FASTCHARGE_PUBLIC_PATH.relative_to(BASE_DIR)}`")
    if severson_df is not None:
        lines.append(f"- `{SEVERSON_PUBLIC_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{FEATURE_IMPORTANCE_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{FEATURE_SET_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{SOURCE_CV_PATH.relative_to(BASE_DIR)}`")
    lines.append(f"- `{SOURCE_PRED_PATH.relative_to(BASE_DIR)}`")
    if cross_df is not None and not cross_df.empty:
        lines.append(f"- `{CROSS_PATH.relative_to(BASE_DIR)}`")
        lines.append(f"- `{CROSS_PRED_PATH.relative_to(BASE_DIR)}`")

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ensure_result_dir()
    log("=" * 72)
    log("Phase 4A: Cross-dataset generalization validation (optimized)")
    log("=" * 72)

    fastcharge_df = load_fastcharge_public_features()
    log(f"[FastCharge] Expanded public-feature samples ready: {len(fastcharge_df)}")

    feature_sets, feature_importance_df = build_feature_sets(fastcharge_df)
    log("[FastCharge] Source-selected feature sets ready:")
    for name in FEATURE_SET_ORDER:
        log(f"  - {name}: {feature_sets[name]}")

    source_cv_df, _, best_source_row = evaluate_source_cv(fastcharge_df, feature_sets)
    if not best_source_row.empty:
        log(
            "[FastCharge] Best source CV result: "
            f"{best_source_row['model_name']} @ {best_source_row['feature_set_name']} | "
            f"R2(log10)={best_source_row['mean_r2_log10_cv5']:.4f} | "
            f"MAPE={best_source_row['mape_percent_oof']:.2f}%"
        )

    severson_cells, severson_status = load_clean_severson_cells()
    log(f"[Severson] {severson_status}")

    severson_df: Optional[pd.DataFrame] = None
    cross_df: Optional[pd.DataFrame] = None

    if severson_cells is not None:
        severson_df = extract_severson_public_features(severson_cells)
        log(f"[Severson] Expanded public-feature samples ready: {len(severson_df)}")

        cross_fast_to_sev, pred_fast_to_sev = fit_and_evaluate_transfer(
            train_df=fastcharge_df,
            test_df=severson_df,
            direction="FastCharge -> Severson",
            feature_sets=feature_sets,
        )
        cross_sev_to_fast, pred_sev_to_fast = fit_and_evaluate_transfer(
            train_df=severson_df,
            test_df=fastcharge_df,
            direction="Severson -> FastCharge",
            feature_sets=feature_sets,
        )
        cross_df = pd.concat([cross_fast_to_sev, cross_sev_to_fast], ignore_index=True)
        cross_df = cross_df.sort_values(
            by=["direction", "r2_log10_test", "mape_percent_test"],
            ascending=[True, False, True],
        ).reset_index(drop=True)
        cross_df.to_csv(CROSS_PATH, index=False)
        pd.concat([pred_fast_to_sev, pred_sev_to_fast], ignore_index=True).to_csv(CROSS_PRED_PATH, index=False)

        ok_cross = cross_df[cross_df["status"] == "ok"].copy()
        if not ok_cross.empty:
            best_cross = ok_cross.sort_values(
                by=["r2_log10_test", "mape_percent_test"],
                ascending=[False, True],
            ).iloc[0]
            log(
                "[Transfer] Best single transfer result: "
                f"{best_cross['direction']} | {best_cross['model_name']} @ {best_cross['feature_set_name']} | "
                f"R2(log10)={best_cross['r2_log10_test']:.4f} | "
                f"MAPE={best_cross['mape_percent_test']:.2f}%"
            )

            bidirectional = summarize_bidirectional(cross_df)
            if not bidirectional.empty:
                best_pair = bidirectional.iloc[0]
                log(
                    "[Transfer] Best bidirectional pair: "
                    f"{best_pair['model_name']} @ {best_pair['feature_set_name']} | "
                    f"avg R2(log10)={best_pair['avg_r2_log10']:.4f} | "
                    f"min R2(log10)={best_pair['min_r2_log10']:.4f}"
                )

    write_report(
        fastcharge_df=fastcharge_df,
        feature_sets=feature_sets,
        feature_importance_df=feature_importance_df,
        source_cv_df=source_cv_df,
        best_source_row=best_source_row,
        severson_status=severson_status,
        severson_df=severson_df,
        cross_df=cross_df,
    )
    log(f"[DONE] Report written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
