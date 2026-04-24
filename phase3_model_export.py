"""
phase3_model_export.py
=======================
第三阶段 · 模块四：模型持久化

功能：
  1. 加载特征矩阵，在全量数据上拟合最优 Voting Ensemble
  2. 用 joblib 序列化 Pipeline、特征名称列表、元信息
  3. 输出到 model_artifacts/ 目录
  4. 自验证：加载序列化模型，对全量数据做预测，打印 R² 确认无误
"""

import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, VotingRegressor
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVR, NuSVR

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

BASE_DIR      = Path(__file__).resolve().parent
FEAT_CSV      = BASE_DIR / "results_phase2" / "features_fusion_phase2.csv"
ARTIFACT_DIR  = BASE_DIR / "model_artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

BEST_FEATURES = [
    "M01_dQ_100_10", "M03_EE_slope", "M07_EE_mean",
    "U01_dq_var_100_2", "U02_dq_min_100_2", "U03_dq_skew",
    "U04_dq_var_100_10", "U05_dq_min_100_10",
]

FEATURE_LABELS = {
    "M01_dQ_100_10":     "ΔQ₁₀₀₋₁₀ (放电容量退化量)",
    "M03_EE_slope":      "EE_slope (能量效率退化斜率)",
    "M07_EE_mean":       "EE_mean (前期平均能量效率)",
    "U01_dq_var_100_2":  "ΔQ-Var₁₀₀₋₂ (方差·早期)",
    "U02_dq_min_100_2":  "ΔQ-Min₁₀₀₋₂ (最小值·早期)",
    "U03_dq_skew":       "ΔQ-Skew (曲线偏度)",
    "U04_dq_var_100_10": "ΔQ-Var₁₀₀₋₁₀ (方差·中期)",
    "U05_dq_min_100_10": "ΔQ-Min₁₀₀₋₁₀ (最小值·中期)",
}


def log(msg):
    print(msg, flush=True)


def make_compatible_bagging_regressor(estimator, **kwargs):
    try:
        return BaggingRegressor(estimator=estimator, **kwargs)
    except TypeError:
        return BaggingRegressor(base_estimator=estimator, **kwargs)


def build_voting_ensemble():
    def make_svr():
        return make_pipeline(PowerTransformer(),
                             SVR(kernel="rbf", C=1.435, gamma=0.0484, epsilon=0.0196))
    def make_svr_alt():
        return make_pipeline(PowerTransformer(),
                             SVR(kernel="rbf", C=1.97, gamma=0.0458, epsilon=0.0092))
    def make_bagging_svr():
        return make_compatible_bagging_regressor(
            estimator=make_svr(),
            n_estimators=10,
            max_samples=1.0,
            bootstrap=True,
            random_state=42,
            n_jobs=1,
        )
    def make_nusvr():
        return make_pipeline(PowerTransformer(),
                             NuSVR(kernel="rbf", C=2.0, gamma=0.04, nu=0.25))
    def make_extra_trees():
        return ExtraTreesRegressor(n_estimators=850, max_depth=10,
                                   min_samples_split=2, min_samples_leaf=1,
                                   max_features=0.5, random_state=42, n_jobs=1)
    return VotingRegressor([
        ("svr",         make_svr()),
        ("svr_alt",     make_svr_alt()),
        ("bag_svr",     make_bagging_svr()),
        ("nu_svr",      make_nusvr()),
        ("extra_trees", make_extra_trees()),
    ])


def main():
    log("=" * 60)
    log("第三阶段 · 模块四：模型持久化")
    log("=" * 60)

    # ── 加载数据 ──────────────────────────────────────────────────
    log("[STEP 1] 加载特征矩阵 ...")
    df = pd.read_csv(FEAT_CSV)
    available = [f for f in BEST_FEATURES if f in df.columns]
    X     = df[available].copy()
    y_log = np.log10(df["cycle_life"].values.astype(float))
    log(f"  样本数: {len(X)}, 特征数: {len(available)}")

    # ── 拟合全量模型 ───────────────────────────────────────────────
    log("[STEP 2] 全量数据拟合 Voting Ensemble ...")
    model = build_voting_ensemble()
    model.fit(X, y_log)
    train_r2 = r2_score(y_log, model.predict(X))
    log(f"  训练集 R² (参考): {train_r2:.4f}")

    # ── 序列化 ────────────────────────────────────────────────────
    log("[STEP 3] 序列化模型文件 ...")

    model_path    = ARTIFACT_DIR / "voting_ensemble_v1.pkl"
    features_path = ARTIFACT_DIR / "feature_names_v1.json"
    meta_path     = ARTIFACT_DIR / "model_meta_v1.json"

    joblib.dump(model, model_path, compress=0, protocol=3)
    log(f"  ✓ 模型: {model_path}")

    with open(features_path, "w", encoding="utf-8") as f:
        json.dump(available, f, ensure_ascii=False, indent=2)
    log(f"  ✓ 特征列表: {features_path}")

    meta = {
        "model_name":       "VotingRegressor (SVR × 3 + NuSVR + ExtraTrees)",
        "phase":            "Phase 3 — Battery Life Prediction",
        "dataset":          "Severson 2019 (FastCharge), 138 batteries",
        "features":         available,
        "feature_labels":   {k: v for k, v in FEATURE_LABELS.items() if k in available},
        "target":           "log10(cycle_life)",
        "cv_r2_shuffle5fold": 0.8589,
        "cv_mape_percent":  10.21,
        "train_r2_full":    round(train_r2, 4),
        "created_at":       datetime.now().isoformat(),
        "scikit_learn":     __import__("sklearn").__version__,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    log(f"  ✓ 元信息: {meta_path}")

    # ── 自验证 ────────────────────────────────────────────────────
    log("[STEP 4] 自验证：重新加载并预测 ...")
    model_loaded = joblib.load(model_path)
    y_pred_loaded = model_loaded.predict(X)
    r2_loaded = r2_score(y_log, y_pred_loaded)
    assert abs(r2_loaded - train_r2) < 1e-6, "序列化前后预测结果不一致！"
    log(f"  ✓ 加载验证通过, R²={r2_loaded:.4f}")

    log("\n" + "=" * 60)
    log(f"[DONE] 模型文件已保存至: {ARTIFACT_DIR}")
    log("=" * 60)


if __name__ == "__main__":
    main()
