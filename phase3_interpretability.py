"""
phase3_interpretability.py
===========================
第三阶段 · 模块一：深度可解释性分析

功能：
  1. 加载 Phase 2 最优特征矩阵 (features_fusion_phase2.csv)
  2. 重建最优模型 (Voting Ensemble / Bagging SVR)
  3. 全局 SHAP：summary_plot (蜂群图) + bar_plot (均值贡献排名)
  4. 局部 SHAP：waterfall_plot (长/短寿命各 1 例)
  5. 特征依赖图：dependence_plot (前 2 名特征)
  6. 输出 300 DPI PNG + PDF 双格式图表到 results_phase3/figures/
"""

import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, VotingRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVR, NuSVR

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

# ── 路径配置 ─────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent
FEAT_CSV   = BASE_DIR / "results_phase2" / "features_fusion_phase2.csv"
FIG_DIR    = BASE_DIR / "results_phase3" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 与 Phase 2 保持一致的交叉验证设置
CV = KFold(n_splits=5, shuffle=True, random_state=42)

# Phase 2 确定的最优 8 维特征子集
BEST_FEATURES = [
    "M01_dQ_100_10",
    "M03_EE_slope",
    "M07_EE_mean",
    "U01_dq_var_100_2",
    "U02_dq_min_100_2",
    "U03_dq_skew",
    "U04_dq_var_100_10",
    "U05_dq_min_100_10",
]

# 特征物理含义映射（用于图表标注）
FEATURE_LABELS = {
    "M01_dQ_100_10": "ΔQ₁₀₀₋₁₀ (放电容量退化量)",
    "M03_EE_slope":  "EE_slope (能量效率退化斜率)",
    "M07_EE_mean":   "EE_mean (前期平均能量效率)",
    "U01_dq_var_100_2":  "ΔQ-Var₁₀₀₋₂ (方差·早期)",
    "U02_dq_min_100_2":  "ΔQ-Min₁₀₀₋₂ (最小值·早期)",
    "U03_dq_skew":       "ΔQ-Skew (曲线偏度)",
    "U04_dq_var_100_10": "ΔQ-Var₁₀₀₋₁₀ (方差·中期)",
    "U05_dq_min_100_10": "ΔQ-Min₁₀₀₋₁₀ (最小值·中期)",
}


def log(msg: str) -> None:
    print(msg, flush=True)


def save_fig(name: str, dpi: int = 300) -> None:
    """保存为 PNG 和 PDF 双格式"""
    for ext in ("png", "pdf"):
        path = FIG_DIR / f"{name}.{ext}"
        plt.savefig(path, dpi=dpi, bbox_inches="tight")
    log(f"  ✓ 已保存: {name}.png / .pdf")


# ── Step 1：数据加载 ──────────────────────────────────────────────────────────
def load_data():
    log("[STEP 1] 加载特征矩阵 ...")
    df = pd.read_csv(FEAT_CSV)
    # 保证特征列存在（缺失则从全集中选取可用列）
    available = [f for f in BEST_FEATURES if f in df.columns]
    missing   = [f for f in BEST_FEATURES if f not in df.columns]
    if missing:
        log(f"  ⚠ 以下特征在 CSV 中缺失，跳过: {missing}")

    X = df[available].copy()
    y_log = np.log10(df["cycle_life"].values.astype(float))
    y_raw = df["cycle_life"].values.astype(float)
    log(f"  样本数: {len(X)}, 特征数: {len(available)}")
    return X, y_log, y_raw, available


# ── Step 2：重建最优模型 ───────────────────────────────────────────────────────
def build_voting_ensemble():
    def make_svr():
        return make_pipeline(
            PowerTransformer(),
            SVR(kernel="rbf", C=1.435, gamma=0.0484, epsilon=0.0196),
        )
    def make_svr_alt():
        return make_pipeline(
            PowerTransformer(),
            SVR(kernel="rbf", C=1.97, gamma=0.0458, epsilon=0.0092),
        )
    def make_bagging_svr():
        return BaggingRegressor(
            base_estimator=make_svr(), n_estimators=10,
            max_samples=1.0, bootstrap=True, random_state=42, n_jobs=-1,
        )
    def make_nusvr():
        return make_pipeline(
            PowerTransformer(),
            NuSVR(kernel="rbf", C=2.0, gamma=0.04, nu=0.25),
        )
    def make_extra_trees():
        return ExtraTreesRegressor(
            n_estimators=850, max_depth=10, min_samples_split=2,
            min_samples_leaf=1, max_features=0.5, random_state=42, n_jobs=1,
        )
    return VotingRegressor([
        ("svr",        make_svr()),
        ("svr_alt",    make_svr_alt()),
        ("bag_svr",    make_bagging_svr()),
        ("nu_svr",     make_nusvr()),
        ("extra_trees",make_extra_trees()),
    ], n_jobs=1)


# ── Step 3：获取 SHAP 解释器 ──────────────────────────────────────────────────
def get_shap_values(model, X: pd.DataFrame):
    """使用 KernelExplainer（通用，支持 Voting Ensemble 等复合模型）"""
    log("  计算 SHAP 值（KernelExplainer，约需 3-8 分钟）...")
    background = shap.kmeans(X.values, k=min(15, len(X)))
    def predict_fn(arr):
        return model.predict(pd.DataFrame(arr, columns=X.columns))
    explainer  = shap.KernelExplainer(predict_fn, background)
    shap_vals  = explainer.shap_values(X.values, nsamples=150)
    return explainer, shap_vals


# ── 图表生成函数 ───────────────────────────────────────────────────────────────
def plot_global_summary(shap_vals, X, feature_labels):
    log("[FIG-2a] SHAP 蜂群图 (全局重要性分布) ...")
    # 将列名替换为中文物理标注
    X_labeled = X.rename(columns=feature_labels)
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_labeled, show=False, plot_size=None)
    plt.title("SHAP Summary Plot — Feature Impact on log₁₀(Cycle Life)", fontsize=13, pad=12)
    save_fig("fig2a_shap_summary_beeswarm")
    plt.close()


def plot_global_bar(shap_vals, X, feature_labels):
    log("[FIG-2b] SHAP 柱状重要性图 ...")
    X_labeled = X.rename(columns=feature_labels)
    plt.figure(figsize=(9, 5))
    shap.summary_plot(shap_vals, X_labeled, plot_type="bar", show=False, plot_size=None)
    plt.title("Mean |SHAP Value| — Feature Importance Ranking", fontsize=13, pad=12)
    save_fig("fig2b_shap_bar")
    plt.close()


def plot_waterfall(explainer, shap_vals, X, y_raw, feature_labels):
    log("[FIG-6] SHAP waterfall 图（长/短寿命典型样本）...")
    # 选出最长寿命和最短寿命各 1 例
    idx_long  = int(np.argmax(y_raw))
    idx_short = int(np.argmin(y_raw))

    for label, idx in [("long_life", idx_long), ("short_life", idx_short)]:
        sv = shap_vals[idx]
        base_val = explainer.expected_value
        # 构建 shap.Explanation 对象（shap >= 0.40）
        exp = shap.Explanation(
            values      = sv,
            base_values = base_val,
            data        = X.values[idx],
            feature_names=[feature_labels.get(f, f) for f in X.columns],
        )
        plt.figure(figsize=(9, 5))
        shap.plots.waterfall(exp, show=False, max_display=8)
        tag = "长寿命" if label == "long_life" else "短寿命"
        plt.title(f"SHAP Waterfall — {tag}典型电池 (寿命={int(y_raw[idx])} 圈)", fontsize=12, pad=10)
        save_fig(f"fig6_{label}_waterfall")
        plt.close()


def plot_dependence(shap_vals, X, feature_labels):
    log("[FIG-7] SHAP 特征依赖图（前 2 名特征）...")
    mean_abs = np.abs(shap_vals).mean(axis=0)
    top2_idx = np.argsort(mean_abs)[::-1][:2]
    top2_features = [X.columns[i] for i in top2_idx]

    for rank, feat in enumerate(top2_features, start=1):
        feat_idx = list(X.columns).index(feat)
        # 找交互特征（相关性最高的其他特征）
        interact_feat = "auto"
        plt.figure(figsize=(8, 5))
        shap.dependence_plot(
            feat_idx, shap_vals, X.values,
            feature_names=X.columns.tolist(),
            interaction_index=interact_feat,
            show=False, ax=plt.gca(),
        )
        label = feature_labels.get(feat, feat)
        plt.title(f"SHAP Dependence — {label}", fontsize=12, pad=10)
        safe_name = feat.replace("*", "x")
        save_fig(f"fig7_dependence_rank{rank}_{safe_name}")
        plt.close()


def plot_phase_comparison():
    """Fig-1：Phase 1 vs Phase 2 性能对比柱状图"""
    log("[FIG-1] Phase 1 vs Phase 2 性能对比 ...")
    models_p1 = ["Random Forest\n(4-dim)"]
    r2_p1     = [0.7164]

    models_p2 = [
        "Random Forest\n(8-dim)", "ExtraTrees\n(8-dim)",
        "XGBoost\n(8-dim)", "SVR\n(8-dim)",
        "Bagging SVR\n(8-dim)", "Voting\nEnsemble\n(8-dim)",
    ]
    r2_p2 = [0.8115, 0.8350, 0.8072, 0.8509, 0.8531, 0.8589]

    fig, ax = plt.subplots(figsize=(12, 6))
    colors_p1 = ["#90A4AE"]
    colors_p2 = ["#42A5F5", "#26C6DA", "#66BB6A", "#FFA726", "#EF5350", "#AB47BC"]

    x_p1 = [0]
    x_p2 = [i + 2 for i in range(len(models_p2))]

    bars1 = ax.bar(x_p1, r2_p1, color=colors_p1, width=0.7, label="Phase 1", zorder=3)
    bars2 = ax.bar(x_p2, r2_p2, color=colors_p2, width=0.7, zorder=3)
    # 数值标注
    for bar in list(bars1) + list(bars2):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{bar.get_height():.4f}", ha="center", va="bottom", fontsize=9)

    ax.axhline(0.80, color="red",    linestyle="--", lw=1.2, label="Target R²=0.80")
    ax.axhline(0.85, color="orange", linestyle=":",  lw=1.2, label="Target R²=0.85")

    tick_labels = models_p1 + [""] + models_p2
    tick_pos    = x_p1 + [1] + x_p2
    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, fontsize=9)
    ax.set_ylim(0.60, 0.95)
    ax.set_ylabel("Cross-Validated R² (Shuffle 5-Fold)", fontsize=11)
    ax.set_title("Phase 1 vs Phase 2 — Model Performance Comparison", fontsize=13, pad=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.4, zorder=0)
    fig.tight_layout()
    save_fig("fig1_phase_comparison")
    plt.close()


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main():
    log("=" * 65)
    log("第三阶段 · 模块一：深度 SHAP 可解释性分析")
    log("=" * 65)

    # ① 数据
    X, y_log, y_raw, available_features = load_data()

    # ② 构建完整标签映射（仅保留实际存在的特征）
    feature_labels = {k: v for k, v in FEATURE_LABELS.items() if k in available_features}

    # ③ 先生成不需要 SHAP 的对比图
    plot_phase_comparison()

    # ④ 拟合最优模型（全数据集）
    log("\n[STEP 2] 构建并拟合 Voting Ensemble ...")
    model = build_voting_ensemble()
    model.fit(X, y_log)
    log("  ✓ 模型拟合完成")

    # ⑤ 计算 SHAP
    log("\n[STEP 3] SHAP 分析 ...")
    explainer, shap_vals = get_shap_values(model, X)

    # ⑥ 生成全局图表
    plot_global_summary(shap_vals, X, feature_labels)
    plot_global_bar(shap_vals, X, feature_labels)

    # ⑦ 局部解释（waterfall）
    plot_waterfall(explainer, shap_vals, X, y_raw, feature_labels)

    # ⑧ 特征依赖图
    plot_dependence(shap_vals, X, feature_labels)

    log("\n" + "=" * 65)
    log(f"[DONE] 所有图表已保存至: {FIG_DIR}")
    log("=" * 65)


if __name__ == "__main__":
    main()
