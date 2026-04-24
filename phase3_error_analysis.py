"""
phase3_error_analysis.py
=========================
第三阶段 · 模块二：残差与误差诊断

功能：
  1. 加载特征矩阵，重建最优模型，via cross_val_predict 获取 OOF 预测值
  2. Fig-3：预测值 vs 真实值散点图（含 ±10% 误差带 + 1:1 对角线）
  3. Fig-5：残差分布直方图（正态检验 p 值标注）
  4. 分位数误差统计表（低/中/高寿命区 MAPE）→ CSV 导出
  5. 标记预测偏差 > 15% 的异常样本，打印共同特征摘要
  6. 输出 results_phase3/figures/ 和 results_phase3/error_table.csv
"""

import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import BaggingRegressor, ExtraTreesRegressor, VotingRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer
from sklearn.svm import SVR, NuSVR

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

# ── 路径 ──────────────────────────────────────────────────────────────────────
BASE_DIR  = Path(__file__).resolve().parent
FEAT_CSV  = BASE_DIR / "results_phase2" / "features_fusion_phase2.csv"
OUT_DIR   = BASE_DIR / "results_phase3"
FIG_DIR   = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CV = KFold(n_splits=5, shuffle=True, random_state=42)

BEST_FEATURES = [
    "M01_dQ_100_10", "M03_EE_slope", "M07_EE_mean",
    "U01_dq_var_100_2", "U02_dq_min_100_2", "U03_dq_skew",
    "U04_dq_var_100_10", "U05_dq_min_100_10",
]


def log(msg):
    print(msg, flush=True)


def save_fig(name, dpi=300):
    for ext in ("png", "pdf"):
        plt.savefig(FIG_DIR / f"{name}.{ext}", dpi=dpi, bbox_inches="tight")
    log(f"  ✓ {name}.png / .pdf")


# ── 模型重建（与 phase3_interpretability.py 保持一致）────────────────────────
def build_voting_ensemble():
    def make_svr():
        return make_pipeline(PowerTransformer(),
                             SVR(kernel="rbf", C=1.435, gamma=0.0484, epsilon=0.0196))
    def make_svr_alt():
        return make_pipeline(PowerTransformer(),
                             SVR(kernel="rbf", C=1.97, gamma=0.0458, epsilon=0.0092))
    def make_bagging_svr():
        return BaggingRegressor(base_estimator=make_svr(), n_estimators=10,
                                max_samples=1.0, bootstrap=True,
                                random_state=42, n_jobs=1)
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
    ], n_jobs=1)


# ── Step 1：数据 + OOF 预测 ───────────────────────────────────────────────────
def load_and_predict():
    log("[STEP 1] 加载数据 & 交叉验证预测 ...")
    df = pd.read_csv(FEAT_CSV)
    available = [f for f in BEST_FEATURES if f in df.columns]
    X     = df[available].copy()
    y_log = np.log10(df["cycle_life"].values.astype(float))
    y_raw = df["cycle_life"].values.astype(float)

    model = build_voting_ensemble()
    log("  运行 cross_val_predict（5-Fold）...")
    y_pred_log = cross_val_predict(model, X, y_log, cv=CV, n_jobs=1)

    y_pred_raw = np.power(10, y_pred_log)
    residuals  = y_raw - y_pred_raw          # 真实 - 预测（原始单位）
    ape        = np.abs((y_raw - y_pred_raw) / y_raw) * 100   # 绝对百分比误差

    r2   = r2_score(y_log, y_pred_log)
    mape = mean_absolute_percentage_error(y_raw, y_pred_raw) * 100
    log(f"  OOF R² = {r2:.4f} | MAPE = {mape:.2f}%")

    return X, y_raw, y_pred_raw, residuals, ape, r2, mape, df


# ── Fig-3：预测 vs 真实散点图 ─────────────────────────────────────────────────
def plot_scatter(y_raw, y_pred_raw, r2, mape):
    log("[FIG-3] 预测值 vs 真实值散点图 ...")
    fig, ax = plt.subplots(figsize=(8, 8))

    lo = min(y_raw.min(), y_pred_raw.min()) * 0.93
    hi = max(y_raw.max(), y_pred_raw.max()) * 1.05
    diag = np.linspace(lo, hi, 200)

    # ±10% 误差带
    ax.fill_between(diag, diag * 0.90, diag * 1.10,
                    alpha=0.12, color="#1565C0", label="±10% Error Band")
    ax.plot(diag, diag,        color="#E53935", lw=1.8, ls="--", label="Perfect Fit (1:1)")
    ax.plot(diag, diag * 1.10, color="#1565C0", lw=0.8, ls=":")
    ax.plot(diag, diag * 0.90, color="#1565C0", lw=0.8, ls=":")

    scatter = ax.scatter(y_raw, y_pred_raw, c="#1E88E5", alpha=0.65,
                         edgecolors="white", linewidths=0.4, s=60, zorder=5)

    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Actual Cycle Life (cycles)", fontsize=12)
    ax.set_ylabel("Predicted Cycle Life (cycles)", fontsize=12)
    ax.set_title("Predicted vs. Actual Cycle Life\n(Voting Ensemble, Shuffle 5-Fold OOF)",
                 fontsize=13, pad=10)
    ax.text(0.05, 0.92, f"R² = {r2:.4f}\nMAPE = {mape:.2f}%",
            transform=ax.transAxes, fontsize=11,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig("fig3_pred_vs_actual_scatter")
    plt.close()


# ── Fig-5：残差分布直方图 ─────────────────────────────────────────────────────
def plot_residual_hist(residuals):
    log("[FIG-5] 残差分布直方图 ...")
    stat, p_value = stats.normaltest(residuals)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # 左图：残差直方图 + 正态曲线
    ax = axes[0]
    n, bins, patches = ax.hist(residuals, bins=25, color="#42A5F5",
                                edgecolor="white", alpha=0.8, density=True)
    mu, sigma = residuals.mean(), residuals.std()
    x_fit = np.linspace(mu - 4*sigma, mu + 4*sigma, 300)
    ax.plot(x_fit, stats.norm.pdf(x_fit, mu, sigma),
            color="#E53935", lw=2, label=f"Normal fit μ={mu:.0f}, σ={sigma:.0f}")
    ax.axvline(0, color="black", lw=1.2, ls="--", alpha=0.6)
    ax.set_xlabel("Residual (Actual − Predicted, cycles)", fontsize=11)
    ax.set_ylabel("Density", fontsize=11)
    ax.set_title(f"Residual Distribution\np-value (normality) = {p_value:.3f}", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    # 右图：Q-Q 图
    ax2 = axes[1]
    (osm, osr), (slope, intercept, r) = stats.probplot(residuals, dist="norm")
    ax2.scatter(osm, osr, color="#AB47BC", alpha=0.65, s=40, edgecolors="white", lw=0.4)
    q_line = np.array([min(osm), max(osm)])
    ax2.plot(q_line, slope * q_line + intercept, color="#E53935", lw=1.8)
    ax2.set_xlabel("Theoretical Quantiles", fontsize=11)
    ax2.set_ylabel("Sample Quantiles", fontsize=11)
    ax2.set_title(f"Q-Q Plot (Normal)\nCorrelation = {r:.4f}", fontsize=12)
    ax2.grid(alpha=0.3)

    fig.suptitle("Residual Analysis — Voting Ensemble (OOF Predictions)",
                 fontsize=13, y=1.01)
    fig.tight_layout()
    save_fig("fig5_residual_histogram_qq")
    plt.close()


# ── 分位数误差表 ──────────────────────────────────────────────────────────────
def compute_quantile_error_table(y_raw, y_pred_raw, ape):
    log("[TABLE] 分位数误差统计 ...")
    q33, q67 = np.percentile(y_raw, [33, 67])
    groups = {
        "低寿命区 (< 33th pct)":  y_raw <= q33,
        "中寿命区 (33–67th pct)": (y_raw > q33) & (y_raw <= q67),
        "高寿命区 (> 67th pct)":  y_raw > q67,
        "全体样本":                np.ones(len(y_raw), dtype=bool),
    }
    rows = []
    for label, mask in groups.items():
        n = mask.sum()
        rows.append({
            "区间":       label,
            "样本数 (n)": int(n),
            "真实寿命均值 (cycles)": f"{y_raw[mask].mean():.0f}",
            "MAPE (%)":   f"{ape[mask].mean():.2f}",
            "最大误差 (%)": f"{ape[mask].max():.2f}",
            "R² (OOF)":   f"{r2_score(y_raw[mask], y_pred_raw[mask]):.4f}" if n > 2 else "N/A",
        })
    table = pd.DataFrame(rows)
    csv_path = OUT_DIR / "error_table.csv"
    table.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log(f"  ✓ 分位数误差表已保存: {csv_path}")
    log("\n" + table.to_string(index=False))
    return table


# ── 异常样本分析 ──────────────────────────────────────────────────────────────
def report_outliers(y_raw, y_pred_raw, ape, df):
    log("\n[OUTLIER] 预测偏差 > 15% 的样本 ...")
    mask     = ape > 15.0
    n_outlier = mask.sum()
    log(f"  共 {n_outlier} 颗电池偏差 > 15%")
    if n_outlier == 0:
        return

    outlier_df = pd.DataFrame({
        "battery_id":    df["battery_id"].values[mask] if "battery_id" in df.columns else np.where(mask)[0],
        "actual_cycles": y_raw[mask].astype(int),
        "pred_cycles":   y_pred_raw[mask].astype(int),
        "ape_%":         ape[mask].round(2),
    }).sort_values("ape_%", ascending=False)

    csv_path = OUT_DIR / "outlier_samples.csv"
    outlier_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    log(f"  ✓ 异常样本列表已保存: {csv_path}")
    log("\n" + outlier_df.to_string(index=False))

    # 异常样本特征均值 vs 全体均值（简单对比）
    if n_outlier >= 3:
        feats = [f for f in BEST_FEATURES if f in df.columns]
        norm_means    = df[feats].mean()
        outlier_means = df[feats].values[mask].mean(axis=0)
        comparison = pd.DataFrame({
            "特征":      feats,
            "全体均值": norm_means.values.round(4),
            "异常均值": outlier_means.round(4),
            "差异 (%)": ((outlier_means - norm_means.values) / (np.abs(norm_means.values) + 1e-9) * 100).round(1),
        })
        log("\n  异常样本特征偏差（与全体均值对比）:")
        log(comparison.to_string(index=False))


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main():
    log("=" * 65)
    log("第三阶段 · 模块二：残差与误差诊断")
    log("=" * 65)

    X, y_raw, y_pred_raw, residuals, ape, r2, mape, df = load_and_predict()

    plot_scatter(y_raw, y_pred_raw, r2, mape)
    plot_residual_hist(residuals)
    compute_quantile_error_table(y_raw, y_pred_raw, ape)
    report_outliers(y_raw, y_pred_raw, ape, df)

    log("\n" + "=" * 65)
    log(f"[DONE] 误差分析图表已保存至: {FIG_DIR}")
    log("=" * 65)


if __name__ == "__main__":
    main()
