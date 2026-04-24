"""
phase3_delta_q_visualization.py
================================
第三阶段 · 模块三：ΔQ(V) 曲线可视化

功能：
  1. 从原始 JSON 数据中读取插值充放电曲线
  2. Fig-4：长/短寿命各 5 条电池的 ΔQ₁₀₀₋₁₀(V) 差值曲线叠加对比图
  3. 附图：単条示例曲线（Q vs cycle_index 衰减轨迹）
  4. 输出 results_phase3/figures/
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

BASE_DIR  = Path(__file__).resolve().parent
DATA_DIR  = BASE_DIR / "FastCharge (1)"
FEAT_CSV  = BASE_DIR / "results_phase2" / "features_fusion_phase2.csv"
FIG_DIR   = BASE_DIR / "results_phase3" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

POINTS_PER_CYCLE = 2000
N_SAMPLES = 5   # 每组取代表性电池数


def log(msg):
    print(msg, flush=True)


def save_fig(name, dpi=300):
    for ext in ("png", "pdf"):
        plt.savefig(FIG_DIR / f"{name}.{ext}", dpi=dpi, bbox_inches="tight")
    log(f"  ✓ {name}.png / .pdf")


def get_cycle_q(cycle_index_arr, discharge_capacity_arr, target_cycle):
    idxs = np.where(cycle_index_arr == target_cycle)[0]
    if len(idxs) < 1000:
        return None
    return discharge_capacity_arr[idxs[:POINTS_PER_CYCLE]]


def extract_dq_curve(file_path):
    """从单个 JSON 提取 ΔQ₁₀₀₋₁₀ 曲线，返回 (dq_array, cycle_life) 或 None"""
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    summary = data.get("summary", {})
    n_cycles = len(summary.get("cycle_index", []))
    if n_cycles < 200:
        return None

    ci = data.get("cycles_interpolated", {})
    if "discharge_capacity" not in ci or "cycle_index" not in ci:
        return None

    cycle_index_arr       = np.asarray(ci["cycle_index"], dtype=np.int32)
    discharge_capacity_arr = np.asarray(ci["discharge_capacity"], dtype=float)
    unique_cycles = np.unique(cycle_index_arr)
    if len(unique_cycles) < 100:
        return None

    q10  = get_cycle_q(cycle_index_arr, discharge_capacity_arr, unique_cycles[9])
    q100 = get_cycle_q(cycle_index_arr, discharge_capacity_arr, unique_cycles[99])
    if q10 is None or q100 is None:
        return None

    min_len = min(len(q10), len(q100))
    dq = q100[:min_len] - q10[:min_len]
    valid = dq[~np.isnan(dq)]
    if len(valid) < 500:
        return None

    return dq, n_cycles


def load_dq_curves():
    """加载所有可提取的 ΔQ 曲线"""
    log("[STEP 1] 提取所有电池的 dQ(100-10)(V) 曲线 ...")
    df_feat = pd.read_csv(FEAT_CSV)
    cycle_life_map = dict(zip(df_feat["battery_id"], df_feat["cycle_life"]))

    curves = {}
    json_files = sorted(DATA_DIR.glob("*.json"))
    for fp in json_files:
        bid = fp.stem
        result = extract_dq_curve(fp)
        if result is not None:
            dq, n_cycles = result
            curves[bid] = {"dq": dq, "cycle_life": n_cycles}

    log(f"  成功提取 {len(curves)} 颗电池的 ΔQ 曲线")
    return curves


def plot_dq_comparison(curves):
    """Fig-4：长/短寿命各 N_SAMPLES 条 ΔQ 曲线对比"""
    log("[FIG-4] dQ(100-10)(V) 曲线对比图（长/短寿命各 5 条）...")
    lives = [(bid, info["cycle_life"]) for bid, info in curves.items()]
    lives.sort(key=lambda x: x[1])

    short_bids = [bid for bid, _ in lives[:N_SAMPLES]]
    long_bids  = [bid for bid, _ in lives[-N_SAMPLES:]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=False)

    # 调色板
    short_colors = plt.cm.Reds(np.linspace(0.45, 0.85, N_SAMPLES))
    long_colors  = plt.cm.Blues(np.linspace(0.45, 0.85, N_SAMPLES))

    for ax, bids, colors, title_tag in [
        (axes[0], short_bids, short_colors, "短寿命电池（寿命 < 400 圈）"),
        (axes[1], long_bids,  long_colors,  "长寿命电池（寿命 > 1000 圈）"),
    ]:
        for i, bid in enumerate(bids):
            dq = curves[bid]["dq"]
            life = curves[bid]["cycle_life"]
            x = np.linspace(0, 1, len(dq))
            ax.plot(x, dq, color=colors[i], lw=1.5, alpha=0.85,
                    label=f"{bid} ({life} cyc)")
        ax.axhline(0, color="gray", lw=0.8, ls="--", alpha=0.5)
        ax.set_xlabel("Normalized Voltage (arb. unit)", fontsize=11)
        ax.set_ylabel("dQ_100-10 (Ah)", fontsize=11)
        ax.set_title(title_tag, fontsize=12)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(alpha=0.3)

    fig.suptitle("dQ(100-10)(V) Differential Capacity Curves\n"
                 "Short-Life vs. Long-Life Batteries",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig("fig4_delta_q_comparison")
    plt.close()


def plot_capacity_decay(curves):
    """附图：5 条典型电池放电容量随循环的衰减轨迹"""
    log("[FIG-ADD] 放电容量衰减轨迹（5 条典型电池）...")
    json_files = sorted(DATA_DIR.glob("*.json"))

    target_lives = [300, 500, 700, 900, 1200]
    lives = [(bid, info["cycle_life"]) for bid, info in curves.items()]
    selected = []
    used = set()
    for target in target_lives:
        best = min((b for b in lives if b[0] not in used),
                   key=lambda b: abs(b[1] - target), default=None)
        if best:
            selected.append(best)
            used.add(best[0])

    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(selected)))
    fig, ax = plt.subplots(figsize=(10, 5))

    for (bid, life), color in zip(selected, colors):
        fp = DATA_DIR / f"{bid}.json"
        if not fp.exists():
            continue
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        summary    = data.get("summary", {})
        cap_series = summary.get("discharge_capacity", [])
        if len(cap_series) < 50:
            continue
        cap_arr = np.asarray(cap_series[:min(len(cap_series), life)], dtype=float)
        ax.plot(np.arange(1, len(cap_arr) + 1), cap_arr, color=color,
                lw=1.5, alpha=0.85, label=f"{bid} ({life} cyc)")

    ax.set_xlabel("Cycle Index", fontsize=11)
    ax.set_ylabel("Discharge Capacity (Ah)", fontsize=11)
    ax.set_title("Discharge Capacity Degradation — Typical Batteries", fontsize=12, pad=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_fig("fig_add_capacity_decay")
    plt.close()


def main():
    log("=" * 65)
    log("第三阶段 · 模块三：ΔQ(V) 曲线可视化")
    log("=" * 65)

    curves = load_dq_curves()
    if len(curves) < 2 * N_SAMPLES:
        log(f"  ⚠ 可用曲线不足 {2*N_SAMPLES} 条，退出")
        return

    plot_dq_comparison(curves)
    plot_capacity_decay(curves)

    log("\n" + "=" * 65)
    log(f"[DONE] 曲线图表已保存至: {FIG_DIR}")
    log("=" * 65)


if __name__ == "__main__":
    main()
