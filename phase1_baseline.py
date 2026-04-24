"""
==========================================================================
第一阶段实验：Baseline 构建与特征工程验证
==========================================================================
论文题目：基于双粒度特征融合的锂电池寿命预测及跨数据集泛化能力研究
实验目标：
    1. 加载 FastCharge 数据集（140 颗电池）
    2. 提取宏观粒度的摘要统计特征
    3. 构建 Baseline 模型（Elastic Net / Random Forest / XGBoost）
    4. 输出特征相关性热力图、预测散点图、性能报告
==========================================================================
"""

import os
import time
import json
import glob
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error, r2_score

warnings.filterwarnings('ignore')

# ============ 全局配置 ============
# matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
# matplotlib.rcParams['axes.unicode_minus'] = False

DATA_DIR = r"d:\电池寿命预测项目\FastCharge (1)"
OUTPUT_DIR = r"d:\电池寿命预测项目\results_phase1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 使用前 N 个循环来提取特征（用于早期寿命预测）
EARLY_CYCLES = 100
MAX_BATTERIES = None  # None 表示处理全部

print("=" * 70)
print("第一阶段实验：Baseline 构建与特征工程验证")
print("=" * 70)


# ======================================================================
# STEP 1: 数据加载与解析
# ======================================================================
def load_fastcharge_data(data_dir):
    """加载所有 FastCharge JSON 数据文件"""
    json_files = sorted(glob.glob(os.path.join(data_dir, "*.json")))
    print(f"\n[STEP 1] 数据加载")
    print(f"  找到 {len(json_files)} 个电池数据文件")

    batteries = []
    failed = []

    if MAX_BATTERIES:
        json_files = json_files[:MAX_BATTERIES]
        print(f"  [DEBUG] 模式：仅处理前 {MAX_BATTERIES} 个文件")

    for i, fpath in enumerate(json_files):
        fname = os.path.basename(fpath)
        try:
            with open(fpath, 'r') as f:
                data = json.load(f)

            battery_id = fname.replace("_structure.json", "")
            summary = data.get('summary', {})
            n_cycles = len(summary.get('cycle_index', []))

            batteries.append({
                'battery_id': battery_id,
                'barcode': data.get('barcode', ''),
                'protocol': data.get('protocol', ''),
                'n_cycles': n_cycles,
                'summary': summary,
            })

            if (i + 1) % 20 == 0 or (i + 1) == len(json_files):
                print(f"  已加载 {i + 1}/{len(json_files)} ...")
                sys.stdout.flush()

        except Exception as e:
            failed.append((fname, str(e)))

    if failed:
        print(f"\n  [!] 加载失败的文件 ({len(failed)}):")
        for fname, err in failed:
            print(f"    - {fname}: {err}")

    print(f"  [OK] 成功加载 {len(batteries)} 颗电池数据")
    return batteries


# ======================================================================
# STEP 2: 数据清洗与筛选
# ======================================================================
def clean_data(batteries, min_cycles=100):
    """
    数据清洗：
    - 剔除循环次数 < min_cycles 的电池（无法提取前100圈特征）
    - 剔除 summary 数据不完整的电池
    """
    print(f"\n[STEP 2] 数据清洗")
    print(f"  清洗前电池总数: {len(batteries)}")

    # 统计循环寿命分布
    cycle_counts = [b['n_cycles'] for b in batteries]
    print(f"  循环次数分布: min={min(cycle_counts)}, max={max(cycle_counts)}, "
          f"mean={np.mean(cycle_counts):.0f}, median={np.median(cycle_counts):.0f}")

    cleaned = []
    removed_short = 0
    removed_incomplete = 0

    for b in batteries:
        # 检查循环次数
        if b['n_cycles'] < min_cycles:
            removed_short += 1
            continue

        # 检查关键 summary 字段是否存在且完整
        summary = b['summary']
        required_keys = [
            'discharge_capacity', 'charge_capacity',
            'discharge_energy', 'charge_energy',
            'dc_internal_resistance', 'temperature_maximum',
            'temperature_average', 'energy_efficiency',
            'time_temperature_integrated'
        ]
        valid = True
        for key in required_keys:
            if key not in summary or len(summary[key]) < min_cycles:
                valid = False
                break

        if not valid:
            removed_incomplete += 1
            continue

        cleaned.append(b)

    print(f"  剔除循环过短 (<{min_cycles}): {removed_short} 颗")
    print(f"  剔除数据不完整: {removed_incomplete} 颗")
    print(f"  [OK] 清洗后有效电池: {len(cleaned)} 颗")
    sys.stdout.flush()

    return cleaned


# ======================================================================
# STEP 3: 宏观特征提取
# ======================================================================
def extract_macro_features(batteries, n_early=EARLY_CYCLES):
    """
    从每颗电池的 summary 数据中提取宏观粒度特征
    使用前 n_early 圈循环的物理统计量

    提取的特征包含：
    - 容量衰减特征（Q差分、斜率、方差）
    - 能量效率特征
    - 温度特征
    - 内阻特征
    - 充电时长特征
    """
    print(f"\n[STEP 3] 宏观特征提取 (使用前 {n_early} 圈)")

    feature_list = []

    for b in batteries:
        s = b['summary']

        # 获取前 n_early 圈的数据
        qd = np.array(s['discharge_capacity'][:n_early])  # 放电容量
        qc = np.array(s['charge_capacity'][:n_early])  # 充电容量
        de = np.array(s['discharge_energy'][:n_early])  # 放电能量
        ce = np.array(s['charge_energy'][:n_early])  # 充电能量
        ir = np.array(s['dc_internal_resistance'][:n_early])  # 内阻
        t_max = np.array(s['temperature_maximum'][:n_early])  # 最高温
        t_avg = np.array(s['temperature_average'][:n_early])  # 平均温
        ee = np.array(s['energy_efficiency'][:n_early])  # 能量效率
        tti = np.array(s['time_temperature_integrated'][:n_early])  # 时温积分

        # 循环寿命（目标变量）= 总循环次数
        cycle_life = b['n_cycles']

        # --- 容量衰减特征 ---
        # F1: Q100 - Q10 的放电容量差
        dq_100_10 = qd[-1] - qd[9] if len(qd) >= n_early else qd[-1] - qd[9]

        # F2: 放电容量的线性衰减斜率 (cycles 10-100)
        cycles_range = np.arange(10, min(n_early, len(qd)))
        if len(cycles_range) > 1:
            coeffs = np.polyfit(cycles_range, qd[10:n_early], 1)
            qd_slope = coeffs[0]
        else:
            qd_slope = 0

        # F3: 放电容量方差 (cycles 10-100)
        qd_var = np.var(qd[10:n_early])

        # F4: 放电容量的最小值
        qd_min = np.min(qd[10:n_early])

        # F5: 初始放电容量（第2圈）
        qd_init = qd[1] if len(qd) > 1 else qd[0]

        # F6: 放电容量偏度
        qd_skew = float(pd.Series(qd[10:n_early]).skew())

        # --- 能量效率特征 ---
        # F7: 平均能量效率
        ee_mean = np.mean(ee[10:n_early])

        # F8: 能量效率的变化范围
        ee_range = np.max(ee[10:n_early]) - np.min(ee[10:n_early])

        # F9: 能量效率斜率
        if len(cycles_range) > 1:
            ee_coeffs = np.polyfit(cycles_range, ee[10:n_early], 1)
            ee_slope = ee_coeffs[0]
        else:
            ee_slope = 0

        # --- 温度特征 ---
        # F10: 最高温度的平均值
        tmax_mean = np.mean(t_max[10:n_early])

        # F11: 平均温度的方差
        tavg_var = np.var(t_avg[10:n_early])

        # F12: 最高温度的最大值
        tmax_max = np.max(t_max[10:n_early])

        # --- 内阻特征 ---
        # F13: 内阻均值
        ir_mean = np.mean(ir[10:n_early])

        # F14: 内阻斜率
        # 过滤掉异常值（0或负值）
        ir_valid = ir[10:n_early]
        ir_valid = ir_valid[ir_valid > 0]
        if len(ir_valid) > 5:
            ir_coeffs = np.polyfit(np.arange(len(ir_valid)), ir_valid, 1)
            ir_slope = ir_coeffs[0]
        else:
            ir_slope = 0

        # --- 时温积分特征 ---
        # F15: 时温积分均值
        tti_mean = np.mean(tti[10:n_early])

        # F16: 时温积分变化率
        if len(cycles_range) > 1:
            tti_valid = tti[10:n_early]
            tti_coeffs = np.polyfit(np.arange(len(tti_valid)), tti_valid, 1)
            tti_slope = tti_coeffs[0]
        else:
            tti_slope = 0

        features = {
            'battery_id': b['battery_id'],
            'cycle_life': cycle_life,
            # 容量衰减特征
            'F01_dQ_100_10': dq_100_10,
            'F02_Qd_slope': qd_slope,
            'F03_Qd_variance': qd_var,
            'F04_Qd_min': qd_min,
            'F05_Qd_init': qd_init,
            'F06_Qd_skewness': qd_skew,
            # 能量效率特征
            'F07_EE_mean': ee_mean,
            'F08_EE_range': ee_range,
            'F09_EE_slope': ee_slope,
            # 温度特征
            'F10_Tmax_mean': tmax_mean,
            'F11_Tavg_variance': tavg_var,
            'F12_Tmax_max': tmax_max,
            # 内阻特征
            'F13_IR_mean': ir_mean,
            'F14_IR_slope': ir_slope,
            # 时温积分特征
            'F15_TTI_mean': tti_mean,
            'F16_TTI_slope': tti_slope,
        }
        feature_list.append(features)

    df = pd.DataFrame(feature_list)

    # 处理无穷大和NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    nan_counts = df.isna().sum()
    if nan_counts.sum() > 0:
        print(f"  [!] 发现 NaN 值，使用中位数填充:")
        for col in nan_counts[nan_counts > 0].index:
            print(f"    {col}: {nan_counts[col]} 个 NaN")
        df.fillna(df.median(numeric_only=True), inplace=True)

    print(f"  [OK] 提取完成，特征矩阵: {df.shape[0]} 样本 × {df.shape[1] - 2} 特征")
    print(f"  循环寿命(目标变量)分布: min={df['cycle_life'].min()}, max={df['cycle_life'].max()}, "
          f"mean={df['cycle_life'].mean():.0f}")
    sys.stdout.flush()

    return df


# ======================================================================
# STEP 4: 特征可视化
# ======================================================================
def plot_feature_analysis(df, output_dir):
    """绘制特征分析图"""
    print(f"\n[STEP 4] 特征可视化分析")

    feature_cols = [c for c in df.columns if c.startswith('F')]

    # --- 4.1 特征相关性热力图 ---
    fig, ax = plt.subplots(figsize=(14, 11))
    corr_cols = feature_cols + ['cycle_life']
    corr_matrix = df[corr_cols].corr()

    # 简短标签
    short_labels = [c.split('_', 1)[1] for c in feature_cols] + ['Cycle Life']

    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                cmap='RdBu_r', center=0, vmin=-1, vmax=1,
                xticklabels=short_labels, yticklabels=short_labels,
                ax=ax, square=True, linewidths=0.5,
                annot_kws={'size': 7})
    ax.set_title('FastCharge 数据集 - 宏观特征相关性热力图', fontsize=16, pad=20)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '01_feature_correlation_heatmap.png'), dpi=200)
    plt.close(fig)
    print(f"  [OK] 保存: 01_feature_correlation_heatmap.png")

    # --- 4.2 各特征与循环寿命的散点图 ---
    n_features = len(feature_cols)
    n_cols = 4
    n_rows = (n_features + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
    axes = axes.flatten()

    for i, col in enumerate(feature_cols):
        ax = axes[i]
        ax.scatter(df[col], df['cycle_life'], alpha=0.6, s=30,
                   c=df['cycle_life'], cmap='viridis', edgecolors='k', linewidths=0.3)
        ax.set_xlabel(col.split('_', 1)[1], fontsize=9)
        ax.set_ylabel('Cycle Life', fontsize=9)

        # 计算与 cycle_life 的相关系数
        corr_val = df[col].corr(df['cycle_life'])
        ax.set_title(f'r = {corr_val:.3f}', fontsize=10)
        ax.tick_params(labelsize=8)

    # 隐藏多余子图
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('FastCharge 各特征 vs 循环寿命', fontsize=16, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '02_features_vs_cycle_life.png'),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] 保存: 02_features_vs_cycle_life.png")

    # --- 4.3 循环寿命分布直方图 ---
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df['cycle_life'], bins=30, color='steelblue', edgecolor='white', alpha=0.8)
    ax.axvline(df['cycle_life'].mean(), color='red', linestyle='--',
               label=f"均值: {df['cycle_life'].mean():.0f}")
    ax.axvline(df['cycle_life'].median(), color='orange', linestyle='--',
               label=f"中位数: {df['cycle_life'].median():.0f}")
    ax.set_xlabel('循环寿命 (Cycles)', fontsize=12)
    ax.set_ylabel('电池数量', fontsize=12)
    ax.set_title('FastCharge 数据集 - 循环寿命分布', fontsize=14)
    ax.legend(fontsize=11)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '03_cycle_life_distribution.png'), dpi=200)
    plt.close(fig)
    print(f"  [OK] 保存: 03_cycle_life_distribution.png")

    # --- 4.4 打印与 cycle_life 相关性最强的特征 ---
    corrs = df[feature_cols].corrwith(df['cycle_life']).abs().sort_values(ascending=False)
    print(f"\n  特征与循环寿命的相关性排序 (|r|):")
    for feat, val in corrs.items():
        print(f"    {feat}: {val:.4f}")
    sys.stdout.flush()


# ======================================================================
# STEP 5: 基准模型训练与评估
# ======================================================================
def train_baseline_models(df, output_dir):
    """训练 Elastic Net / Random Forest / XGBoost 基准模型"""
    print(f"\n[STEP 5] 基准模型训练与评估")

    feature_cols = [c for c in df.columns if c.startswith('F')]
    X = df[feature_cols].values
    y = df['cycle_life'].values

    # 数据分割 (80% 训练, 20% 测试)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"  训练集: {len(X_train)} 样本, 测试集: {len(X_test)} 样本")

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 定义模型
    models = {
        'Elastic Net': ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=10000, random_state=42),
        'Random Forest': RandomForestRegressor(
            n_estimators=200, max_depth=10, min_samples_split=5,
            min_samples_leaf=2, random_state=42, n_jobs=1
        ),
        'XGBoost': XGBRegressor(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
            verbosity=0
        ),
    }

    results = {}

    for name, model in models.items():
        print(f"\n  --- {name} ---")

        # Elastic Net 使用标准化数据，树模型使用原始数据
        if name == 'Elastic Net':
            model.fit(X_train_scaled, y_train)
            y_pred_train = model.predict(X_train_scaled)
            y_pred_test = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)

        # 计算指标
        rmse_train = np.sqrt(mean_squared_error(y_train, y_pred_train))
        rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
        mape_train = mean_absolute_percentage_error(y_train, y_pred_train) * 100
        mape_test = mean_absolute_percentage_error(y_test, y_pred_test) * 100
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)

        print(f"    训练集: RMSE={rmse_train:.1f}, MAPE={mape_train:.2f}%, R^2={r2_train:.4f}")
        print(f"    测试集: RMSE={rmse_test:.1f}, MAPE={mape_test:.2f}%, R^2={r2_test:.4f}")

        results[name] = {
            'model': model,
            'y_pred_train': y_pred_train,
            'y_pred_test': y_pred_test,
            'rmse_train': rmse_train,
            'rmse_test': rmse_test,
            'mape_train': mape_train,
            'mape_test': mape_test,
            'r2_train': r2_train,
            'r2_test': r2_test,
        }

    # --- 绘制预测散点图 ---
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    for idx, (name, res) in enumerate(results.items()):
        ax = axes[idx]

        # 训练集
        ax.scatter(y_train, res['y_pred_train'], alpha=0.5, s=40,
                   c='#2196F3', label='训练集', edgecolors='k', linewidths=0.3)
        # 测试集
        ax.scatter(y_test, res['y_pred_test'], alpha=0.7, s=60,
                   c='#FF5722', label='测试集', marker='D', edgecolors='k', linewidths=0.3)

        # 理想预测线
        all_vals = np.concatenate([y_train, y_test])
        lims = [min(all_vals) * 0.9, max(all_vals) * 1.1]
        ax.plot(lims, lims, 'k--', alpha=0.5, linewidth=1.5, label='理想预测')

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel('实际循环寿命', fontsize=12)
        ax.set_ylabel('预测循环寿命', fontsize=12)
        ax.set_title(f'{name}\nRMSE={res["rmse_test"]:.1f} | MAPE={res["mape_test"]:.1f}% | R^2={res["r2_test"]:.3f}',
                     fontsize=12)
        ax.legend(fontsize=10)
        ax.set_aspect('equal')

    fig.suptitle('FastCharge 基准模型 - 预测 vs 实际', fontsize=16, y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '04_baseline_predictions.png'),
                dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"\n  [OK] 保存: 04_baseline_predictions.png")

    # --- 绘制特征重要性（Random Forest 和 XGBoost）---
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    for idx, name in enumerate(['Random Forest', 'XGBoost']):
        ax = axes[idx]
        model = results[name]['model']
        importances = model.feature_importances_
        feat_imp = pd.Series(importances, index=feature_cols).sort_values(ascending=True)

        short_labels = [c.split('_', 1)[1] for c in feat_imp.index]
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(feat_imp)))

        ax.barh(range(len(feat_imp)), feat_imp.values, color=colors, edgecolor='gray')
        ax.set_yticks(range(len(feat_imp)))
        ax.set_yticklabels(short_labels, fontsize=9)
        ax.set_xlabel('特征重要性', fontsize=11)
        ax.set_title(f'{name} 特征重要性', fontsize=13)

    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, '05_feature_importance.png'), dpi=200)
    plt.close(fig)
    print(f"  [OK] 保存: 05_feature_importance.png")

    # --- 性能对比表 ---
    print(f"\n  {'='*65}")
    print(f"  {'模型':<15} {'RMSE(训练)':<12} {'RMSE(测试)':<12} {'MAPE(测试)':<12} {'R^2(测试)':<10}")
    print(f"  {'-'*65}")
    for name, res in results.items():
        print(f"  {name:<15} {res['rmse_train']:<12.1f} {res['rmse_test']:<12.1f} "
              f"{res['mape_test']:<12.2f}% {res['r2_test']:<10.4f}")
    print(f"  {'='*65}")

    return results, X_train, X_test, y_train, y_test, scaler, feature_cols


# ======================================================================
# STEP 6: 生成实验报告
# ======================================================================
def generate_report(df, results, output_dir):
    """生成 Markdown 格式的实验报告"""
    print(f"\n[STEP 6] 生成实验报告")

    feature_cols = [c for c in df.columns if c.startswith('F')]

    report = []
    report.append("# 第一阶段实验报告：Baseline 性能基准\n")
    report.append(f"**生成时间**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    report.append("---\n")

    # 数据集概要
    report.append("## 1. 数据集概要\n")
    report.append(f"- **数据源**: FastCharge (BEEP) 数据集")
    report.append(f"- **有效电池数**: {len(df)} 颗")
    report.append(f"- **特征数量**: {len(feature_cols)} 个宏观物理特征")
    report.append(f"- **循环寿命范围**: {df['cycle_life'].min()} ~ {df['cycle_life'].max()} 圈")
    report.append(f"- **循环寿命均值**: {df['cycle_life'].mean():.0f} 圈")
    report.append(f"- **循环寿命中位数**: {df['cycle_life'].median():.0f} 圈\n")

    # 特征列表
    report.append("## 2. 提取的宏观特征\n")
    report.append("| 编号 | 特征名称 | 物理含义 |")
    report.append("|:---:|:---|:---|")
    feature_descriptions = {
        'F01_dQ_100_10': '第100圈与第10圈放电容量差值，反映初期容量衰减程度',
        'F02_Qd_slope': '放电容量随循环的线性衰减斜率',
        'F03_Qd_variance': '放电容量方差，反映容量波动程度',
        'F04_Qd_min': '前100圈放电容量的最小值',
        'F05_Qd_init': '初始放电容量（第2圈）',
        'F06_Qd_skewness': '放电容量偏度，反映衰减的非对称性',
        'F07_EE_mean': '平均能量效率，充放电能量转换比率',
        'F08_EE_range': '能量效率变化范围',
        'F09_EE_slope': '能量效率衰减斜率',
        'F10_Tmax_mean': '最高温度均值，反映热效应',
        'F11_Tavg_variance': '平均温度方差，反映热稳定性',
        'F12_Tmax_max': '最高温度峰值',
        'F13_IR_mean': '内阻均值，反映电化学阻抗',
        'F14_IR_slope': '内阻增长斜率，反映老化速率',
        'F15_TTI_mean': '时温积分均值，综合热负荷指标',
        'F16_TTI_slope': '时温积分变化率',
    }
    for i, col in enumerate(feature_cols):
        desc = feature_descriptions.get(col, '')
        report.append(f"| {i + 1} | {col} | {desc} |")
    report.append("")

    # 模型性能
    report.append("## 3. 基准模型性能对比\n")
    report.append("| 模型 | RMSE (训练) | RMSE (测试) | MAPE (测试) | R² (测试) |")
    report.append("|:---|:---:|:---:|:---:|:---:|")
    for name, res in results.items():
        report.append(f"| {name} | {res['rmse_train']:.1f} | {res['rmse_test']:.1f} | "
                      f"{res['mape_test']:.2f}% | {res['r2_test']:.4f} |")
    report.append("")

    # 关键发现
    report.append("## 4. 关键发现\n")
    best_model = min(results.items(), key=lambda x: x[1]['rmse_test'])
    report.append(f"1. **最佳基准模型**: {best_model[0]}，测试集 RMSE = {best_model[1]['rmse_test']:.1f}，"
                  f"R² = {best_model[1]['r2_test']:.4f}")
    report.append(f"2. 仅使用宏观特征即可获得初步的预测能力，验证了 FastCharge 数据集中物理统计量的有效性")
    report.append(f"3. 后续双粒度融合模型将在此基准上进行改进对比\n")

    # 可视化文件
    report.append("## 5. 生成的可视化文件\n")
    report.append("| 文件名 | 内容 |")
    report.append("|:---|:---|")
    report.append("| 01_feature_correlation_heatmap.png | 特征相关性热力图 |")
    report.append("| 02_features_vs_cycle_life.png | 各特征与循环寿命散点图 |")
    report.append("| 03_cycle_life_distribution.png | 循环寿命分布直方图 |")
    report.append("| 04_baseline_predictions.png | 基准模型预测散点图 |")
    report.append("| 05_feature_importance.png | 特征重要性排序 |")
    report.append("")

    report_text = '\n'.join(report)
    report_path = os.path.join(output_dir, 'phase1_experiment_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)

    print(f"  [OK] 报告已保存: {report_path}")

    # 保存特征数据
    csv_path = os.path.join(output_dir, 'features_summary.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  [OK] 特征数据已保存: {csv_path}")


# ======================================================================
# 主程序
# ======================================================================
def main():
    start_time = time.time()

    # STEP 1: 加载数据
    batteries = load_fastcharge_data(DATA_DIR)

    # STEP 2: 数据清洗
    batteries_clean = clean_data(batteries, min_cycles=EARLY_CYCLES)

    # STEP 3: 特征提取
    df = extract_macro_features(batteries_clean)

    # STEP 4: 可视化
    plot_feature_analysis(df, OUTPUT_DIR)

    # STEP 5: 基准模型
    results, *_ = train_baseline_models(df, OUTPUT_DIR)

    # STEP 6: 生成报告
    generate_report(df, results, OUTPUT_DIR)

    elapsed = time.time() - start_time
    print(f"\n{'=' * 70}")
    print(f"第一阶段实验完成！总耗时: {elapsed:.1f} 秒")
    print(f"结果目录: {OUTPUT_DIR}")
    print(f"{'=' * 70}")


if __name__ == '__main__':
    main()
