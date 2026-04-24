import os
import sys
import json
import glob
import time
import warnings

# Force line buffering for real-time logs
sys.stdout.reconfigure(line_buffering=True)

def main():
    # 强制日志输出到文件，使用 UTF-8 编码防止乱码
    LOGO_SEP = "=" * 70
    LOG_FILE = "fast_run.log"
    
    import os
    import sys
    import json
    import glob
    import time
    import warnings
    import pandas as pd
    import numpy as np

    # 自定义打印，同时输出到控制台和文件
    def log(msg):
        print(msg)
        with open(LOG_FILE, "a", encoding="utf-8-sig") as f:
            f.write(msg + "\n")

    # 清空旧日志
    with open(LOG_FILE, "w", encoding="utf-8-sig") as f:
        f.write("\ufeff") # BOM

    log(LOGO_SEP)
    log("第一阶段：增强版 Baseline (快速加载 + 修复版)")
    log(LOGO_SEP)
    
    OUTPUT_DIR = r"d:\电池寿命预测项目\results_phase1"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    CACHE_FILE = os.path.join(OUTPUT_DIR, "features_raw.csv")

    required_cols = ['battery_id', 'cycle_life', 'F01_dQ_100_10', 'F02_Qd_slope', 'F07_EE_mean', 'F10_Tmax_mean']
    df = None
    if os.path.exists(CACHE_FILE):
        log(f"\n[检测到缓存] 正在检查 {CACHE_FILE}...")
        try:
            df_temp = pd.read_csv(CACHE_FILE)
            if all(col in df_temp.columns for col in required_cols):
                log(f"[OK] 缓存有效，成功加载 {len(df_temp)} 组特征")
                df = df_temp
            else:
                log(f"[!] 缓存缺少关键列，将重新提取数据...")
        except:
            log(f"[!] 缓存文件损坏，将重新运行...")

    if df is None:
        # 延迟导入重型库
        start_lib = time.time()
        log("加载绘图及计算库...")
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import seaborn as sns
        log(f"[OK] 库加载完成 (耗时 {time.time() - start_lib:.2f}s)")

        DATA_DIR = r"d:\电池寿命预测项目\FastCharge (1)"
        EARLY_CYCLES = 100
        
        json_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))
        log(f"\n[STEP 1] 数据加载 (目标: {len(json_files)} 颗)")
        
        batteries = []
        load_start = time.time()
        for i, fpath in enumerate(json_files):
            try:
                with open(fpath, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                # 记录循环次数和摘要
                s = data.get('summary', {})
                batteries.append({
                    'battery_id': os.path.basename(fpath).replace(".json", ""),
                    'n_cycles': len(s.get('cycle_index', [])),
                    'summary': s
                })
                if (i+1) % 10 == 0 or (i+1) == len(json_files):
                    log(f"  进度 >> {i+1}/{len(json_files)} ({ (i+1)/len(json_files)*100:.1f}%)")
            except Exception as e:
                log(f"  [!] 失败 {os.path.basename(fpath)}: {e}")

        log(f"[OK] 原始数据加载完毕 (耗时 {time.time() - load_start:.2f}s)")
        
        log("\n[STEP 2] 特征提取处理...")
        feature_list = []
        for b in batteries:
            s = b['summary']
            if len(s.get('discharge_capacity', [])) < EARLY_CYCLES: continue
            
            # 基础特征计算
            qd = np.array(s['discharge_capacity'][:EARLY_CYCLES])
            ee = np.array(s['energy_efficiency'][:EARLY_CYCLES])
            t_max = np.array(s['temperature_maximum'][:EARLY_CYCLES])
            
            feature_list.append({
                'battery_id': b['battery_id'],
                'cycle_life': b['n_cycles'],
                'F01_dQ_100_10': qd[99] - qd[9] if len(qd) >= 100 else 0,
                'F02_Qd_slope': np.polyfit(np.arange(10, 100), qd[10:100], 1)[0] if len(qd) >= 100 else 0,
                'F07_EE_mean': np.mean(ee[10:100]) if len(ee) >= 100 else 0,
                'F10_Tmax_mean': np.mean(t_max[10:100]) if len(t_max) >= 100 else 0,
            })
        df = pd.DataFrame(feature_list)
        df.to_csv(CACHE_FILE, index=False)
        log(f"[OK] 特征矩阵已构建并保存至缓存")

    # 绘制阶段
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns

    log("\n[STEP 3] 绘图分析 (前 3 张图)...")
    plot_start = time.time()
    
    # 01 - 修复 corr() 错误
    plt.figure(figsize=(8,6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='RdBu_r')
    plt.title("Feature Correlation")
    plt.savefig(os.path.join(OUTPUT_DIR, '01_feature_correlation_heatmap.png'))
    plt.close()
    log("  -> 已完成: 相关性热力图")
    
    # 02
    plt.figure(figsize=(8,6))
    plt.scatter(df['F01_dQ_100_10'], df['cycle_life'])
    plt.title("Feature dQ vs Life")
    plt.savefig(os.path.join(OUTPUT_DIR, '02_features_vs_cycle_life.png'))
    plt.close()
    log("  -> 已完成: 特征分布散点图")
    
    # 03
    plt.figure(figsize=(8,6))
    plt.hist(df['cycle_life'], bins=10)
    plt.title("Cycle Life Distribution")
    plt.savefig(os.path.join(OUTPUT_DIR, '03_cycle_life_distribution.png'))
    plt.close()
    log("  -> 已完成: 寿命分布直方图")
    log(f"[OK] 可视化分析完成，耗时: {time.time() - plot_start:.2f}s")

    log("\n[STEP 4] 机器学习基准 (Random Forest)...")
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import r2_score
    
    X = df[['F01_dQ_100_10', 'F02_Qd_slope', 'F07_EE_mean', 'F10_Tmax_mean']].values
    y = df['cycle_life'].values
    
    log("  正在训练 Random Forest 模型...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X, y)
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    log(f"  [OK] 训练成功，模型 R^2 = {r2:.4f}")
    
    # 04
    plt.figure(figsize=(6,6))
    plt.scatter(y, y_pred, alpha=0.5)
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--')
    plt.title(f"RF Prediction (R^2={r2:.3f})")
    plt.xlabel("Actual Life")
    plt.ylabel("Predicted Life")
    plt.savefig(os.path.join(OUTPUT_DIR, '04_baseline_predictions.png'))
    plt.close()
    log("  -> 已完成: 预测结果散点图")
    
    # 05
    plt.figure(figsize=(8,6))
    plt.barh(['dQ', 'slope', 'EE', 'Tmax'], model.feature_importances_)
    plt.title("RF Feature Importance")
    plt.savefig(os.path.join(OUTPUT_DIR, '05_feature_importance.png'))
    plt.close()
    log("  -> 已完成: 特征重要性条形图")

    report_path = os.path.join(OUTPUT_DIR, 'phase1_experiment_report.md')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"# 第一阶段实验报告\n\n- **样本数**: {len(df)}\n- **基准精度 (R^2)**: {r2:.4f}\n- **状态**: 成功生成 5 张分析图表。")
    
    log(f"\n[DONE] 流程全部结束！结果已保存至: {OUTPUT_DIR}")
    
    print(f"\n[DONE] 全部任务完成！结果位于: {OUTPUT_DIR}")
    print(f"总运行耗时: {time.time() - start_lib:.2f}s")

if __name__ == '__main__':
    main()

if __name__ == '__main__':
    main()
