# 第四阶段 A 报告：跨数据集泛化验证（优化版）

- 生成时间：`2026-04-24 13:30:30`
- 扩展公共特征池维度：`15`
- 扩展公共特征池：`M01_dQ_100_10, M02_Qd_slope, M03_EE_slope, M04_IR_slope, M05_ChgTime_slope, M06_IR_mean, M07_EE_mean, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, U06_dq_skew_100_10, U07_dq_kurt_100_10`

## 1. 数据集状态
- FastCharge 可用样本数：`138`
- Severson 状态：Loaded Severson cells after notebook-style cleanup: 124 samples.
- Severson 清洗后可用样本数：`124`

## 2. 公共特征池优化
- 本轮优化在原 10 维公共特征基础上，补入了三类可对齐信息：
  - 能量效率斜率与均值（M03 / M07）
  - 内阻均值（M06）
  - ΔQ(100-10) 的高阶统计量（U06 / U07）
- 再基于 FastCharge 源域随机森林重要度，自动筛出更强的公共特征子集。

| 特征集 | 维度 | 特征列表 |
| :--- | :--- | :--- |
| base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 |
| ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean |
| top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 |
| top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope |

扩展公共特征池的重要度排序前 10 位：
| 特征名 | 重要度 |
| :--- | :--- |
| U05_dq_min_100_10 | 0.4308 |
| M03_EE_slope | 0.1915 |
| M07_EE_mean | 0.1354 |
| U02_dq_min_100_2 | 0.0639 |
| U04_dq_var_100_10 | 0.0489 |
| U03_dq_skew | 0.0223 |
| U01_dq_var_100_2 | 0.0183 |
| M01_dQ_100_10 | 0.0179 |
| U06_dq_skew_100_10 | 0.0134 |
| M05_ChgTime_slope | 0.0119 |

## 3. FastCharge 源域公共特征基线
- 最优源域模型：`Phase2 Voting` @ `top8` （8 维）
- 最优源域结果：`R2(log10)=0.8611`，`MAPE=10.17%`
- 相比第二阶段主结果 `R2=0.8589`，差值为 `+0.0022`

| 特征集 | 维度 | 模型 | R2(log10)-CV均值 | R2(log10)-CV标准差 | OOF-MAPE(%) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| top8 | 8 | Phase2 Voting | 0.8611 | 0.0499 | 10.1705 |
| top8 | 8 | SVR | 0.8510 | 0.0516 | 10.5111 |
| ee12 | 12 | Phase2 Voting | 0.8502 | 0.0932 | 10.0301 |
| ee12 | 12 | Hybrid Ensemble | 0.8384 | 0.0684 | 10.9666 |
| top8 | 8 | Hybrid Ensemble | 0.8375 | 0.0627 | 11.0525 |
| top8 | 8 | ExtraTrees | 0.8363 | 0.0506 | 11.2236 |
| ee12 | 12 | ExtraTrees | 0.8319 | 0.0532 | 11.6120 |
| top10 | 10 | Phase2 Voting | 0.8293 | 0.0661 | 10.7868 |
| ee12 | 12 | SVR | 0.8271 | 0.1254 | 10.6703 |
| ee12 | 12 | Tree Voting | 0.8231 | 0.0627 | 11.8542 |
| top10 | 10 | ExtraTrees | 0.8230 | 0.0570 | 11.6080 |
| top8 | 8 | Tree Voting | 0.8218 | 0.0655 | 11.6736 |

## 4. 跨数据集迁移结果
- 最优单向迁移结果：`FastCharge -> Severson`，`Random Forest` @ `ee12` -> `R2(log10)=0.8850`，`R2(cycles)=0.8101`，`MAPE=10.26%`
- 最稳双向组合：`Random Forest` @ `top8` -> `平均R2(log10)=0.8583`，`最小R2(log10)=0.8358`，`平均MAPE=11.04%`
- 迁移评估中失败的候选数：`6`

| 迁移方向 | 特征集 | 维度 | 模型 | R2(log10) | R2(cycles) | MAPE(%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| FastCharge -> Severson | ee12 | 12 | Random Forest | 0.8850 | 0.8101 | 10.2641 |
| FastCharge -> Severson | top10 | 10 | Random Forest | 0.8840 | 0.8146 | 10.4854 |
| FastCharge -> Severson | top8 | 8 | Random Forest | 0.8809 | 0.8042 | 10.6197 |
| FastCharge -> Severson | ee12 | 12 | Tree Voting | 0.8771 | 0.8096 | 10.8263 |
| FastCharge -> Severson | top8 | 8 | Tree Voting | 0.8769 | 0.8060 | 10.9740 |
| FastCharge -> Severson | top8 | 8 | ExtraTrees | 0.8736 | 0.8093 | 11.6035 |
| Severson -> FastCharge | top8 | 8 | Random Forest | 0.8358 | 0.7385 | 11.4670 |
| Severson -> FastCharge | top8 | 8 | Hybrid Ensemble | 0.8324 | 0.7668 | 11.8466 |
| Severson -> FastCharge | top8 | 8 | Tree Voting | 0.8288 | 0.7405 | 11.7199 |
| Severson -> FastCharge | ee12 | 12 | Tree Voting | 0.8240 | 0.7350 | 12.2231 |
| Severson -> FastCharge | top8 | 8 | XGBoost | 0.8238 | 0.7622 | 12.1600 |
| Severson -> FastCharge | top10 | 10 | XGBoost | 0.8221 | 0.7657 | 12.0884 |

## 5. 结论
- 第四阶段不再局限于原始 10 维公共特征，而是通过可对齐特征扩容恢复了能量效率等强判别信息。
- 经过源域筛选后的 `top8 / top10` 公共特征子集，相比旧版公共口径更适合做跨域泛化。
- 树模型与树系集成在外部迁移里仍然最稳，但经筛选后的混合集成也能兼顾源域精度与双向迁移表现。

## 6. 输出文件
- `results_phase4\fastcharge_public_features.csv`
- `results_phase4\severson_public_features.csv`
- `results_phase4\phase4a_feature_importance.csv`
- `results_phase4\phase4a_feature_sets.csv`
- `results_phase4\phase4a_source_cv_summary.csv`
- `results_phase4\phase4a_fastcharge_oof_predictions.csv`
- `results_phase4\phase4a_cross_dataset_results.csv`
- `results_phase4\phase4a_cross_dataset_predictions.csv`