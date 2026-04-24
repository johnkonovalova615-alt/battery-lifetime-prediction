# 第四阶段 D 报告：协议 × 早期圈数二维泛化验证

- 生成时间：`2026-04-24 15:12:12`
- 评估窗口：`5, 10, 20, 50, 80, 100`
- FastCharge 可用样本数：`139`
- 协议家族数：`69`
- 单样本协议家族数：`41`
- 多样本协议家族数：`28`
- 最大协议家族：`4_8C_80per_4_8C`（`13` 个样本）

## 1. 实验问题
- Phase 4C 已经证明：在 100 圈公共特征口径下，模型具备较强的跨协议泛化能力。
- Phase 4D 继续追问：如果测试协议完全未见，那么最早到第几圈还能保持可靠预测？
- 这是一个同时结合“时间提前”和“协议外推”的二维泛化实验。

## 2. 评估口径
- 输入特征：沿用 Phase 4B 的 `18` 维前缀特征池。
- 特征集：`full18`、`top8`、`top12`。其中 `top8/top12` 每一折都只在训练集上做重要度筛选。
- 切分方式：每个窗口下都做 `Leave-One-Protocol-Out`。
- 主指标：全样本汇总 `R2(log10)`、`R2(cycles)`、`MAPE`。
- 稳健性指标：协议平均 `MAPE` 与协议中位 `MAPE`。

## 3. 窗口总结果
| 窗口 | 样本数 | 协议家族数 | 最优模型 | 最优特征集 | 最优R2(log10) | 最优MAPE(%) | 最稳模型 | 最稳特征集 | 最稳协议均值MAPE(%) | 最稳协议中位MAPE(%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 5 | 139 | 69 | SVR | top8 | 0.6865 | 15.8483 | ExtraTrees | full18 | 15.6507 | 8.5096 |
| 10 | 139 | 69 | SVR | top8 | 0.6950 | 16.4478 | Tree Voting | full18 | 15.5165 | 10.5919 |
| 20 | 139 | 69 | Tree Voting | full18 | 0.7138 | 16.1194 | SVR | full18 | 15.6667 | 10.5566 |
| 50 | 139 | 69 | ExtraTrees | top12 | 0.7547 | 14.1706 | Tree Voting | top12 | 11.2654 | 7.9664 |
| 80 | 139 | 69 | ExtraTrees | full18 | 0.8285 | 11.7945 | Random Forest | top8 | 11.2311 | 7.3344 |
| 100 | 139 | 69 | ExtraTrees | top12 | 0.8321 | 11.4876 | Tree Voting | full18 | 10.3057 | 7.6398 |

## 4. 关键结论
- 协议留出口径下，最优汇总结果首次达到 `R2(log10) >= 0.80` 的窗口：`80` 圈。
- 协议留出口径下，当前没有窗口达到 `R2(log10) >= 0.85`。
- 协议平均误差首次达到 `MAPE <= 12%` 的稳健窗口：`50` 圈。
- 全局最强窗口出现在 `100` 圈，`ExtraTrees` @ `top12`，`R2(log10)=0.8321`。
- 从 `80` 圈提升到 `100` 圈，最优汇总 `R2(log10)` 仅增加 `+0.0036`，`MAPE` 变化 `-0.31%`，说明 `80` 圈已经非常接近跨协议场景下的上限窗口。

## 5. 特征稳定性
| 窗口 | 特征集 | 特征名 | 入选次数 | 总折数 | 入选比例 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 5 | top12 | F01_qd_delta_end_2 | 69 | 69 | 1.0000 |
| 5 | top12 | F02_qd_slope_prefix | 69 | 69 | 1.0000 |
| 5 | top12 | F03_ee_slope_prefix | 69 | 69 | 1.0000 |
| 5 | top12 | F04_ir_slope_prefix | 69 | 69 | 1.0000 |
| 5 | top12 | F05_chgtime_slope_prefix | 69 | 69 | 1.0000 |
| 5 | top12 | F06_ir_mean_prefix | 69 | 69 | 1.0000 |
| 5 | top12 | F07_ee_mean_prefix | 69 | 69 | 1.0000 |
| 5 | top12 | F08_tmax_var_prefix | 69 | 69 | 1.0000 |
| 5 | top12 | F09_qc_slope_prefix | 69 | 69 | 1.0000 |
| 5 | top12 | F10_tavg_mean_prefix | 69 | 69 | 1.0000 |
| 5 | top12 | F11_dq_var_end_2 | 69 | 69 | 1.0000 |
| 5 | top12 | F12_dq_min_end_2 | 69 | 69 | 1.0000 |
| 5 | top8 | F02_qd_slope_prefix | 69 | 69 | 1.0000 |
| 5 | top8 | F03_ee_slope_prefix | 69 | 69 | 1.0000 |
| 5 | top8 | F06_ir_mean_prefix | 69 | 69 | 1.0000 |
| 5 | top8 | F07_ee_mean_prefix | 69 | 69 | 1.0000 |
| 5 | top8 | F08_tmax_var_prefix | 69 | 69 | 1.0000 |
| 5 | top8 | F01_qd_delta_end_2 | 68 | 69 | 0.9855 |
| 5 | top8 | F10_tavg_mean_prefix | 68 | 69 | 0.9855 |
| 5 | top8 | F09_qc_slope_prefix | 50 | 69 | 0.7246 |
| 5 | top8 | F04_ir_slope_prefix | 21 | 69 | 0.3043 |
| 10 | top12 | F01_qd_delta_end_2 | 69 | 69 | 1.0000 |
| 10 | top12 | F02_qd_slope_prefix | 69 | 69 | 1.0000 |
| 10 | top12 | F03_ee_slope_prefix | 69 | 69 | 1.0000 |

## 6. 结果解读
- `50` 圈附近是明显转折点：从这里开始，协议平均误差已经进入更可用的区间。
- `80` 圈是跨协议场景下首次进入强泛化区间的关键窗口，之后再增加到 `100` 圈只带来很小增益。
- 这一步的任务明显比 Phase 4B 更难，因为它不是随机划分，而是完整协议外推；在这种条件下还能到 `0.83+`，已经说明方法具备较强工程实用价值。

## 7. 输出文件
- `results_phase4\phase4d_protocol_groups.csv`
- `results_phase4\phase4d_protocol_distribution.csv`
- `results_phase4\phase4d_protocol_window_fold_feature_sets.csv`
- `results_phase4\phase4d_protocol_window_feature_stability.csv`
- `results_phase4\phase4d_protocol_window_predictions.csv`
- `results_phase4\phase4d_protocol_window_per_protocol.csv`
- `results_phase4\phase4d_protocol_window_config_summary.csv`
- `results_phase4\phase4d_protocol_window_best_summary.csv`
- `results_phase4\phase4d_protocol_window_report.md`