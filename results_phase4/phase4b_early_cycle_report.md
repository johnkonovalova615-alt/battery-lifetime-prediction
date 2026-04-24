# 第四阶段 B 报告：早期圈数极限验证

- 生成时间：`2026-04-24 13:47:28`
- 评估窗口：`5, 10, 20, 50, 80, 100`
- 前缀公共特征池维度：`18`

## 1. 问题定义

本阶段希望回答：只使用前若干圈数据时，寿命预测性能如何变化，以及最早从第几圈开始进入相对稳定区间。

为了给出一个明确口径，本报告把 `R2(log10) >= 0.80` 视为“已经进入可靠区间”的经验阈值。

## 2. 窗口汇总结果

| 结束圈数 | FastCharge样本数 | Severson样本数 | 源域最优模型 | 源域特征集 | 源域R2(log10) | F->S最优模型 | F->S特征集 | F->S R2(log10) | 双向最优模型 | 双向特征集 | 双向平均R2(log10) | 双向最小R2(log10) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 5 | 139 | 124 | XGBoost | top8 | 0.7126 | Random Forest | full18 | 0.6473 | Random Forest | top12 | 0.6864 | 0.6466 |
| 10 | 139 | 124 | SVR | top8 | 0.7553 | Random Forest | full18 | 0.7557 | Tree Voting | top12 | 0.7579 | 0.7474 |
| 20 | 139 | 124 | Tree Voting | full18 | 0.7729 | Random Forest | top8 | 0.8371 | Tree Voting | full18 | 0.8271 | 0.8186 |
| 50 | 139 | 124 | Tree Voting | top8 | 0.8328 | SVR | full18 | 0.8827 | XGBoost | full18 | 0.8558 | 0.8492 |
| 80 | 139 | 124 | ExtraTrees | top8 | 0.8669 | ExtraTrees | top12 | 0.9022 | ExtraTrees | top12 | 0.9008 | 0.8994 |
| 100 | 139 | 124 | ExtraTrees | top8 | 0.8639 | ExtraTrees | full18 | 0.9050 | Tree Voting | top12 | 0.8990 | 0.8973 |

## 3. 最早达到稳定区间的窗口

- 源域最优结果首次达到 `R2(log10) >= 0.80` 的窗口：`50`
- 源域最优结果首次达到 `R2(log10) >= 0.85` 的窗口：`80`
- 双向迁移最小值首次达到 `R2(log10) >= 0.80` 的窗口：`20`

## 4. 结论

- 源域最强窗口出现在 `80` 圈，`ExtraTrees @ top8`，`R2(log10)=0.8669`。
- `FastCharge -> Severson` 最强窗口出现在 `100` 圈，`ExtraTrees @ full18`，`R2(log10)=0.9050`。
- 双向最稳窗口出现在 `80` 圈，`ExtraTrees @ top12`，`avg R2(log10)=0.9008`，`min R2(log10)=0.8994`。

## 5. 输出文件

- `results_phase4\phase4b_source_cv_detailed.csv`
- `results_phase4\phase4b_transfer_detailed.csv`
- `results_phase4\phase4b_summary.csv`
- `results_phase4\phase4b_early_cycle_report.md`
- `results_phase4\phase4b_features`