# Scientific Reports 补充表中文版浏览版

这个文件只用于自己阅读和理解。正式投稿仍使用英文 CSV/XLSX；模型名、特征名和超参数名保留英文，避免技术含义被翻译错。

## 怎么看这些表

- `Table 1/2` 是正文核心表。
- `Supplementary Table S1-S6` 是补充材料，用来支撑审稿人复查细节。
- 这一版保留所有 CSV 列，不主动隐藏 `feature_list` 等长字段；表格会比较宽，可以横向滚动查看。

## 表 1. 正文使用的核心验证结果

说明：这张表汇总论文正文里最关键的性能数字，用来快速回答“模型整体做到什么水平”。

来源文件：`tables/Table1_core_validation_results.csv`

| 验证设置 | 数据划分 | 最佳模型与特征 | 主要 R2 | MAPE(%) | 指标说明 |
| --- | --- | --- | --- | --- | --- |
| 数据集内预测 | FastCharge 五折交叉验证 | Voting Ensemble, 8 features | 0.8589 | 10.21 | R2 |
| 上限探索 | FastCharge 分层五折交叉验证 | Voting Ensemble, 8 features | 0.8964 |  | R2 |
| 公共特征源域验证 | FastCharge 五折交叉验证 | Phase2 Voting, top8 | 0.8611 | 10.17 | R2(log10) |
| 跨数据集迁移 | FastCharge 到 Severson | Random Forest, ee12 | 0.885 | 10.26 | R2(log10) |
| 双向迁移 | FastCharge 与 Severson 双向 | Random Forest, top8 | 0.8583 | 11.04 | Mean R2(log10) |
| 协议留出 | 留一协议验证 | Phase2 Voting, ee12 | 0.8512 | 9.75 | R2(log10) |
| 80 圈部署版本 | 协议-窗口留出验证 | ExtraTrees, full18 | 0.8285 | 11.79 | R2(log10) |
| 100 圈部署版本 | 协议-窗口留出验证 | ExtraTrees, top12 | 0.8321 | 11.49 | R2(log10) |


## 表 2. 最终部署版本的多随机种子稳定性

说明：这张表说明 80 圈和 100 圈两个部署模型不是靠某个随机种子碰巧跑出来的。

来源文件：`tables/Table2_deployment_stability.csv`

| 部署版本编号 | 部署版本名称 | 截止圈数 | 特征集 | 特征数 | 模型名称 | 样本数 | 协议数 | 随机种子数 | 最佳R2对应种子 | 最低R2对应种子 | 总体R2(log10)均值 | 总体R2(log10)标准差 | 总体R2(log10)最小值 | 总体R2(log10)最大值 | 总体R2(log10)范围 | 总体R2(cycles)均值 | 总体R2(cycles)标准差 | 总体R2(cycles)最小值 | 总体R2(cycles)最大值 | 总体R2(cycles)范围 | 总体MAPE均值(%) | 总体MAPE标准差(%) | 总体MAPE最小值(%) | 总体MAPE最大值(%) | 总体MAPE范围(%) | 总体中位APE均值(%) | 总体中位APE标准差(%) | 总体中位APE最小值(%) | 总体中位APE最大值(%) | 总体中位APE范围(%) | 协议平均MAPE均值(%) | 协议平均MAPE标准差(%) | 协议平均MAPE最小值(%) | 协议平均MAPE最大值(%) | 协议平均MAPE范围(%) | 协议中位MAPE均值(%) | 协议中位MAPE标准差(%) | 协议中位MAPE最小值(%) | 协议中位MAPE最大值(%) | 协议中位MAPE范围(%) | 协议最大MAPE均值(%) | 协议最大MAPE标准差(%) | 协议最大MAPE最小值(%) | 协议最大MAPE最大值(%) | 协议最大MAPE范围(%) | 全量训练R2均值 | 全量训练R2标准差 | 全量训练R2最小值 | 全量训练R2最大值 | 全量训练R2范围 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| window80_balanced | V2-80圈平衡版 | 80 | full18 | 18 | ExtraTrees | 139 | 69 | 5 | 84 | 7 | 0.8286 | 0.0004 | 0.828 | 0.8291 | 0.0011 | 0.6855 | 0.001 | 0.684 | 0.6864 | 0.0024 | 11.719 | 0.0562 | 11.631 | 11.794 | 0.1633 | 8.13 | 0.1649 | 7.908 | 8.407 | 0.4995 | 9.741 | 0.0521 | 9.68 | 9.809 | 0.1286 | 7.684 | 0.1613 | 7.455 | 7.864 | 0.4085 | 67.272 | 1.836 | 64.791 | 69.117 | 4.327 | 0.9947 | 0.0001 | 0.9946 | 0.995 | 0.0004 |
| window100_high_accuracy | V2-100圈高精度版 | 100 | top12 | 12 | ExtraTrees | 139 | 69 | 5 | 7 | 2024 | 0.8327 | 0.0011 | 0.8307 | 0.834 | 0.0033 | 0.6935 | 0.0021 | 0.6897 | 0.6957 | 0.0061 | 11.453 | 0.0282 | 11.406 | 11.485 | 0.0787 | 8.127 | 0.1208 | 7.892 | 8.228 | 0.3365 | 9.856 | 0.023 | 9.824 | 9.889 | 0.0653 | 8.244 | 0.0868 | 8.152 | 8.368 | 0.2156 | 64.013 | 1.289 | 61.93 | 65.522 | 3.592 | 0.9941 | 0.0002 | 0.9939 | 0.9944 | 0.0005 |


## 补充表 S1. 公共特征重要性

说明：这张表解释跨数据集实验为什么选择这些公共特征。

来源文件：`tables/Supplementary_Table_S1_feature_importance.csv`

| 特征名称 | 重要性 |
| --- | --- |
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
| M02_Qd_slope | 0.0118 |
| M06_IR_mean | 0.0093 |
| M04_IR_slope | 0.0092 |
| U07_dq_kurt_100_10 | 0.0085 |
| M08_Temp_var | 0.0071 |


## 补充表 S2. 候选模型配置和超参数

说明：这张表说明每个模型怎么配置、用于哪一阶段实验，是方法复现的重要依据。

来源文件：`tables/Supplementary_Table_S2_model_configurations.csv`

| 实验阶段 | 模型名称 | 估计器或流程 | preprocessing | 关键超参数 | ensemble_members | 用途 | 来源脚本 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Phase 4A/4C | Random Forest | RandomForestRegressor | None | n_estimators=450; max_depth=8; min_samples_split=2; min_samples_leaf=1; random_state=42 |  | Public-feature source validation, cross-dataset transfer and protocol holdout | phase4_cross_dataset_generalization.py |
| Phase 4A/4C/4D | ExtraTrees | ExtraTreesRegressor | None | n_estimators=850; max_depth=10; min_samples_split=2; min_samples_leaf=1; max_features=0.5; random_state=42 |  | Cross-dataset transfer, early-window testing and final deployment profiles | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |
| Phase 4A/4B/4C/4D | SVR | PowerTransformer + SVR | PowerTransformer | kernel=rbf; C=1.435; gamma=0.0484; epsilon=0.0196 |  | Candidate nonlinear baseline across public-feature and early-window experiments | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |
| Phase 4A/4C | SVR alternative | PowerTransformer + SVR | PowerTransformer | kernel=rbf; C=1.97; gamma=0.0458; epsilon=0.0092 |  | Member model in Phase2 Voting ensemble | phase4_cross_dataset_generalization.py |
| Phase 4A/4C | NuSVR | PowerTransformer + NuSVR | PowerTransformer | kernel=rbf; C=2.0; gamma=0.04; nu=0.25 |  | Member model in Phase2 Voting ensemble | phase4_cross_dataset_generalization.py |
| Phase 4A/4C | Polynomial SVR | PowerTransformer + PolynomialFeatures + SelectKBest + StandardScaler + SVR | PowerTransformer; PolynomialFeatures(degree=2); SelectKBest(k=min(feature_count,12)); StandardScaler | kernel=rbf; C=0.8; gamma=scale; epsilon=0.01 |  | Member model in Phase2 Voting ensemble | phase4_cross_dataset_generalization.py |
| Phase 4A/4C | Bagging SVR | BaggingRegressor wrapping SVR pipeline | Inherited from base SVR pipeline | n_estimators=10; max_samples=1.0; bootstrap=True; random_state=42 | Base estimator: PowerTransformer + SVR(C=1.435, gamma=0.0484, epsilon=0.0196) | Member model in SVR-based and Phase2 Voting ensembles | phase4_cross_dataset_generalization.py |
| Phase 4A/4B/4C/4D | XGBoost | XGBRegressor | None | objective=reg:squarederror; n_estimators=750; learning_rate=0.05; max_depth=4; subsample=0.75; colsample_bytree=0.82; reg_alpha=0.1; reg_lambda=1.5; random_state=42 |  | Candidate boosted-tree model and voting-ensemble member | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |
| Phase 4A/4B/4C/4D | Tree Voting | VotingRegressor | Inherited from member models | weights=[1.0, 1.3, 1.1] | Random Forest; ExtraTrees; XGBoost | Tree-ensemble candidate across transfer and early-window experiments | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |
| Phase 4A/4C | Hybrid Ensemble | VotingRegressor | Inherited from member models | weights=[1.0, 1.2, 1.0] | SVR-based vote; Tree Voting; XGBoost | Candidate hybrid ensemble in public-feature validation and protocol holdout | phase4_cross_dataset_generalization.py |
| Phase 4A/4C | Phase2 Voting | VotingRegressor | Inherited from member models | Uniform voting weights | SVR; SVR alternative; Bagging SVR; NuSVR; ExtraTrees; Polynomial SVR | Phase-2-aligned ensemble reused for source validation and protocol holdout | phase4_cross_dataset_generalization.py |
| Feature selection | Feature-ranking Random Forest | RandomForestRegressor | Sanitized numeric feature frame | n_estimators=600; random_state=42 |  | Feature importance ranking for public and early-window feature subsets | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |


## 补充表 S3. 完整跨数据集迁移结果

说明：这张表列出 FastCharge 与 Severson 两个方向的完整迁移结果，避免只展示最佳结果。

来源文件：`tables/Supplementary_Table_S3_cross_dataset_transfer_results.csv`

| 迁移方向 | 特征集 | 特征数 | 特征列表 | 模型名称 | 训练样本数 | 测试样本数 | 测试 R2(log10) | 测试 R2(cycles) | 测试 MAPE(%) | 状态 | 错误信息 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FastCharge -> Severson | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | Random Forest | 138 | 124 | 0.885 | 0.8101 | 10.264 | 正常 |  |
| FastCharge -> Severson | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | Random Forest | 138 | 124 | 0.884 | 0.8146 | 10.485 | 正常 |  |
| FastCharge -> Severson | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | Random Forest | 138 | 124 | 0.8809 | 0.8042 | 10.62 | 正常 |  |
| FastCharge -> Severson | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | Tree Voting | 138 | 124 | 0.8771 | 0.8096 | 10.826 | 正常 |  |
| FastCharge -> Severson | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | Tree Voting | 138 | 124 | 0.8769 | 0.806 | 10.974 | 正常 |  |
| FastCharge -> Severson | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | ExtraTrees | 138 | 124 | 0.8736 | 0.8093 | 11.603 | 正常 |  |
| FastCharge -> Severson | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | Tree Voting | 138 | 124 | 0.8727 | 0.8134 | 11.415 | 正常 |  |
| FastCharge -> Severson | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | ExtraTrees | 138 | 124 | 0.8681 | 0.8073 | 11.766 | 正常 |  |
| FastCharge -> Severson | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | XGBoost | 138 | 124 | 0.8608 | 0.7969 | 10.99 | 正常 |  |
| FastCharge -> Severson | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | XGBoost | 138 | 124 | 0.8604 | 0.7992 | 11.308 | 正常 |  |
| FastCharge -> Severson | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | Hybrid Ensemble | 138 | 124 | 0.8601 | 0.8099 | 11.443 | 正常 |  |
| FastCharge -> Severson | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | Hybrid Ensemble | 138 | 124 | 0.8568 | 0.7875 | 10.967 | 正常 |  |
| FastCharge -> Severson | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | XGBoost | 138 | 124 | 0.855 | 0.785 | 11.507 | 正常 |  |
| FastCharge -> Severson | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | Hybrid Ensemble | 138 | 124 | 0.8528 | 0.7897 | 11.001 | 正常 |  |
| FastCharge -> Severson | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | ExtraTrees | 138 | 124 | 0.8527 | 0.8043 | 13.087 | 正常 |  |
| FastCharge -> Severson | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | Random Forest | 138 | 124 | 0.8518 | 0.7883 | 12.329 | 正常 |  |
| FastCharge -> Severson | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | Tree Voting | 138 | 124 | 0.8471 | 0.7843 | 12.944 | 正常 |  |
| FastCharge -> Severson | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | XGBoost | 138 | 124 | 0.8337 | 0.7678 | 12.626 | 正常 |  |
| FastCharge -> Severson | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | Hybrid Ensemble | 138 | 124 | 0.8334 | 0.7715 | 12.606 | 正常 |  |
| FastCharge -> Severson | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | ExtraTrees | 138 | 124 | 0.8234 | 0.7705 | 14.729 | 正常 |  |
| FastCharge -> Severson | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | Phase2 Voting | 138 | 124 | 0.7995 | 0.7519 | 13.397 | 正常 |  |
| FastCharge -> Severson | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | Phase2 Voting | 138 | 124 | 0.7994 | 0.7901 | 13.088 | 正常 |  |
| FastCharge -> Severson | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | Phase2 Voting | 138 | 124 | 0.7792 | 0.7429 | 13.844 | 正常 |  |
| FastCharge -> Severson | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | Phase2 Voting | 138 | 124 | 0.7626 | 0.7388 | 14.233 | 正常 |  |
| FastCharge -> Severson | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | SVR | 138 | 124 | 0.7468 | 0.7678 | 15.256 | 正常 |  |
| FastCharge -> Severson | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | SVR | 138 | 124 | 0.6882 | 0.6831 | 16.998 | 正常 |  |
| FastCharge -> Severson | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | SVR | 138 | 124 | 0.6348 | 0.6512 | 18.708 | 正常 |  |
| FastCharge -> Severson | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | SVR | 138 | 124 | 0.5619 | 0.6319 | 21.098 | 正常 |  |
| Severson -> FastCharge | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | Random Forest | 124 | 138 | 0.8358 | 0.7385 | 11.467 | 正常 |  |
| Severson -> FastCharge | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | Hybrid Ensemble | 124 | 138 | 0.8324 | 0.7668 | 11.847 | 正常 |  |
| Severson -> FastCharge | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | Tree Voting | 124 | 138 | 0.8288 | 0.7405 | 11.72 | 正常 |  |
| Severson -> FastCharge | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | Tree Voting | 124 | 138 | 0.824 | 0.735 | 12.223 | 正常 |  |
| Severson -> FastCharge | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | XGBoost | 124 | 138 | 0.8238 | 0.7622 | 12.16 | 正常 |  |
| Severson -> FastCharge | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | XGBoost | 124 | 138 | 0.8221 | 0.7657 | 12.088 | 正常 |  |
| Severson -> FastCharge | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | Tree Voting | 124 | 138 | 0.8191 | 0.7345 | 12.399 | 正常 |  |
| Severson -> FastCharge | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | XGBoost | 124 | 138 | 0.8153 | 0.714 | 12.437 | 正常 |  |
| Severson -> FastCharge | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | Random Forest | 124 | 138 | 0.8147 | 0.7399 | 12.816 | 正常 |  |
| Severson -> FastCharge | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | Random Forest | 124 | 138 | 0.8093 | 0.7331 | 13.233 | 正常 |  |
| Severson -> FastCharge | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | ExtraTrees | 124 | 138 | 0.7998 | 0.7071 | 12.662 | 正常 |  |
| Severson -> FastCharge | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | ExtraTrees | 124 | 138 | 0.7951 | 0.6802 | 12.749 | 正常 |  |
| Severson -> FastCharge | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | ExtraTrees | 124 | 138 | 0.7782 | 0.6623 | 13.606 | 正常 |  |
| Severson -> FastCharge | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | Tree Voting | 124 | 138 | 0.7748 | 0.6752 | 13.391 | 正常 |  |
| Severson -> FastCharge | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | XGBoost | 124 | 138 | 0.7664 | 0.6355 | 12.63 | 正常 |  |
| Severson -> FastCharge | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | Random Forest | 124 | 138 | 0.7627 | 0.6871 | 14.289 | 正常 |  |
| Severson -> FastCharge | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | Phase2 Voting | 124 | 138 | 0.7573 | 0.7236 | 13.789 | 正常 |  |
| Severson -> FastCharge | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | ExtraTrees | 124 | 138 | 0.7346 | 0.6482 | 14.798 | 正常 |  |
| Severson -> FastCharge | top8 | 8 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10 | SVR | 124 | 138 | 0.6354 | 0.6703 | 17.538 | 正常 |  |
| Severson -> FastCharge | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | SVR | 124 | 138 | 0.2475 | 0.1746 | 25.776 | 正常 |  |
| Severson -> FastCharge | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | SVR | 124 | 138 | 0.1295 | 0.0101 | 26.876 | 正常 |  |
| Severson -> FastCharge | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | SVR | 124 | 138 | 0.068 | -0.0047 | 26.155 | 正常 |  |
| Severson -> FastCharge | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | Hybrid Ensemble | 124 | 138 |  |  |  | failed | Input X contains infinity or a value too large for dtype('float64'). |
| Severson -> FastCharge | base10 | 10 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 | Phase2 Voting | 124 | 138 |  |  |  | failed | Input X contains infinity or a value too large for dtype('float64'). |
| Severson -> FastCharge | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | Hybrid Ensemble | 124 | 138 |  |  |  | failed | Input X contains infinity or a value too large for dtype('float64'). |
| Severson -> FastCharge | ee12 | 12 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean | Phase2 Voting | 124 | 138 |  |  |  | failed | Input X contains infinity or a value too large for dtype('float64'). |
| Severson -> FastCharge | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | Hybrid Ensemble | 124 | 138 |  |  |  | failed | Input X contains infinity or a value too large for dtype('float64'). |
| Severson -> FastCharge | top10 | 10 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, U01_dq_var_100_2, M01_dQ_100_10, U06_dq_skew_100_10, M05_ChgTime_slope | Phase2 Voting | 124 | 138 |  |  |  | failed | Input X contains infinity or a value too large for dtype('float64'). |


## 补充表 S4. 完整留一协议模型汇总

说明：这张表支持“模型能外推到未见充电协议”的结论。

来源文件：`tables/Supplementary_Table_S4_protocol_holdout_summary.csv`

| 特征集 | 模型名称 | 特征选择策略 | 特征数 | 样本数 | 协议数 | 总体 R2(log10) | 总体 R2(cycles) | 总体 MAPE(%) | 总体中位APE(%) | 可计算协议R2数量 | 协议R2(log10)均值 | 协议R2(log10)中位数 | 协议MAPE均值(%) | 协议MAPE中位数(%) | 协议MAPE最大值(%) | 特征列表示例 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ee12 | Phase2 Voting | fixed | 12 | 138 | 68 | 0.8512 | 0.795 | 9.746 | 7.3 | 28 | -145.336 | -1.278 | 8.526 | 7.962 | 53.252 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean |
| ee12 | SVR | fixed | 12 | 138 | 68 | 0.8391 | 0.807 | 10.394 | 7.797 | 28 | -228.720 | -1.085 | 9.018 | 8.018 | 61.979 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean |
| top8 | Phase2 Voting | train_only_selected | 8 | 138 | 68 | 0.8289 | 0.7269 | 10.751 | 7.727 | 28 | -72.397 | -0.9264 | 8.436 | 7.223 | 51.567 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope |
| top8 | SVR | train_only_selected | 8 | 138 | 68 | 0.8248 | 0.7297 | 10.859 | 6.627 | 28 | -104.095 | -0.6629 | 8.358 | 6.631 | 52.915 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope |
| ee12 | Hybrid Ensemble | fixed | 12 | 138 | 68 | 0.8224 | 0.7205 | 11.257 | 8.039 | 28 | -93.972 | -1.703 | 9.161 | 8.141 | 50.412 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean |
| top8 | Hybrid Ensemble | train_only_selected | 8 | 138 | 68 | 0.8096 | 0.689 | 11.542 | 7.912 | 28 | -80.928 | -1.74 | 8.987 | 7.483 | 52.742 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope |
| ee12 | Tree Voting | fixed | 12 | 138 | 68 | 0.8038 | 0.6756 | 12.072 | 8.151 | 28 | -76.54 | -1.82 | 9.437 | 8.389 | 49.5 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean |
| base10 | Phase2 Voting | fixed | 10 | 138 | 68 | 0.8026 | 0.7451 | 12.006 | 8.532 | 28 | -68.15 | -0.643 | 10.146 | 8.417 | 70.513 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 |
| ee12 | ExtraTrees | fixed | 12 | 138 | 68 | 0.8011 | 0.6633 | 12.101 | 8.115 | 28 | -48.154 | -1.276 | 9.253 | 7.748 | 50.432 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean |
| ee12 | XGBoost | fixed | 12 | 138 | 68 | 0.7962 | 0.6903 | 12.708 | 9.663 | 28 | -111.437 | -1.781 | 10.658 | 9.671 | 48.696 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean |
| top8 | Tree Voting | train_only_selected | 8 | 138 | 68 | 0.7962 | 0.66 | 12.12 | 7.706 | 28 | -64.223 | -1.868 | 9.249 | 7.405 | 55.704 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope |
| top8 | ExtraTrees | train_only_selected | 8 | 138 | 68 | 0.7953 | 0.6469 | 12.09 | 7.838 | 28 | -36.838 | -1.158 | 8.933 | 7.361 | 55.08 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope |
| top10 | Tree Voting | train_only_selected | 10 | 138 | 68 | 0.7936 | 0.6587 | 12.096 | 7.932 | 28 | -65.841 | -1.537 | 9.212 | 7.117 | 54.825 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope, U06_dq_skew_100_10, M02_Qd_slope |
| top10 | ExtraTrees | train_only_selected | 10 | 138 | 68 | 0.7919 | 0.6459 | 12.249 | 7.741 | 28 | -43.53 | -1.486 | 9.19 | 6.821 | 54.079 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope, U06_dq_skew_100_10, M02_Qd_slope |
| ee12 | Random Forest | fixed | 12 | 138 | 68 | 0.7904 | 0.6474 | 12.598 | 8.37 | 28 | -95.251 | -1.725 | 9.54 | 8.236 | 54.813 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10, M03_EE_slope, M07_EE_mean |
| base10 | Hybrid Ensemble | fixed | 10 | 138 | 68 | 0.7893 | 0.6895 | 12.533 | 9.235 | 28 | -46.757 | -1.059 | 9.831 | 7.778 | 57.587 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 |
| top10 | XGBoost | train_only_selected | 10 | 138 | 68 | 0.7842 | 0.6667 | 12.506 | 8.439 | 28 | -121.743 | -1.559 | 10.076 | 7.971 | 56.003 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope, U06_dq_skew_100_10, M02_Qd_slope |
| top10 | Hybrid Ensemble | train_only_selected | 10 | 138 | 68 | 0.7841 | 0.6489 | 11.682 | 8.414 | 28 | -77.731 | -1.276 | 8.96 | 7.082 | 57.014 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope, U06_dq_skew_100_10, M02_Qd_slope |
| base10 | SVR | fixed | 10 | 138 | 68 | 0.7841 | 0.7527 | 12.139 | 7.732 | 28 | -77.281 | -1.07 | 10.167 | 7.655 | 83.928 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 |
| top8 | Random Forest | train_only_selected | 8 | 138 | 68 | 0.7839 | 0.6414 | 12.694 | 8.425 | 28 | -70.166 | -2.04 | 9.49 | 6.893 | 61.867 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope |
| top8 | XGBoost | train_only_selected | 8 | 138 | 68 | 0.7837 | 0.6597 | 12.603 | 8.288 | 28 | -133.643 | -1.596 | 10.187 | 8.472 | 51.396 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope |
| top10 | Random Forest | train_only_selected | 10 | 138 | 68 | 0.7794 | 0.6357 | 12.876 | 8.125 | 28 | -65.496 | -1.93 | 9.682 | 6.687 | 58.134 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope, U06_dq_skew_100_10, M02_Qd_slope |
| base10 | Tree Voting | fixed | 10 | 138 | 68 | 0.771 | 0.6463 | 13.367 | 9.778 | 28 | -42.936 | -1.455 | 10.238 | 8.461 | 54.338 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 |
| base10 | XGBoost | fixed | 10 | 138 | 68 | 0.7654 | 0.6568 | 13.385 | 9.443 | 28 | -60.258 | -1.266 | 10.49 | 8.842 | 52.075 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 |
| base10 | ExtraTrees | fixed | 10 | 138 | 68 | 0.764 | 0.6304 | 13.552 | 9.625 | 28 | -45.108 | -1.531 | 10.51 | 8.696 | 56.169 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 |
| base10 | Random Forest | fixed | 10 | 138 | 68 | 0.7522 | 0.6122 | 14.153 | 10.01 | 28 | -42.996 | -2.307 | 10.979 | 9.093 | 59.199 | M01_dQ_100_10, M02_Qd_slope, M04_IR_slope, M05_ChgTime_slope, M08_Temp_var, U01_dq_var_100_2, U02_dq_min_100_2, U03_dq_skew, U04_dq_var_100_10, U05_dq_min_100_10 |
| top10 | Phase2 Voting | train_only_selected | 10 | 138 | 68 | 0.735 | 0.5965 | 10.943 | 7.214 | 28 | -73.034 | -0.4325 | 8.454 | 7.179 | 57.476 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope, U06_dq_skew_100_10, M02_Qd_slope |
| top10 | SVR | train_only_selected | 10 | 138 | 68 | 0.6537 | 0.5308 | 11.581 | 6.742 | 28 | -90.634 | -1.214 | 8.893 | 6.776 | 64.67 | U05_dq_min_100_10, M03_EE_slope, M07_EE_mean, U02_dq_min_100_2, U04_dq_var_100_10, U03_dq_skew, M01_dQ_100_10, M05_ChgTime_slope, U06_dq_skew_100_10, M02_Qd_slope |


## 补充表 S5. 早周期窗口跨数据集迁移汇总

说明：这张表展示从 5 圈到 100 圈时，跨数据集迁移性能如何变化。

来源文件：`tables/Supplementary_Table_S5_early_window_transfer.csv`

| 截止圈数 | FastCharge 样本数 | Severson 样本数 | 源域最佳模型 | 源域最佳特征集 | 源域最佳 R2(log10) | 源域最佳 MAPE(%) | FastCharge到Severson最佳模型 | FastCharge到Severson最佳特征集 | FastCharge到Severson R2(log10) | FastCharge到Severson MAPE(%) | Severson到FastCharge最佳模型 | Severson到FastCharge最佳特征集 | Severson到FastCharge R2(log10) | Severson到FastCharge MAPE(%) | 双向最佳模型 | 双向最佳特征集 | 双向平均 R2(log10) | 双向最低 R2(log10) | 双向平均 MAPE(%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 139 | 124 | XGBoost | top8 | 0.7126 | 15.911 | Random Forest | full18 | 0.6473 | 22.701 | Random Forest | top12 | 0.7261 | 13.549 | Random Forest | top12 | 0.6864 | 0.6466 | 18.219 |
| 10 | 139 | 124 | SVR | top8 | 0.7553 | 14.725 | Random Forest | full18 | 0.7557 | 16.773 | Tree Voting | top8 | 0.8015 | 12.155 | Tree Voting | top12 | 0.7579 | 0.7474 | 15.687 |
| 20 | 139 | 124 | Tree Voting | full18 | 0.7729 | 14.472 | Random Forest | top8 | 0.8371 | 12.925 | Tree Voting | full18 | 0.8355 | 11.626 | Tree Voting | full18 | 0.8271 | 0.8186 | 12.848 |
| 50 | 139 | 124 | Tree Voting | top8 | 0.8328 | 12.278 | SVR | full18 | 0.8827 | 12.001 | XGBoost | full18 | 0.8492 | 10.469 | XGBoost | full18 | 0.8558 | 0.8492 | 10.909 |
| 80 | 139 | 124 | ExtraTrees | top8 | 0.8669 | 11.126 | ExtraTrees | top12 | 0.9022 | 9.004 | ExtraTrees | top12 | 0.8994 | 9.119 | ExtraTrees | top12 | 0.9008 | 0.8994 | 9.061 |
| 100 | 139 | 124 | ExtraTrees | top8 | 0.8639 | 11.21 | ExtraTrees | full18 | 0.905 | 8.793 | Tree Voting | top12 | 0.8973 | 9.536 | Tree Voting | top12 | 0.899 | 0.8973 | 9.214 |


## 补充表 S6. 协议-窗口留出汇总与部署窗口选择

说明：这张表支撑为什么最终选择 80 圈平衡版和 100 圈高精度版。

来源文件：`tables/Supplementary_Table_S6_protocol_window_summary.csv`

| 截止圈数 | 样本数 | 协议数 | 总体最佳模型 | 总体最佳特征集 | 总体最佳 R2(log10) | 总体最佳 R2(cycles) | 总体最佳 MAPE(%) | 总体最佳协议平均MAPE(%) | 总体最佳协议中位MAPE(%) | 稳健最佳模型 | 稳健最佳特征集 | 稳健最佳 R2(log10) | 稳健最佳 R2(cycles) | 稳健最佳 MAPE(%) | 稳健最佳协议平均MAPE(%) | 稳健最佳协议中位MAPE(%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 139 | 69 | SVR | top8 | 0.6865 | 0.5497 | 15.848 | 14.216 | 11.1 | ExtraTrees | full18 | 0.5766 | 0.4611 | 18.559 | 15.651 | 8.51 |
| 10 | 139 | 69 | SVR | top8 | 0.695 | 0.565 | 16.448 | 14.859 | 11.549 | Tree Voting | full18 | 0.6488 | 0.4894 | 17.658 | 15.516 | 10.592 |
| 20 | 139 | 69 | Tree Voting | full18 | 0.7138 | 0.5614 | 16.119 | 14.18 | 12.691 | SVR | full18 | 0.6591 | 0.5311 | 17.229 | 15.667 | 10.557 |
| 50 | 139 | 69 | ExtraTrees | top12 | 0.7547 | 0.5884 | 14.171 | 11.052 | 8.675 | Tree Voting | top12 | 0.7531 | 0.5955 | 13.933 | 11.265 | 7.966 |
| 80 | 139 | 69 | ExtraTrees | full18 | 0.8285 | 0.6861 | 11.794 | 9.809 | 7.864 | Random Forest | top8 | 0.7905 | 0.6536 | 13.289 | 11.231 | 7.334 |
| 100 | 139 | 69 | ExtraTrees | top12 | 0.8321 | 0.6937 | 11.488 | 9.842 | 8.381 | Tree Voting | full18 | 0.8319 | 0.7071 | 11.486 | 10.306 | 7.64 |

