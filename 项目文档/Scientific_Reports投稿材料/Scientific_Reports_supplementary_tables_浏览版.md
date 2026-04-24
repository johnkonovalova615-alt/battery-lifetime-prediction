# Scientific Reports 补充表浏览版

这个文件用于在 VS Code 中直接查看补充表内容。正式数据文件仍以同目录下的 CSV 和 Excel 工作簿为准。

## 文件说明

- Excel 工作簿：`Scientific_Reports_supplementary_tables.xlsx`
- 独立 CSV：`tables/` 目录下的 `Table1/2` 与 `Supplementary_Table_S1-S6`
- 浏览版说明：为避免 Markdown 表格过宽，部分宽表隐藏了 `feature_list` 等超长列；完整列保留在 CSV 中。

## Table 1. Core validation results used in the manuscript

来源文件：`tables/Table1_core_validation_results.csv`

| validation_setting | split | best_model_feature | primary_r2 | mape_percent | metric_note |
| --- | --- | --- | --- | --- | --- |
| Within-dataset prediction | FastCharge five-fold CV | Voting Ensemble, 8 features | 0.8589 | 10.21 | R2 |
| Upper-bound exploration | FastCharge stratified five-fold CV | Voting Ensemble, 8 features | 0.8964 |  | R2 |
| Public-feature source validation | FastCharge five-fold CV | Phase2 Voting, top8 | 0.8611 | 10.17 | R2(log10) |
| Cross-dataset transfer | FastCharge to Severson | Random Forest, ee12 | 0.885 | 10.26 | R2(log10) |
| Bidirectional transfer | FastCharge <-> Severson | Random Forest, top8 | 0.8583 | 11.04 | Mean R2(log10) |
| Protocol holdout | Leave-one-protocol-out | Phase2 Voting, ee12 | 0.8512 | 9.75 | R2(log10) |
| Deployment 80 cycles | Protocol-by-window holdout | ExtraTrees, full18 | 0.8285 | 11.79 | R2(log10) |
| Deployment 100 cycles | Protocol-by-window holdout | ExtraTrees, top12 | 0.8321 | 11.49 | R2(log10) |


## Table 2. Multi-seed stability of the final deployment profiles

来源文件：`tables/Table2_deployment_stability.csv`

| profile_key | display_name | window_end_cycle | feature_set_name | model_name | r2_log10_mean | r2_log10_std | mape_percent_mean | mape_percent_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| window80_balanced | V2-80圈平衡版 | 80 | full18 | ExtraTrees |  |  |  |  |
| window100_high_accuracy | V2-100圈高精度版 | 100 | top12 | ExtraTrees |  |  |  |  |


## Supplementary Table S1. Public feature importance

来源文件：`tables/Supplementary_Table_S1_feature_importance.csv`

| feature_name | importance |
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


## Supplementary Table S2. Candidate model configurations and hyperparameter settings

来源文件：`tables/Supplementary_Table_S2_model_configurations.csv`

| stage | model_name | estimator_or_pipeline | key_hyperparameters | used_for | source_script |
| --- | --- | --- | --- | --- | --- |
| Phase 4A/4C | Random Forest | RandomForestRegressor | n_estimators=450; max_depth=8; min_samples_split=2; min_samples_leaf=1; rando... | Public-feature source validation, cross-dataset transfer and protocol holdout | phase4_cross_dataset_generalization.py |
| Phase 4A/4C/4D | ExtraTrees | ExtraTreesRegressor | n_estimators=850; max_depth=10; min_samples_split=2; min_samples_leaf=1; max_... | Cross-dataset transfer, early-window testing and final deployment profiles | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |
| Phase 4A/4B/4C/4D | SVR | PowerTransformer + SVR | kernel=rbf; C=1.435; gamma=0.0484; epsilon=0.0196 | Candidate nonlinear baseline across public-feature and early-window experiments | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |
| Phase 4A/4C | SVR alternative | PowerTransformer + SVR | kernel=rbf; C=1.97; gamma=0.0458; epsilon=0.0092 | Member model in Phase2 Voting ensemble | phase4_cross_dataset_generalization.py |
| Phase 4A/4C | NuSVR | PowerTransformer + NuSVR | kernel=rbf; C=2.0; gamma=0.04; nu=0.25 | Member model in Phase2 Voting ensemble | phase4_cross_dataset_generalization.py |
| Phase 4A/4C | Polynomial SVR | PowerTransformer + PolynomialFeatures + SelectKBest + StandardScaler + SVR | kernel=rbf; C=0.8; gamma=scale; epsilon=0.01 | Member model in Phase2 Voting ensemble | phase4_cross_dataset_generalization.py |
| Phase 4A/4C | Bagging SVR | BaggingRegressor wrapping SVR pipeline | n_estimators=10; max_samples=1.0; bootstrap=True; random_state=42 | Member model in SVR-based and Phase2 Voting ensembles | phase4_cross_dataset_generalization.py |
| Phase 4A/4B/4C/4D | XGBoost | XGBRegressor | objective=reg:squarederror; n_estimators=750; learning_rate=0.05; max_depth=4... | Candidate boosted-tree model and voting-ensemble member | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |
| Phase 4A/4B/4C/4D | Tree Voting | VotingRegressor | weights=[1.0, 1.3, 1.1] | Tree-ensemble candidate across transfer and early-window experiments | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |
| Phase 4A/4C | Hybrid Ensemble | VotingRegressor | weights=[1.0, 1.2, 1.0] | Candidate hybrid ensemble in public-feature validation and protocol holdout | phase4_cross_dataset_generalization.py |
| Phase 4A/4C | Phase2 Voting | VotingRegressor | Uniform voting weights | Phase-2-aligned ensemble reused for source validation and protocol holdout | phase4_cross_dataset_generalization.py |
| Feature selection | Feature-ranking Random Forest | RandomForestRegressor | n_estimators=600; random_state=42 | Feature importance ranking for public and early-window feature subsets | phase4_cross_dataset_generalization.py; phase4b_early_cycle_limits.py |


## Supplementary Table S3. Full cross-dataset transfer results

来源文件：`tables/Supplementary_Table_S3_cross_dataset_transfer_results.csv`

| direction | feature_set_name | feature_count | model_name | train_samples | test_samples | r2_log10_test | r2_cycles_test | mape_percent_test | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FastCharge -> Severson | ee12 | 12 | Random Forest | 138 | 124 | 0.885 | 0.8101 | 10.264 | ok |
| FastCharge -> Severson | top10 | 10 | Random Forest | 138 | 124 | 0.884 | 0.8146 | 10.485 | ok |
| FastCharge -> Severson | top8 | 8 | Random Forest | 138 | 124 | 0.8809 | 0.8042 | 10.62 | ok |
| FastCharge -> Severson | ee12 | 12 | Tree Voting | 138 | 124 | 0.8771 | 0.8096 | 10.826 | ok |
| FastCharge -> Severson | top8 | 8 | Tree Voting | 138 | 124 | 0.8769 | 0.806 | 10.974 | ok |
| FastCharge -> Severson | top8 | 8 | ExtraTrees | 138 | 124 | 0.8736 | 0.8093 | 11.603 | ok |
| FastCharge -> Severson | top10 | 10 | Tree Voting | 138 | 124 | 0.8727 | 0.8134 | 11.415 | ok |
| FastCharge -> Severson | ee12 | 12 | ExtraTrees | 138 | 124 | 0.8681 | 0.8073 | 11.766 | ok |
| FastCharge -> Severson | ee12 | 12 | XGBoost | 138 | 124 | 0.8608 | 0.7969 | 10.99 | ok |
| FastCharge -> Severson | top10 | 10 | XGBoost | 138 | 124 | 0.8604 | 0.7992 | 11.308 | ok |
| FastCharge -> Severson | top10 | 10 | Hybrid Ensemble | 138 | 124 | 0.8601 | 0.8099 | 11.443 | ok |
| FastCharge -> Severson | top8 | 8 | Hybrid Ensemble | 138 | 124 | 0.8568 | 0.7875 | 10.967 | ok |
| FastCharge -> Severson | top8 | 8 | XGBoost | 138 | 124 | 0.855 | 0.785 | 11.507 | ok |
| FastCharge -> Severson | ee12 | 12 | Hybrid Ensemble | 138 | 124 | 0.8528 | 0.7897 | 11.001 | ok |
| FastCharge -> Severson | top10 | 10 | ExtraTrees | 138 | 124 | 0.8527 | 0.8043 | 13.087 | ok |
| FastCharge -> Severson | base10 | 10 | Random Forest | 138 | 124 | 0.8518 | 0.7883 | 12.329 | ok |
| FastCharge -> Severson | base10 | 10 | Tree Voting | 138 | 124 | 0.8471 | 0.7843 | 12.944 | ok |
| FastCharge -> Severson | base10 | 10 | XGBoost | 138 | 124 | 0.8337 | 0.7678 | 12.626 | ok |
| FastCharge -> Severson | base10 | 10 | Hybrid Ensemble | 138 | 124 | 0.8334 | 0.7715 | 12.606 | ok |
| FastCharge -> Severson | base10 | 10 | ExtraTrees | 138 | 124 | 0.8234 | 0.7705 | 14.729 | ok |
| FastCharge -> Severson | top8 | 8 | Phase2 Voting | 138 | 124 | 0.7995 | 0.7519 | 13.397 | ok |
| FastCharge -> Severson | top10 | 10 | Phase2 Voting | 138 | 124 | 0.7994 | 0.7901 | 13.088 | ok |
| FastCharge -> Severson | base10 | 10 | Phase2 Voting | 138 | 124 | 0.7792 | 0.7429 | 13.844 | ok |
| FastCharge -> Severson | ee12 | 12 | Phase2 Voting | 138 | 124 | 0.7626 | 0.7388 | 14.233 | ok |
| FastCharge -> Severson | top10 | 10 | SVR | 138 | 124 | 0.7468 | 0.7678 | 15.256 | ok |
| FastCharge -> Severson | base10 | 10 | SVR | 138 | 124 | 0.6882 | 0.6831 | 16.998 | ok |
| FastCharge -> Severson | ee12 | 12 | SVR | 138 | 124 | 0.6348 | 0.6512 | 18.708 | ok |
| FastCharge -> Severson | top8 | 8 | SVR | 138 | 124 | 0.5619 | 0.6319 | 21.098 | ok |
| Severson -> FastCharge | top8 | 8 | Random Forest | 124 | 138 | 0.8358 | 0.7385 | 11.467 | ok |
| Severson -> FastCharge | top8 | 8 | Hybrid Ensemble | 124 | 138 | 0.8324 | 0.7668 | 11.847 | ok |
| Severson -> FastCharge | top8 | 8 | Tree Voting | 124 | 138 | 0.8288 | 0.7405 | 11.72 | ok |
| Severson -> FastCharge | ee12 | 12 | Tree Voting | 124 | 138 | 0.824 | 0.735 | 12.223 | ok |
| Severson -> FastCharge | top8 | 8 | XGBoost | 124 | 138 | 0.8238 | 0.7622 | 12.16 | ok |
| Severson -> FastCharge | top10 | 10 | XGBoost | 124 | 138 | 0.8221 | 0.7657 | 12.088 | ok |
| Severson -> FastCharge | top10 | 10 | Tree Voting | 124 | 138 | 0.8191 | 0.7345 | 12.399 | ok |
| Severson -> FastCharge | ee12 | 12 | XGBoost | 124 | 138 | 0.8153 | 0.714 | 12.437 | ok |
| Severson -> FastCharge | ee12 | 12 | Random Forest | 124 | 138 | 0.8147 | 0.7399 | 12.816 | ok |
| Severson -> FastCharge | top10 | 10 | Random Forest | 124 | 138 | 0.8093 | 0.7331 | 13.233 | ok |
| Severson -> FastCharge | ee12 | 12 | ExtraTrees | 124 | 138 | 0.7998 | 0.7071 | 12.662 | ok |
| Severson -> FastCharge | top8 | 8 | ExtraTrees | 124 | 138 | 0.7951 | 0.6802 | 12.749 | ok |
| Severson -> FastCharge | top10 | 10 | ExtraTrees | 124 | 138 | 0.7782 | 0.6623 | 13.606 | ok |
| Severson -> FastCharge | base10 | 10 | Tree Voting | 124 | 138 | 0.7748 | 0.6752 | 13.391 | ok |
| Severson -> FastCharge | base10 | 10 | XGBoost | 124 | 138 | 0.7664 | 0.6355 | 12.63 | ok |
| Severson -> FastCharge | base10 | 10 | Random Forest | 124 | 138 | 0.7627 | 0.6871 | 14.289 | ok |
| Severson -> FastCharge | top8 | 8 | Phase2 Voting | 124 | 138 | 0.7573 | 0.7236 | 13.789 | ok |
| Severson -> FastCharge | base10 | 10 | ExtraTrees | 124 | 138 | 0.7346 | 0.6482 | 14.798 | ok |
| Severson -> FastCharge | top8 | 8 | SVR | 124 | 138 | 0.6354 | 0.6703 | 17.538 | ok |
| Severson -> FastCharge | base10 | 10 | SVR | 124 | 138 | 0.2475 | 0.1746 | 25.776 | ok |
| Severson -> FastCharge | top10 | 10 | SVR | 124 | 138 | 0.1295 | 0.0101 | 26.876 | ok |
| Severson -> FastCharge | ee12 | 12 | SVR | 124 | 138 | 0.068 | -0.0047 | 26.155 | ok |
| Severson -> FastCharge | base10 | 10 | Hybrid Ensemble | 124 | 138 |  |  |  | failed |
| Severson -> FastCharge | base10 | 10 | Phase2 Voting | 124 | 138 |  |  |  | failed |
| Severson -> FastCharge | ee12 | 12 | Hybrid Ensemble | 124 | 138 |  |  |  | failed |
| Severson -> FastCharge | ee12 | 12 | Phase2 Voting | 124 | 138 |  |  |  | failed |
| Severson -> FastCharge | top10 | 10 | Hybrid Ensemble | 124 | 138 |  |  |  | failed |
| Severson -> FastCharge | top10 | 10 | Phase2 Voting | 124 | 138 |  |  |  | failed |


## Supplementary Table S4. Full leave-one-protocol-out model summary

来源文件：`tables/Supplementary_Table_S4_protocol_holdout_summary.csv`

| feature_set_name | model_name | feature_policy | feature_count | sample_count | protocol_count | pooled_r2_log10 | pooled_r2_cycles | pooled_mape_percent | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ee12 | Phase2 Voting | fixed | 12 | 138 | 68 | 0.8512 | 0.795 | 9.746 |  |
| ee12 | SVR | fixed | 12 | 138 | 68 | 0.8391 | 0.807 | 10.394 |  |
| top8 | Phase2 Voting | train_only_selected | 8 | 138 | 68 | 0.8289 | 0.7269 | 10.751 |  |
| top8 | SVR | train_only_selected | 8 | 138 | 68 | 0.8248 | 0.7297 | 10.859 |  |
| ee12 | Hybrid Ensemble | fixed | 12 | 138 | 68 | 0.8224 | 0.7205 | 11.257 |  |
| top8 | Hybrid Ensemble | train_only_selected | 8 | 138 | 68 | 0.8096 | 0.689 | 11.542 |  |
| ee12 | Tree Voting | fixed | 12 | 138 | 68 | 0.8038 | 0.6756 | 12.072 |  |
| base10 | Phase2 Voting | fixed | 10 | 138 | 68 | 0.8026 | 0.7451 | 12.006 |  |
| ee12 | ExtraTrees | fixed | 12 | 138 | 68 | 0.8011 | 0.6633 | 12.101 |  |
| ee12 | XGBoost | fixed | 12 | 138 | 68 | 0.7962 | 0.6903 | 12.708 |  |
| top8 | Tree Voting | train_only_selected | 8 | 138 | 68 | 0.7962 | 0.66 | 12.12 |  |
| top8 | ExtraTrees | train_only_selected | 8 | 138 | 68 | 0.7953 | 0.6469 | 12.09 |  |
| top10 | Tree Voting | train_only_selected | 10 | 138 | 68 | 0.7936 | 0.6587 | 12.096 |  |
| top10 | ExtraTrees | train_only_selected | 10 | 138 | 68 | 0.7919 | 0.6459 | 12.249 |  |
| ee12 | Random Forest | fixed | 12 | 138 | 68 | 0.7904 | 0.6474 | 12.598 |  |
| base10 | Hybrid Ensemble | fixed | 10 | 138 | 68 | 0.7893 | 0.6895 | 12.533 |  |
| top10 | XGBoost | train_only_selected | 10 | 138 | 68 | 0.7842 | 0.6667 | 12.506 |  |
| top10 | Hybrid Ensemble | train_only_selected | 10 | 138 | 68 | 0.7841 | 0.6489 | 11.682 |  |
| base10 | SVR | fixed | 10 | 138 | 68 | 0.7841 | 0.7527 | 12.139 |  |
| top8 | Random Forest | train_only_selected | 8 | 138 | 68 | 0.7839 | 0.6414 | 12.694 |  |
| top8 | XGBoost | train_only_selected | 8 | 138 | 68 | 0.7837 | 0.6597 | 12.603 |  |
| top10 | Random Forest | train_only_selected | 10 | 138 | 68 | 0.7794 | 0.6357 | 12.876 |  |
| base10 | Tree Voting | fixed | 10 | 138 | 68 | 0.771 | 0.6463 | 13.367 |  |
| base10 | XGBoost | fixed | 10 | 138 | 68 | 0.7654 | 0.6568 | 13.385 |  |
| base10 | ExtraTrees | fixed | 10 | 138 | 68 | 0.764 | 0.6304 | 13.552 |  |
| base10 | Random Forest | fixed | 10 | 138 | 68 | 0.7522 | 0.6122 | 14.153 |  |
| top10 | Phase2 Voting | train_only_selected | 10 | 138 | 68 | 0.735 | 0.5965 | 10.943 |  |
| top10 | SVR | train_only_selected | 10 | 138 | 68 | 0.6537 | 0.5308 | 11.581 |  |


## Supplementary Table S5. Early-window cross-dataset transfer summary

来源文件：`tables/Supplementary_Table_S5_early_window_transfer.csv`

| window_end_cycle | fastcharge_samples | severson_samples | best_source_model | best_source_feature_set | best_source_r2_log10 | best_source_mape_percent | best_f2s_model | best_f2s_feature_set | best_f2s_r2_log10 | best_f2s_mape_percent | best_s2f_model | best_s2f_feature_set | best_s2f_r2_log10 | best_s2f_mape_percent | best_bidirectional_model | best_bidirectional_feature_set | best_bidirectional_avg_r2_log10 | best_bidirectional_min_r2_log10 | best_bidirectional_avg_mape_percent |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 139 | 124 | XGBoost | top8 | 0.7126 | 15.911 | Random Forest | full18 | 0.6473 | 22.701 | Random Forest | top12 | 0.7261 | 13.549 | Random Forest | top12 | 0.6864 | 0.6466 | 18.219 |
| 10 | 139 | 124 | SVR | top8 | 0.7553 | 14.725 | Random Forest | full18 | 0.7557 | 16.773 | Tree Voting | top8 | 0.8015 | 12.155 | Tree Voting | top12 | 0.7579 | 0.7474 | 15.687 |
| 20 | 139 | 124 | Tree Voting | full18 | 0.7729 | 14.472 | Random Forest | top8 | 0.8371 | 12.925 | Tree Voting | full18 | 0.8355 | 11.626 | Tree Voting | full18 | 0.8271 | 0.8186 | 12.848 |
| 50 | 139 | 124 | Tree Voting | top8 | 0.8328 | 12.278 | SVR | full18 | 0.8827 | 12.001 | XGBoost | full18 | 0.8492 | 10.469 | XGBoost | full18 | 0.8558 | 0.8492 | 10.909 |
| 80 | 139 | 124 | ExtraTrees | top8 | 0.8669 | 11.126 | ExtraTrees | top12 | 0.9022 | 9.004 | ExtraTrees | top12 | 0.8994 | 9.119 | ExtraTrees | top12 | 0.9008 | 0.8994 | 9.061 |
| 100 | 139 | 124 | ExtraTrees | top8 | 0.8639 | 11.21 | ExtraTrees | full18 | 0.905 | 8.793 | Tree Voting | top12 | 0.8973 | 9.536 | Tree Voting | top12 | 0.899 | 0.8973 | 9.214 |


## Supplementary Table S6. Protocol-by-window holdout summary and deployment-window selection

来源文件：`tables/Supplementary_Table_S6_protocol_window_summary.csv`

| window_end_cycle | sample_count | protocol_count | best_overall_model | best_overall_feature_set | best_overall_r2_log10 | best_overall_r2_cycles | best_overall_mape_percent | best_overall_protocol_mean_mape | best_overall_protocol_median_mape | best_stable_model | best_stable_feature_set | best_stable_r2_log10 | best_stable_r2_cycles | best_stable_mape_percent | best_stable_protocol_mean_mape | best_stable_protocol_median_mape |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 139 | 69 | SVR | top8 | 0.6865 | 0.5497 | 15.848 | 14.216 | 11.1 | ExtraTrees | full18 | 0.5766 | 0.4611 | 18.559 | 15.651 | 8.51 |
| 10 | 139 | 69 | SVR | top8 | 0.695 | 0.565 | 16.448 | 14.859 | 11.549 | Tree Voting | full18 | 0.6488 | 0.4894 | 17.658 | 15.516 | 10.592 |
| 20 | 139 | 69 | Tree Voting | full18 | 0.7138 | 0.5614 | 16.119 | 14.18 | 12.691 | SVR | full18 | 0.6591 | 0.5311 | 17.229 | 15.667 | 10.557 |
| 50 | 139 | 69 | ExtraTrees | top12 | 0.7547 | 0.5884 | 14.171 | 11.052 | 8.675 | Tree Voting | top12 | 0.7531 | 0.5955 | 13.933 | 11.265 | 7.966 |
| 80 | 139 | 69 | ExtraTrees | full18 | 0.8285 | 0.6861 | 11.794 | 9.809 | 7.864 | Random Forest | top8 | 0.7905 | 0.6536 | 13.289 | 11.231 | 7.334 |
| 100 | 139 | 69 | ExtraTrees | top12 | 0.8321 | 0.6937 | 11.488 | 9.842 | 8.381 | Tree Voting | full18 | 0.8319 | 0.7071 | 11.486 | 10.306 | 7.64 |

