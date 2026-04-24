# Early-cycle lithium-ion battery lifetime prediction under dataset and protocol shifts: a validation-focused study

**Manuscript type:** Article  
**Target journal:** Scientific Reports  
**Version:** Formal manuscript draft, refreshed after the full-chain rebuild completed on 2026-04-24 and the deployment-profile stability check completed on 2026-04-24.

## Title page

**Title:** Early-cycle lithium-ion battery lifetime prediction under dataset and protocol shifts: a validation-focused study

**Authors:** [Author 1]^1, [Author 2]^1, [Corresponding Author]^1*

**Affiliations:**  
^1 [Department, University or Institute, City, Postal Code, Country]

**Corresponding author:** [Name], [email address]

## Abstract

Early prediction of lithium-ion battery lifetime can shorten ageing experiments and support faster battery screening, but models often degrade when applied to cells from unseen datasets or charging protocols. Here we present a reproducible early-cycle prediction framework that combines macro-level cycling descriptors, local differential-capacity statistics and ensemble regression. Within-dataset five-fold validation on FastCharge yielded R2 = 0.8589 and a mean absolute percentage error (MAPE) of 10.21% on cycle counts. For stricter transfer and holdout settings, R2(log10) was treated as the primary metric: cross-dataset transfer from FastCharge to Severson reached R2(log10) = 0.8850, while leave-one-protocol-out validation reached R2(log10) = 0.8512. In the combined protocol-by-window setting, 80 cycles were the first window to exceed the practical threshold R2(log10) = 0.80, and the gain at 100 cycles was modest. Multi-seed tests showed limited variability in the final deployment profiles. These results suggest that carefully selected early-cycle features can support practical lifetime prediction under dataset and protocol shifts within the public datasets studied here.

## Keywords

lithium-ion battery; cycle life prediction; early-cycle prediction; machine learning; cross-dataset generalization; protocol holdout

## Introduction

Lithium-ion batteries are central to electric vehicles, grid storage and portable electronics, yet their long-term performance is difficult to determine during early qualification. Cycle-life testing requires cells to be aged until a defined end-of-life threshold is reached, which can take months or longer. Early-cycle lifetime prediction is therefore attractive because it can reduce ageing-test time, accelerate fast-charging protocol development and support earlier decision-making in battery screening and management.

Data-driven battery prognostics have shown that early voltage, capacity, resistance and temperature signatures can contain information about later degradation. Severson et al. demonstrated that cycle life could be predicted before substantial capacity degradation by using engineered features from early-cycle discharge curves [1]. Attia et al. further showed that early prediction can be embedded in closed-loop fast-charging optimization [2]. Subsequent work has explored richer handcrafted health indicators, feature-selection pipelines, voltage-curve signal processing, graphical-feature convolutional models, hybrid physics-informed networks, transfer-learning-based small-sample frameworks and temperature-derived descriptors [8-11,15-19]. Recent reviews also highlight that early-cycle lifetime prediction remains promising but difficult to compare fairly across datasets, windows and validation strategies [16]. These studies collectively show that early-cycle measurements can be predictive, but reported performance often depends strongly on the dataset, split strategy, input window and prediction target.

For practical use, a lifetime predictor should not only perform well under random or within-dataset cross-validation. It should also remain reliable when transferred to another dataset, when tested on charging protocols absent from training, and when the available early-cycle window is shortened. These requirements are especially important for fast-charging data, where protocol differences can create distribution shifts that are hidden by ordinary random splits. A model that looks accurate under a random cross-validation setting may still fail when all cells from a new charging protocol are held out.

Here we develop and evaluate an early-cycle lithium-ion battery lifetime prediction framework designed around validation under distribution shift rather than around a single favourable validation score. The workflow converts raw cycling records into two complementary feature groups: macro-level descriptors summarizing early trends in capacity, energy efficiency, internal resistance, charge time and temperature, and local differential-capacity statistics summarizing early curve-shape changes. Candidate regressors include random forests, extremely randomized trees, gradient boosting, support-vector regression and ensemble combinations. The full validation chain is shown in Fig. 1.

![Figure 1. Overview of the early-cycle lifetime prediction framework.](Scientific_Reports投稿材料/figures/Figure1_framework.png)

The main contribution of this study is not a new regressor architecture, but a progressively stricter validation design for early-cycle lifetime prediction. We first establish within-dataset performance on FastCharge cells, then restrict the feature space to descriptors that can be aligned between FastCharge and Severson-type data. We next test external transfer, early-window limits, leave-one-protocol-out extrapolation and protocol-by-window deployment settings. The final output is a two-profile deployment strategy: an 80-cycle balanced profile for earlier prediction and a 100-cycle high-accuracy profile for cases where more early cycling data are available. This structure allows the framework to be judged by whether it remains informative under dataset and protocol shifts rather than by a single best score.

## Results

### A reproducible validation chain was built around early-cycle feature extraction

The proposed workflow starts from raw cell-level cycling records and extracts structured early-cycle features before model training (Fig. 1). Macro features describe trends in discharged capacity, charge/discharge behaviour, internal resistance, energy efficiency, temperature and charge time. Local features summarize differential-capacity changes through statistics such as variance, minimum value, skewness and kurtosis. This dual-scale design was intended to retain physically meaningful early degradation information while keeping the model simple enough for reproducible validation and deployment.

The validation chain contains five levels: within-dataset cross-validation, public-feature source validation, cross-dataset transfer, leave-one-protocol-out evaluation and protocol-by-window deployment testing. The first level assesses whether the features are predictive under ordinary FastCharge cross-validation. The later levels progressively reduce the chance that performance is driven by dataset-specific or protocol-specific leakage.

### Dual-scale features improve within-dataset lifetime prediction

Within the FastCharge dataset, the final feature-fusion model combined macro descriptors with local differential-capacity statistics. Under five-fold cross-validation, the best primary model was a voting ensemble using an eight-dimensional feature subset. It reached R2 = 0.8589 with a mean absolute percentage error (MAPE) of 10.21% (Table 1 and Fig. 3). Support-vector regression and bagging-based variants also performed strongly, while tree ensembles provided stable nonlinear baselines.

![Figure 3. Performance across validation levels.](Scientific_Reports投稿材料/figures/Figure3_validation_performance.png)

An additional stratified upper-bound exploration reached R2 = 0.8964. This value is reported as an upper-bound reference rather than as the main result, because the conservative five-fold validation setting is more appropriate for the main manuscript claim. This distinction is important: the goal of the study is to establish robust performance under stricter settings, not to select the single most favourable validation number.

### Publicly aligned features preserve source-domain accuracy

Cross-dataset evaluation requires features that can be constructed consistently across datasets. We therefore defined a public feature pool containing 15 descriptors, including capacity-change, charge/discharge trend, energy-efficiency, internal-resistance, temperature-variation and differential-capacity statistics. Feature-importance analysis on FastCharge identified U05_dq_min_100_10, M03_EE_slope and M07_EE_mean as the strongest public predictors (Fig. 2).

![Figure 2. Feature design and public feature alignment.](Scientific_Reports投稿材料/figures/Figure2_feature_alignment.png)

Restricting the feature set to public descriptors did not substantially reduce source-domain accuracy. A phase-2 voting model using the top eight public features achieved R2(log10) = 0.8611 and MAPE = 10.17% under FastCharge five-fold validation (Table 1). This result was comparable to the full within-dataset primary result, indicating that the aligned public feature pool retained most of the predictive signal while enabling external transfer.

### Cross-dataset transfer shows encouraging performance between FastCharge and Severson-type cells

The next evaluation trained models on one dataset and tested them on the other. The best one-way transfer from FastCharge to Severson was obtained by a random forest using the ee12 feature set. This setting achieved R2(log10) = 0.8850, R2(cycles) = 0.8101 and MAPE = 10.26% (Table 1 and Fig. 3). In the bidirectional transfer setting, random forest with the top-eight public feature set achieved an average R2(log10) of 0.8583 and a minimum R2(log10) of 0.8358 across transfer directions.

These results suggest that the selected early-cycle descriptors are not restricted to a single data source within the two public datasets studied here. The external-transfer performance also supports the use of tree-based ensembles for this task, because they performed consistently under both source-domain and cross-dataset settings.

### Early-window analysis supports 80 cycles as a practical prediction point

To determine how early a useful prediction can be made, windows ending at 5, 10, 20, 50, 80 and 100 cycles were evaluated. Short windows below 20 cycles produced weaker and more variable results. Performance improved after 50 cycles and entered a useful transfer region by 80 cycles (Fig. 4).

In the cross-dataset early-window experiment, the strongest bidirectional transfer result occurred at 80 cycles. ExtraTrees with a top-12 feature subset reached an average R2(log10) of 0.9008 and a minimum R2(log10) of 0.8994. The 100-cycle window produced the strongest one-way FastCharge-to-Severson transfer result, with R2(log10) = 0.9050, but its bidirectional average was slightly below the 80-cycle result. Within the present datasets, this pattern supports interpreting 80 cycles as a strong trade-off between earlier availability and transfer robustness.

![Figure 4. Early-window and protocol-holdout performance.](Scientific_Reports投稿材料/figures/Figure4_early_window_protocol_holdout.png)

### Leave-one-protocol-out validation provides evidence for protocol extrapolation

Random cross-validation can overestimate generalization when cells from the same charging protocol appear in both training and test folds. We therefore grouped FastCharge cells by charging protocol family and performed leave-one-protocol-out validation. Each fold trained on all but one protocol family and tested only on the held-out protocol family.

Under the 100-cycle public-feature setting, the best whole-sample leave-one-protocol-out result was obtained by the phase-2 voting model using the ee12 feature set. It achieved R2(log10) = 0.8512, R2(cycles) = 0.7950 and MAPE = 9.75% (Table 1 and Fig. 3). Compared with the FastCharge public-feature random five-fold baseline, this corresponded to a decrease of 0.0099 in R2(log10). Protocol-level MAPE was also examined because many protocol families contained only one cell, making per-protocol R2 unstable.

### Protocol-by-window validation motivates the final deployment profiles

The strictest evaluation combined early-window restriction with leave-one-protocol-out splitting. In this setting, every early-cycle window was tested under complete protocol extrapolation. The first window to exceed the practical threshold R2(log10) = 0.80 was 80 cycles, where ExtraTrees with the full 18-dimensional prefix feature set reached R2(log10) = 0.8285 and MAPE = 11.79% (Fig. 4). The global best window was 100 cycles, where ExtraTrees with a top-12 feature set reached R2(log10) = 0.8321 and MAPE = 11.49%.

The improvement from 80 to 100 cycles was modest: R2(log10) increased by 0.0036 and MAPE decreased by 0.31 percentage points. These observations motivated a two-profile deployment strategy rather than a single fixed window. The 100-cycle profile is preferred when sufficient early-cycle data are available and the highest accuracy is desired. The 80-cycle profile is preferred when earlier prediction or robustness under unseen protocols is more important.

### Multi-seed stability indicates consistent deployment behaviour

The final deployment profiles were evaluated with five random seeds: 7, 21, 42, 84 and 2024. The 80-cycle balanced profile achieved R2(log10) = 0.8286 +/- 0.0004 and MAPE = 11.72% +/- 0.06%. The 100-cycle high-accuracy profile achieved R2(log10) = 0.8327 +/- 0.0011 and MAPE = 11.45% +/- 0.03% (Table 2 and Fig. 5). The small standard deviations indicate limited seed sensitivity within this experimental setting.

![Figure 5. Final deployment profiles and multi-seed stability.](Scientific_Reports投稿材料/figures/Figure5_deployment_stability.png)

## Discussion

This study shows that early-cycle lithium-ion battery lifetime prediction can remain useful under dataset and protocol shifts when feature engineering, model selection and validation are aligned with the intended deployment scenario. The primary within-dataset model reached R2 = 0.8589 and MAPE = 10.21% on cycle counts, while the stricter protocol-by-window setting retained R2(log10) values above 0.82 for both final deployment profiles. These values should be interpreted as scenario-specific rather than as universally interchangeable benchmarks. Taken together, the agreement between within-dataset validation, public-feature source validation, cross-dataset transfer, protocol holdout and multi-seed stability suggests that the model is capturing signal that transfers beyond a single random split.

The results also clarify the role of the early-cycle window. Very short windows at 5 or 10 cycles were insufficient for reliable protocol extrapolation. Performance improved substantially after 50 cycles and entered a stable regime at 80 cycles. The 100-cycle profile provided the highest strict holdout score, but the gain over 80 cycles was small. This finding is practically useful because early prediction is valuable only when the reduction in testing time is meaningful. A dual-profile design preserves both options: earlier prediction at 80 cycles and slightly higher accuracy at 100 cycles.

The strongest public features included differential-capacity minimum statistics and energy-efficiency trends. These features are plausible indicators of early degradation heterogeneity, irreversible loss and efficiency changes. They also align with prior work showing that early voltage-curve and system-level descriptors can predict later battery ageing [1,8,9]. The use of SHAP-based interpretation provided an additional way to inspect feature contributions in individual predictions [12], although interpretability is treated here as supporting evidence rather than the central scientific claim.

The contribution of this work should be interpreted relative to recent battery prognostics literature. Deep-learning methods such as BatteryGPT can achieve strong results for degradation, knee-point and end-of-life prediction tasks [10], graphical-feature CNN models and hybrid feature-engineering plus deep-learning pipelines have also reported strong early-life prediction accuracy under fixed dataset settings [15,19], and hybrid physics-informed or transfer-learning frameworks continue to improve performance under data scarcity and domain shift [17,18]. Early temperature-feature studies have further shown that even the first 10 cycles can contain useful lifetime information across multiple datasets [11]. The present study does not claim a universal state of the art or direct superiority over all such methods under incomparable settings. Instead, it complements them by organizing the evaluation around dataset transfer, unseen-protocol extrapolation, early-window selection and deployment-profile stability. This validation emphasis is particularly important for fast-charging data, where protocol differences are a major source of distribution shift.

Several limitations remain. First, the analysis is based on public datasets with limited sample counts compared with industrial battery qualification programmes. Second, many protocol families contain only one or a few cells, so protocol-level error estimates are noisy even when whole-sample metrics are stable. Third, the framework focuses on structured features and ensemble regressors rather than end-to-end deep sequence models. Fourth, although the deployment interface improves reproducibility and practical demonstration, it should not be interpreted as validation on industrial field data. Fifth, the study is not intended as a comprehensive benchmark across all chemistries, all model classes or fully matched train-test splits from the literature. Future work should include more chemistries, more external datasets, uncertainty calibration, and fair comparisons with transfer-learning and physics-informed approaches under identical protocol-holdout splits.

Despite these limitations, the study provides a reproducible and practically oriented validation pathway for early battery lifetime prediction. The main outcome is therefore not only a trained predictor, but also a validation framework and deployment example showing how early-cycle models can be stress-tested before practical use under dataset and protocol shifts.

## Methods

### Datasets

Two public lithium-ion battery ageing datasets were used. The FastCharge dataset was used for within-dataset validation, protocol grouping, early-window analysis and final deployment-profile selection. The main within-dataset, protocol-holdout and deployment analyses reported in the manuscript used 138 cleaned FastCharge cells; one intermediate public-feature preparation table retained 139 records before later experiment-specific filtering. A Severson-type dataset containing 124 usable cells after notebook-style cleanup was used for external transfer validation. Both datasets are associated with published early battery lifetime prediction and fast-charging studies [1,2].

Cell lifetime was defined as observed cycle life in cycles. For cross-dataset and protocol-generalization experiments, the target was also evaluated after log10 transformation to reduce scale imbalance. MAPE was computed on cycle counts to preserve interpretability.

### Feature construction

Two feature families were extracted from early cycling records. Macro features summarized early trajectories of discharged capacity, charge/discharge behaviour, charge time, internal resistance, energy efficiency and temperature. Local features summarized differential-capacity changes over early-cycle windows using variance, minimum value, skewness and kurtosis. For cross-dataset experiments, only features that could be reconstructed consistently across FastCharge and Severson-type records were retained.

For early-window analysis, prefix features were constructed using only records up to the selected end cycle. The tested windows were 5, 10, 20, 50, 80 and 100 cycles. No post-window information was used in the corresponding model input.

### Candidate models

Candidate regressors included random forests [3], extremely randomized trees [4], XGBoost gradient-boosted trees [5], support-vector regression [6], and ensemble combinations such as voting, bagging and hybrid tree-based models. Tree-based ensembles were emphasized for deployment because they provided stable protocol-holdout results, efficient nonlinear modelling and convenient feature-importance analysis. The implementation relied on scikit-learn and XGBoost [5,7].

### Validation design

The validation design contained four main experimental settings. First, five-fold cross-validation on FastCharge assessed within-dataset prediction. Second, public feature sets were used for source-domain validation and cross-dataset transfer between FastCharge and Severson-type data. Third, early-window experiments evaluated the performance change when only 5 to 100 cycles were available. Fourth, leave-one-protocol-out validation grouped FastCharge cells by charging protocol family and held out one complete protocol family in each fold.

In the combined protocol-by-window experiment, every early-cycle window was evaluated under leave-one-protocol-out splitting. This setting was used to select the final deployment profiles because it simultaneously tested early availability and protocol extrapolation.

### Feature selection and leakage control

Fixed feature sets such as base10, ee12 and full18 were predefined from the public or prefix feature pools. For top-k feature sets such as top8 or top12, feature importance was computed only on the training portion of each fold. The selected features were then applied to the held-out fold. This train-only selection procedure was used to avoid leaking held-out protocol information into the feature-selection stage.

### Metrics

Performance was evaluated with R2, R2(log10), R2(cycles) and MAPE. Unless otherwise noted, within-dataset FastCharge results are reported as R2 on cycle counts, whereas cross-dataset and protocol-holdout results are reported primarily as R2(log10). This split reporting reflects the evaluation objective in each setting and the wide range of cycle-life values, and the scores should not be interpreted as directly interchangeable. MAPE was reported to retain a direct interpretation in cycle-count prediction. For leave-one-protocol-out settings, whole-sample aggregate metrics were treated as primary because many protocol families contained only one cell; protocol-level mean and median MAPE were reported as robustness indicators.

### Deployment profiles and stability testing

The final deployment candidates were evaluated across five random seeds: 7, 21, 42, 84 and 2024. Two profiles were retained. The 80-cycle balanced profile used ExtraTrees with the full18 feature set. The 100-cycle high-accuracy profile used ExtraTrees with the top12 feature set. At runtime, the prediction interface selects the 100-cycle profile when at least 100 cycles are available, the 80-cycle profile when 80 to 99 cycles are available, and rejects prediction when fewer than 80 cycles are available.

### Software and reproducibility

The analysis was implemented in Python. The environment used numpy 2.4.4, pandas 3.0.2, scipy 1.17.1, scikit-learn 1.8.0, xgboost 3.2.0, shap 0.51.0, matplotlib 3.10.8, seaborn 0.13.2, streamlit 1.56.0 and joblib 1.5.3. The serialized deployment artifacts were generated with scikit-learn 1.8.0 and joblib 1.5.3. Regression tests were used to verify model loading, command-line prediction, profile selection and rejection of samples with fewer than 80 available cycles.

### Use of generative AI and language tools

[To be confirmed by the authors before submission.] OpenAI Codex was used to organize existing experimental records, assist with manuscript drafting and prepare initial figure/table materials. The authors reviewed, edited and verified the content and remain fully responsible for the final manuscript.

## Data availability

The raw battery ageing datasets analysed in this study are public datasets associated with previously published early battery lifetime prediction and fast-charging studies [1,2]. The processed feature tables, model predictions, validation summaries, supplementary tables and figure-source results generated in this study are available in the public GitHub repository for this project: https://github.com/johnkonovalova615-alt/battery-lifetime-prediction. If redistribution of raw third-party data is restricted by the original providers, the repository provides rebuild instructions and scripts for regenerating the processed feature tables from the original public sources.

## Code availability

The code used for feature extraction, model training, cross-dataset validation, leave-one-protocol-out testing, early-window analysis, deployment-profile export and regression testing is available at https://github.com/johnkonovalova615-alt/battery-lifetime-prediction. A DOI-backed archived release will be created for the submission snapshot before manuscript submission. The repository includes the Python environment specification, the strict rebuild entrypoint, result-generation scripts, deployment artifacts and minimal regression tests.

## References

1. Severson, K. A. et al. Data-driven prediction of battery cycle life before capacity degradation. *Nat. Energy* **4**, 383-391 (2019). https://doi.org/10.1038/s41560-019-0356-8.

2. Attia, P. M. et al. Closed-loop optimization of fast-charging protocols for batteries with machine learning. *Nature* **578**, 397-402 (2020). https://doi.org/10.1038/s41586-020-1994-5.

3. Breiman, L. Random forests. *Mach. Learn.* **45**, 5-32 (2001). https://doi.org/10.1023/A:1010933404324.

4. Geurts, P., Ernst, D. & Wehenkel, L. Extremely randomized trees. *Mach. Learn.* **63**, 3-42 (2006). https://doi.org/10.1007/s10994-006-6226-1.

5. Chen, T. & Guestrin, C. XGBoost: a scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* 785-794 (2016). https://doi.org/10.1145/2939672.2939785.

6. Cortes, C. & Vapnik, V. Support-vector networks. *Mach. Learn.* **20**, 273-297 (1995). https://doi.org/10.1007/BF00994018.

7. Pedregosa, F. et al. Scikit-learn: machine learning in Python. *J. Mach. Learn. Res.* **12**, 2825-2830 (2011).

8. Fei, Z., Yang, F., Tsui, K.-L., Li, L. & Zhang, Z. Early prediction of battery lifetime via a machine learning based framework. *Energy* **225**, 120205 (2021). https://doi.org/10.1016/j.energy.2021.120205.

9. Jiang, Y. & Song, W. Predicting the cycle life of lithium-ion batteries using data-driven machine learning based on discharge voltage curves. *Batteries* **9**, 413 (2023). https://doi.org/10.3390/batteries9080413.

10. Hu, J., Fu, P., Wei, Z. et al. Early prediction of lithium-ion battery degradation with a generative pre-trained transformer. *Nat. Commun.* **17**, 126 (2026). https://doi.org/10.1038/s41467-025-66819-0.

11. Sugiarto, L., Huang, Z. & Lu, Y.-C. Battery lifetime prediction using surface temperature features from early cycle data. *Energy Environ. Sci.* **18**, 2511-2523 (2025). https://doi.org/10.1039/D4EE05179C.

12. Lundberg, S. M. & Lee, S.-I. A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems* **30** (2017).

13. Richardson, R. R., Osborne, M. A. & Howey, D. A. Gaussian process regression for forecasting battery state of health. *J. Power Sources* **357**, 209-219 (2017). https://doi.org/10.1016/j.jpowsour.2017.05.004.

14. Berecibar, M. et al. Critical review of state of health estimation methods of Li-ion batteries for real applications. *Renew. Sustain. Energy Rev.* **56**, 572-587 (2016). https://doi.org/10.1016/j.rser.2015.11.042.

15. He, N., Wang, Q., Lu, Z., Chai, Y. & Yang, F. Early prediction of battery lifetime based on graphical features and convolutional neural networks. *Appl. Energy* **353**, 122048 (2024). https://doi.org/10.1016/j.apenergy.2023.122048.

16. Yang, M. et al. Predict the lifetime of lithium-ion batteries using early cycles: a review. *Appl. Energy* **376**, 124171 (2024). https://doi.org/10.1016/j.apenergy.2024.124171.

17. Nascimento, R. G., Viana, F. A. C., Corbetta, M. et al. A framework for Li-ion battery prognosis based on hybrid Bayesian physics-informed neural networks. *Sci. Rep.* **13**, 13856 (2023). https://doi.org/10.1038/s41598-023-33018-0.

18. Lu, X. et al. Small-sample battery capacity prediction using a multi-feature transfer learning framework. *Batteries* **11**, 62 (2025). https://doi.org/10.3390/batteries11020062.

19. Zhao, B., Zhang, W., Zhang, Y., Zhang, C. & Zhang, J. Research on the remaining useful life prediction method for lithium-ion batteries by fusion of feature engineering and deep learning. *Appl. Energy* **358**, 122325 (2024). https://doi.org/10.1016/j.apenergy.2023.122325.

## Acknowledgements

[Add funding sources, grant numbers, institutional support and data-provider acknowledgements.]

## Author contributions

[Author initials] conceived the study. [Author initials] developed the feature extraction and validation workflow. [Author initials] performed model training and analysis. [Author initials] prepared the deployment interface. [Author initials] wrote the manuscript draft. All authors reviewed and approved the final manuscript.

## Additional information

**Competing interests:** The authors declare no competing interests. [Confirm before submission.]

**Correspondence and requests for materials:** Correspondence should be addressed to [Corresponding Author].

## Figure legends

**Figure 1. Overview of the early-cycle lifetime prediction framework.** Raw cycling records are converted into macro trajectory features and local differential-capacity statistics. Candidate models are evaluated through within-dataset validation, cross-dataset transfer, early-window analysis, leave-one-protocol-out validation and deployment-profile stability testing.

**Figure 2. Feature design and public feature alignment.** Macro features summarize capacity, energy-efficiency, internal-resistance, charge-time and temperature trends. Local features summarize differential-capacity changes. Public feature subsets retain descriptors that can be reconstructed consistently across FastCharge and Severson-type datasets.

**Figure 3. Performance across validation levels.** The bar chart compares within-dataset cross-validation, source-domain public-feature validation, cross-dataset transfer, leave-one-protocol-out validation and final protocol-by-window deployment settings. The dashed reference line marks R2 = 0.80.

**Figure 4. Early-window and protocol-holdout performance.** Performance improves from short 5- and 10-cycle windows to a stable 80-cycle regime. Under leave-one-protocol-out validation, 80 cycles first exceed R2(log10) = 0.80 and 100 cycles provide the highest accuracy.

**Figure 5. Final deployment profiles and multi-seed stability.** The 100-cycle high-accuracy profile and 80-cycle balanced profile are selected according to available early-cycle data. Multi-seed testing shows small variance in R2(log10) and MAPE.

## Tables

### Table 1. Core validation results used in the manuscript.

| Validation setting | Dataset split | Best model and feature set | Primary result |
|---|---|---|---|
| Within-dataset prediction | FastCharge five-fold CV | Voting Ensemble, 8 features | R2 = 0.8589; MAPE = 10.21% |
| Upper-bound exploration | FastCharge stratified five-fold CV | Voting Ensemble, 8 features | R2 = 0.8964 |
| Public-feature source validation | FastCharge five-fold CV | Phase2 Voting, top8 | R2(log10) = 0.8611; MAPE = 10.17% |
| Cross-dataset transfer | FastCharge to Severson | Random Forest, ee12 | R2(log10) = 0.8850; MAPE = 10.26% |
| Bidirectional transfer | FastCharge and Severson | Random Forest, top8 | Mean R2(log10) = 0.8583; minimum R2(log10) = 0.8358 |
| Early-window transfer | 80-cycle bidirectional transfer | ExtraTrees, top12 | Mean R2(log10) = 0.9008; minimum R2(log10) = 0.8994 |
| Protocol holdout | Leave-one-protocol-out | Phase2 Voting, ee12 | R2(log10) = 0.8512; MAPE = 9.75% |
| Deployment profile, 80 cycles | Protocol-by-window holdout | ExtraTrees, full18 | R2(log10) = 0.8285; MAPE = 11.79% |
| Deployment profile, 100 cycles | Protocol-by-window holdout | ExtraTrees, top12 | R2(log10) = 0.8321; MAPE = 11.49% |

### Table 2. Multi-seed stability of the final deployment profiles.

| Deployment profile | Window | Feature set | R2(log10), mean +/- s.d. | MAPE, mean +/- s.d. | R2 range |
|---|---:|---|---:|---:|---:|
| 80-cycle balanced profile | 80 | full18 | 0.8286 +/- 0.0004 | 11.72% +/- 0.06% | 0.8280-0.8291 |
| 100-cycle high-accuracy profile | 100 | top12 | 0.8327 +/- 0.0011 | 11.45% +/- 0.03% | 0.8307-0.8340 |

## Supplementary information

Supplementary Tables S1-S6 are provided as individual CSV files and as a compiled workbook named `Scientific_Reports_supplementary_tables.xlsx`.

**Supplementary Figure S1.** Actual-versus-predicted scatter plots for the best cross-dataset transfer and the best leave-one-protocol-out configuration.  
**Supplementary Figure S2.** Signed residual and absolute percentage error distributions for the best cross-dataset transfer and protocol-holdout settings.  
**Supplementary Figure S3.** Protocol-level MAPE ranking and sample-count sensitivity for the best leave-one-protocol-out configuration.  
**Supplementary Table S1.** Public feature importance used for cross-dataset feature alignment.  
**Supplementary Table S2.** Candidate model configurations and hyperparameter settings.  
**Supplementary Table S3.** Full cross-dataset transfer results.  
**Supplementary Table S4.** Full leave-one-protocol-out model summary.  
**Supplementary Table S5.** Early-window cross-dataset transfer summary.  
**Supplementary Table S6.** Protocol-by-window holdout summary and deployment-window selection.

## Supplementary figure legends

**Supplementary Figure S1.** Actual-versus-predicted cycle-life scatter plots for the best FastCharge-to-Severson transfer setting (Random Forest with ee12 features) and the best leave-one-protocol-out setting (Phase2 Voting with ee12 features). The diagonal line denotes perfect agreement.

**Supplementary Figure S2.** Error distributions for the same two settings shown in Supplementary Figure S1. Signed residuals are shown in cycle counts and absolute percentage errors are summarized as histograms.

**Supplementary Figure S3.** Protocol-level error ranking for the best leave-one-protocol-out setting. Horizontal bars show protocol-level MAPE, and the companion scatter plot shows how protocol-level error varies with the number of cells available in each held-out protocol family.
