# Early-cycle lithium-ion battery lifetime prediction remains robust under dataset and protocol shifts

**Manuscript type:** Article  
**Target journal:** Scientific Reports  
**Draft status:** Internal manuscript draft based on the strict rebuild completed on 2026-04-21 and stability validation completed on 2026-04-22.

## Title page

**Title:** Early-cycle lithium-ion battery lifetime prediction remains robust under dataset and protocol shifts

**Authors:** [Author 1]^1, [Author 2]^1, [Corresponding Author]^1*

**Affiliations:**  
^1 [Department, University or Institute, City, Postal Code, Country]

**Corresponding author:** [Name], [email address]

## Abstract

Early prediction of lithium-ion battery lifetime can shorten ageing experiments and support faster battery screening, but predictive models often degrade when applied to unseen datasets or charging protocols. Here we develop a reproducible early-cycle prediction framework that combines macro-level cycling descriptors, local differential-capacity statistics and ensemble regression. Using public fast-charge and Severson-type cell datasets, the framework achieved R2 = 0.8589 and mean absolute percentage error of 10.21% under within-dataset validation. Cross-dataset transfer from FastCharge to Severson reached R2(log10) = 0.8850, while leave-one-protocol-out validation retained R2(log10) = 0.8512. A protocol-aware early-window analysis showed that 80 cycles were sufficient to enter a robust deployment regime, with only marginal gains at 100 cycles. Multi-seed tests confirmed stable deployment profiles. These results suggest that carefully selected early-cycle features can support practical lifetime prediction under dataset and protocol shifts.

## Keywords

lithium-ion battery; lifetime prediction; early-cycle prediction; machine learning; cross-dataset generalization; protocol holdout

## Introduction

Accurate estimation of lithium-ion battery lifetime is important for battery design, fast-charging protocol development, qualification testing and battery management. Conventional ageing tests require cells to be cycled until substantial capacity degradation occurs, which can take months or longer. Data-driven early prediction therefore offers a practical route to reduce experimental cost by estimating cycle life before visible capacity fade is reached [1,2].

Previous work has shown that early discharge curves and system-level observables contain predictive information about later cycle life [1]. Closed-loop fast-charging studies further demonstrated that early prediction can be combined with optimization to accelerate the search for long-life charging protocols [2]. However, a central challenge remains: models that perform well under random cross-validation may not remain reliable when applied to cells from another dataset, or to charging protocols that were not represented in the training set. For practical deployment, early-cycle prediction should therefore be evaluated not only by within-dataset accuracy, but also by dataset transfer, protocol extrapolation, early-window sensitivity and model stability.

In this study, we build and evaluate a machine-learning framework for early-cycle lithium-ion battery lifetime prediction. The framework combines two levels of features. Macro-level features describe changes in capacity, energy efficiency, internal resistance, charge time and temperature over early cycles. Local features summarize differential-capacity changes between early and later reference cycles using statistics such as variance, minimum value, skewness and kurtosis. We then compare random forests, extremely randomized trees, gradient boosting, support-vector regression and voting or bagging ensembles [3-7].

The main contribution is not a single high score under a favourable split, but a validation chain designed to test whether the model remains useful under progressively stricter conditions. We first establish a within-dataset baseline on the FastCharge dataset. We then restrict the feature space to features that can be aligned between FastCharge and Severson-type data and test cross-dataset transfer. Next, we vary the available early-cycle window from 5 to 100 cycles. Finally, we perform leave-one-protocol-out validation and a combined protocol-by-window analysis to estimate performance under unseen charging protocols. This validation design supports the final deployment choice between an 80-cycle balanced profile and a 100-cycle high-accuracy profile.

## Results

### Dual-scale early-cycle features improve within-dataset prediction

The first stage evaluated whether early-cycle features could produce a reliable within-dataset predictor on the FastCharge cells. A baseline feature extraction workflow converted raw cell-level records into structured tabular features. A random forest baseline established the feasibility of the task, while the final feature-fusion stage combined macro descriptors and local differential-capacity statistics.

Under five-fold cross-validation, the best primary within-dataset result was obtained by a voting ensemble using an eight-dimensional feature subset. This model reached R2 = 0.8589 with a mean absolute percentage error (MAPE) of 10.21% (Table 1). Among individual learners, support-vector regression and bagged support-vector regression were also competitive, reaching R2 values above 0.85, whereas tree ensembles provided stable and interpretable baselines. A stratified upper-bound search reached R2 = 0.8964, but this value was treated as an exploratory upper bound rather than the main result because the standard validation setting was preferred for conservative reporting.

### Publicly aligned features preserve source-domain accuracy

Cross-dataset evaluation requires features that can be constructed consistently across datasets. We therefore defined a public feature pool including early capacity change, charge/discharge trends, internal-resistance information, energy-efficiency descriptors, temperature variation and differential-capacity statistics. The expanded public feature pool contained 15 features. Feature importance on the FastCharge source domain highlighted U05_dq_min_100_10, M03_EE_slope and M07_EE_mean as the leading predictors.

Importantly, reducing the feature space to cross-dataset-compatible descriptors did not substantially degrade source-domain accuracy. A phase-2 voting model using the top eight public features achieved R2(log10) = 0.8611 and MAPE = 10.17% on FastCharge five-fold validation, which was comparable to the full within-dataset primary result. This result indicated that the aligned feature set retained most of the predictive signal while enabling external transfer.

### Cross-dataset transfer remains accurate between FastCharge and Severson-type cells

We next trained models on one dataset and evaluated them on the other. The best one-way transfer from FastCharge to Severson was obtained by a random forest using the ee12 feature set. This model achieved R2(log10) = 0.8850, R2(cycles) = 0.8101 and MAPE = 10.26%. A bidirectional robustness analysis showed that random forest with the top-eight public feature set achieved an average R2(log10) of 0.8583 and a minimum R2(log10) of 0.8358 across the two transfer directions.

These results suggest that the selected early-cycle descriptors encode degradation-relevant information that is not limited to one dataset format. The transfer results also support the use of tree-based ensembles for external generalization, because random forest and tree-voting variants remained among the strongest candidates across transfer directions.

### An 80-cycle window is sufficient for robust early prediction

To determine how early a useful prediction can be made, we evaluated windows ending at 5, 10, 20, 50, 80 and 100 cycles. Early windows below 20 cycles produced weaker and less stable results. Performance improved substantially after 50 cycles and reached a robust regime at 80 cycles.

In the cross-dataset early-window experiment, the strongest bidirectional result occurred at the 80-cycle window. ExtraTrees with a top-12 feature subset achieved an average R2(log10) of 0.9008 and a minimum R2(log10) of 0.8994 across transfer directions. The 100-cycle window produced the strongest one-way FastCharge-to-Severson result, with R2(log10) = 0.9050, but the bidirectional average was slightly lower than the 80-cycle result. Thus, 80 cycles provided the best trade-off between early availability and transfer robustness.

### Leave-one-protocol-out validation supports protocol extrapolation

Random cross-validation can overestimate performance when cells from the same protocol family appear in both training and test folds. We therefore grouped FastCharge cells by charging protocol and performed leave-one-protocol-out validation. This setting tests whether a model trained on observed protocols can predict cells from a completely unseen protocol family.

Under the 100-cycle public-feature setting, the best whole-sample leave-one-protocol-out result was obtained by the phase-2 voting model using the ee12 feature set. It achieved R2(log10) = 0.8512, R2(cycles) = 0.7950 and MAPE = 9.75%. This was only 0.0099 lower than the FastCharge random five-fold public-feature baseline, indicating that the model retained much of its predictive performance under protocol extrapolation. Protocol-level error statistics were also examined because many protocol families contained only one cell, making per-protocol R2 unstable.

### Protocol-by-window validation defines two deployment profiles

The strictest evaluation combined early-window restriction with leave-one-protocol-out splitting. In this setting, every window was tested under full protocol extrapolation. Performance first exceeded R2(log10) = 0.80 at the 80-cycle window, where ExtraTrees with the full 18-dimensional prefix feature set reached R2(log10) = 0.8285 and MAPE = 11.79%. The global best result occurred at 100 cycles, where ExtraTrees with a top-12 feature subset reached R2(log10) = 0.8321 and MAPE = 11.49%.

The difference between 80 and 100 cycles was small: increasing the window from 80 to 100 cycles improved R2(log10) by only 0.0036 and reduced MAPE by 0.31 percentage points. This motivated a dual-profile deployment design. The 100-cycle model is used when 100 early cycles are available and the highest accuracy is desired. The 80-cycle model is used when earlier prediction or protocol robustness is more important.

### Multi-seed stability confirms reproducible deployment behaviour

We evaluated the final deployment profiles using five random seeds: 7, 21, 42, 84 and 2024. The 80-cycle balanced profile achieved R2(log10) = 0.8286 +/- 0.0004 and MAPE = 11.72% +/- 0.06%. The 100-cycle high-accuracy profile achieved R2(log10) = 0.8327 +/- 0.0011 and MAPE = 11.45% +/- 0.03%. The small standard deviations indicate that the deployment results were not driven by a favourable random seed.

## Discussion

This study shows that early-cycle lithium-ion battery lifetime prediction can remain useful under dataset and protocol shifts when feature engineering, model selection and validation are aligned with the intended deployment scenario. The strongest within-dataset result reached R2 = 0.8589, while the cross-dataset and protocol-holdout results remained above R2(log10) = 0.83 in the strictest deployment-style tests. The agreement between within-dataset, transfer, protocol-holdout and multi-seed analyses supports the conclusion that the model captures transferable early degradation information rather than only fitting dataset-specific correlations.

The results also clarify the role of early-window length. Very early windows at 5 or 10 cycles were insufficient for robust protocol extrapolation, whereas performance improved after 50 cycles and entered a stronger region by 80 cycles. The 100-cycle profile produced the highest strict holdout score, but the improvement over 80 cycles was modest. This suggests that the 80-cycle profile may be preferable when earlier decisions are valuable, whereas the 100-cycle profile is appropriate when sufficient early cycling data are already available.

The feature results are consistent with the idea that early changes in capacity, energy efficiency, internal resistance, temperature behaviour and differential-capacity shape contain information about later degradation. SHAP-based interpretation was used to inspect single-sample predictions and global feature contributions [8]. The strongest predictors repeatedly included differential-capacity minimum statistics and energy-efficiency trends, which are physically plausible proxies for early degradation heterogeneity and efficiency loss.

Several limitations remain. First, although the validation chain is stricter than random cross-validation, the sample size is still limited by the available public datasets. Second, many protocol families contain only one or a few cells, so per-protocol performance estimates can be noisy. Third, this study focuses on structured early-cycle features and ensemble regressors rather than end-to-end deep sequence models. Finally, the deployment interface is useful for reproducibility and demonstration, but it should not be interpreted as validation on industrial field data.

Future work should include more battery chemistries, additional external datasets, uncertainty calibration and direct benchmarking against recent deep-learning and physics-informed approaches under identical protocol-holdout splits. Nevertheless, the present results provide a reproducible and practically oriented validation pathway for early battery lifetime prediction.

## Methods

### Datasets

The study used two public lithium-ion battery ageing datasets associated with early lifetime prediction and fast-charging research [1,2]. The FastCharge dataset was used as the main source for within-dataset modelling, protocol grouping and deployment-style validation. Depending on the cleaning and feature-alignment stage, 138 to 139 FastCharge cells were available. The Severson-type dataset was used for external transfer validation and contained 124 usable cells after notebook-style cleanup.

Cell lifetime was defined as the observed cycle life in cycles. For cross-dataset and protocol-generalization experiments, the target was also evaluated in log10-transformed cycle life to reduce scale imbalance while MAPE was computed on cycle counts for interpretability.

### Feature construction

Two feature families were extracted from early cycling records. Macro features summarized early trajectories of discharged capacity, charge/discharge slopes, charge time, internal resistance, energy efficiency and temperature. Local features summarized differential-capacity changes over early-cycle windows using variance, minimum value, skewness and kurtosis. For the public cross-dataset feature setting, only features that could be constructed consistently across FastCharge and Severson-type records were retained.

For early-window analysis, prefix features were constructed using only data available up to the selected cycle window. The tested windows were 5, 10, 20, 50, 80 and 100 cycles. The deployment profiles therefore did not use post-window information.

### Models

We evaluated random forests [3], extremely randomized trees [4], gradient-boosted trees implemented through XGBoost [5], support-vector regression [6] and ensemble combinations such as tree voting, bagging and hybrid voting. Tree-based models were emphasized for deployment because they produced stable results under protocol-holdout validation and allowed efficient feature importance analysis.

### Validation design

The validation chain contained four levels. First, standard five-fold cross-validation on FastCharge assessed within-dataset predictive accuracy. Second, public features were used for cross-dataset transfer between FastCharge and Severson-type data. Third, early-window experiments evaluated the minimum number of cycles required for reliable prediction. Fourth, leave-one-protocol-out validation grouped FastCharge cells by charging protocol and left each protocol family out as the test set. In the combined protocol-by-window setting, each early window was evaluated under leave-one-protocol-out splitting.

For train-only feature selection, random-forest feature importance was computed only on the training fold. The selected top-k features were then applied to the held-out fold. This design avoided leaking information from the held-out protocol into feature selection.

### Metrics

Performance was evaluated using the coefficient of determination R2, R2 computed on log10-transformed cycle life, R2 computed on cycle counts and MAPE. For protocol-holdout settings, whole-sample aggregate metrics were used as primary metrics because many protocol families contained only one cell. Protocol-level mean and median MAPE were reported as robustness indicators.

### Model stability and deployment profiles

The final deployment candidates were re-evaluated with five random seeds. Two profiles were retained. The 100-cycle high-accuracy profile used ExtraTrees with a top-12 feature set. The 80-cycle balanced profile used ExtraTrees with the full 18-dimensional prefix feature set. The deployment interface selected the profile automatically according to the available number of cycles: 100 or more cycles used the high-accuracy profile, 80 to 99 cycles used the balanced profile, and fewer than 80 cycles were rejected.

### Software

The analysis was implemented in Python. The reproducible environment used numpy 2.4.4, pandas 3.0.2, scipy 1.17.1, scikit-learn 1.8.0, xgboost 3.2.0, shap 0.51.0, matplotlib 3.10.8, seaborn 0.13.2, streamlit 1.56.0 and joblib 1.5.3. The final model artifacts were serialized with scikit-learn 1.8.0 and joblib 1.5.3.

### Use of generative AI and language tools

[Submission note to be confirmed by the authors.] During preparation of this draft, OpenAI Codex was used to organize existing experimental records and generate an initial manuscript draft. The authors reviewed, edited and verified the content and remain fully responsible for the final manuscript.

## Data availability

The raw battery ageing datasets used in this study are public datasets associated with previously published battery lifetime prediction and fast-charging studies [1,2]. Processed feature tables, prediction outputs and validation summaries will be deposited in a public repository before journal submission. Any third-party dataset restrictions should be stated explicitly in the final submission.

## Code availability

The code used for feature extraction, model training, validation, deployment-profile export and regression testing will be deposited in a public repository before journal submission. The local project currently includes scripts for strict feature reconstruction, cross-dataset validation, protocol-holdout validation, early-window analysis and model stability testing.

## References

1. Severson, K. A. et al. Data-driven prediction of battery cycle life before capacity degradation. *Nat. Energy* **4**, 383-391 (2019). https://doi.org/10.1038/s41560-019-0356-8.

2. Attia, P. M. et al. Closed-loop optimization of fast-charging protocols for batteries with machine learning. *Nature* **578**, 397-402 (2020). https://doi.org/10.1038/s41586-020-1994-5.

3. Breiman, L. Random forests. *Mach. Learn.* **45**, 5-32 (2001). https://doi.org/10.1023/A:1010933404324.

4. Geurts, P., Ernst, D. & Wehenkel, L. Extremely randomized trees. *Mach. Learn.* **63**, 3-42 (2006). https://doi.org/10.1007/s10994-006-6226-1.

5. Chen, T. & Guestrin, C. XGBoost: a scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* 785-794 (2016). https://doi.org/10.1145/2939672.2939785.

6. Cortes, C. & Vapnik, V. Support-vector networks. *Mach. Learn.* **20**, 273-297 (1995). https://doi.org/10.1007/BF00994018.

7. Pedregosa, F. et al. Scikit-learn: machine learning in Python. *J. Mach. Learn. Res.* **12**, 2825-2830 (2011).

8. Lundberg, S. M. & Lee, S.-I. A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems* **30** (2017).

9. Richardson, R. R., Osborne, M. A. & Howey, D. A. Gaussian process regression for forecasting battery state of health. *J. Power Sources* **357**, 209-219 (2017). https://doi.org/10.1016/j.jpowsour.2017.05.004.

10. Berecibar, M. et al. Critical review of state of health estimation methods of Li-ion batteries for real applications. *Renew. Sustain. Energy Rev.* **56**, 572-587 (2016). https://doi.org/10.1016/j.rser.2015.11.042.

## Acknowledgements

[Add funding sources, grant numbers, institutional support and data-provider acknowledgements.]

## Author contributions

[Author initials] conceived the study. [Author initials] developed the feature extraction and validation workflow. [Author initials] performed model training and analysis. [Author initials] prepared the deployment interface. [Author initials] wrote the first manuscript draft. All authors reviewed and approved the final manuscript.

## Additional information

**Competing interests:** The authors declare no competing interests. [Confirm before submission.]

**Correspondence and requests for materials:** Correspondence should be addressed to [Corresponding Author].

## Figure legends

**Figure 1. Overview of the early-cycle lifetime prediction framework.** Raw cycling records are converted into macro trajectory features and local differential-capacity statistics. Candidate models are evaluated through within-dataset validation, cross-dataset transfer, early-window analysis, leave-one-protocol-out validation and deployment-profile stability testing.

**Figure 2. Feature design and public feature alignment.** Macro features summarize capacity, energy-efficiency, internal-resistance, charge-time and temperature trends. Local features summarize differential-capacity changes. Public feature subsets retain descriptors that can be reconstructed consistently across FastCharge and Severson-type datasets.

**Figure 3. Performance across validation levels.** The bar chart compares within-dataset cross-validation, source-domain public-feature validation, cross-dataset transfer, leave-one-protocol-out validation and the final protocol-by-window deployment setting.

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

## Suggested supplementary information

**Supplementary Table S1.** Complete feature definitions and feature groups.  
**Supplementary Table S2.** Model hyperparameters and candidate model configurations.  
**Supplementary Table S3.** Full cross-dataset transfer results.  
**Supplementary Table S4.** Full leave-one-protocol-out results.  
**Supplementary Table S5.** Protocol-by-window performance for all windows and models.  
**Supplementary Table S6.** Multi-seed stability results for deployment profiles.
