# Data and Code Availability Draft

This note records the wording prepared for *Scientific Reports* submission files. The repository URL is already public; a DOI-backed archive should still be added before formal submission.

## Data availability

The raw battery ageing datasets analysed in this study are publicly available from the data repositories associated with previously published early battery lifetime prediction and fast-charging studies. The FastCharge dataset was used for within-dataset validation, protocol holdout and deployment-window analysis. The Severson-type dataset was used for cross-dataset transfer validation. Processed feature tables, model predictions, validation summaries and supplementary result tables generated in this work are available through the public project repository at [https://github.com/johnkonovalova615-alt/battery-lifetime-prediction](https://github.com/johnkonovalova615-alt/battery-lifetime-prediction).

If raw data redistribution is restricted by the original data providers, the repository provides scripts for rebuilding all processed feature tables from the original public sources, together with instructions for obtaining the raw datasets.

## Code availability

The source code used for feature extraction, model training, cross-dataset validation, leave-one-protocol-out testing, early-window analysis, model stability validation and deployment-profile export is available at [https://github.com/johnkonovalova615-alt/battery-lifetime-prediction](https://github.com/johnkonovalova615-alt/battery-lifetime-prediction). The repository includes the Python environment specification, strict rebuild script, result-generation scripts and minimal regression tests. A DOI-backed archive should be added for the exact submission snapshot before manuscript submission.

## Reproducibility statement

The project has been rebuilt from raw JSON and public Severson pickle files through the strict reconstruction workflow. The final local environment used the following key packages:

- Python: 3.13.12 recommended
- numpy: 2.4.4
- pandas: 3.0.2
- scipy: 1.17.1
- scikit-learn: 1.8.0
- xgboost: 3.2.0
- shap: 0.51.0
- streamlit: 1.56.0
- joblib: 1.5.3

The serialized deployment artifacts were regenerated with `scikit-learn==1.8.0` and `joblib==1.5.3`. To avoid pickle compatibility issues, these versions should be used when loading the released model artifacts.

## Repository release checklist

Before journal submission, prepare one public repository release containing:

- `requirements.txt`
- `README.md`
- raw-data download or placement instructions
- feature reconstruction scripts
- Phase 2 and Phase 4 experiment scripts
- strict rebuild entrypoint
- final result CSV files
- supplementary tables
- figure-generation script
- regression tests
- license file
- citation file, preferably `CITATION.cff`

## Suggested repository structure

```text
paper-release/
  README.md
  requirements.txt
  LICENSE
  CITATION.cff
  scripts/
    phase2_feature_fusion.py
    phase4_cross_dataset_generalization.py
    phase4b_early_cycle_limits.py
    phase4c_protocol_holdout.py
    phase4d_protocol_early_windows.py
    phase4_model_stability_check.py
    run_strict_rebuild.py
  results/
    core_tables/
    supplementary_tables/
  figures/
  tests/
  model_artifacts/
  manuscript/
```
