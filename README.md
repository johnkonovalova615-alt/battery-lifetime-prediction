# Battery Lifetime Prediction Under Dataset and Protocol Shifts

This repository contains the code, experiment outputs, deployment artifacts, and public manuscript materials for an early-cycle lithium-ion battery lifetime prediction project. The project emphasizes validation under dataset shift, protocol holdout, and deployment-oriented early-window constraints rather than a single favorable score.

The current engineering entrypoint is a `v2` dual-profile deployment:

- `V2-100 high-accuracy`: for samples with at least 100 available cycles
- `V2-80 balanced`: for samples with 80-99 available cycles or when earlier deployment is preferred

## Project Status

As of `2026-04-27`, the public repository is synchronized across:

- experiment outputs in `results_phase2/` and `results_phase4/`
- deployment artifacts in `model_artifacts/`
- public manuscript files under `manuscript/`
- the main GitHub branch at `johnkonovalova615-alt/battery-lifetime-prediction`

Core rebuilt results:

- Within-dataset primary result: `Voting Ensemble @ 1.1*median+anchors`, `R2 = 0.8589`, `MAPE = 10.21%`
- Cross-dataset transfer: `FastCharge -> Severson, Random Forest @ ee12`, `R2(log10) = 0.8850`, `MAPE = 10.26%`
- Leave-one-protocol-out: `Phase2 Voting @ ee12`, `R2(log10) = 0.8512`, `MAPE = 9.75%`
- Deployment profiles:
  - `80` cycles: `ExtraTrees @ full18`, `R2(log10) = 0.8285`, `MAPE = 11.79%`
  - `100` cycles: `ExtraTrees @ top12`, `R2(log10) = 0.8321`, `MAPE = 11.49%`

## Repository Layout

- `predictor.py`: unified prediction backend
- `run_predict.py`: command-line prediction entrypoint
- `app.py`: Streamlit web demo
- `run_strict_rebuild.py`: full-chain rebuild entrypoint
- `examples/`: repository-contained minimal JSON input for smoke testing and demos
- `model_artifacts/`: exported deployment models and manifest
- `results_phase4/`: current generalization, protocol-holdout, and stability outputs
- `tests/`: regression tests for deployment behavior
- `manuscript/`: public manuscript draft, figures, and supplementary tables

## Installation

Recommended environment:

- Python `3.13.12`
- dependencies pinned in `requirements.txt`

Example setup:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Quick Start

List deployment profiles:

```bash
python run_predict.py --profiles
```

Run a sample prediction:

```bash
python run_predict.py --input "examples\sample_battery_input.json"
```

Start the web demo:

```bash
python -m streamlit run app.py
```

Run regression tests:

```bash
python -m unittest discover -s tests -v
```

## Reproducibility

To rebuild the current paper/deployment chain from raw feature regeneration through model export:

```bash
python run_strict_rebuild.py
```

This executes:

1. Phase 2 feature reconstruction
2. Phase 4A cross-dataset validation
3. Phase 4B early-window validation
4. Phase 4C protocol holdout validation
5. Phase 4D protocol-by-window validation
6. v2 deployment export
7. v1 compatibility export

The latest rebuild log is stored at `results_phase4/strict_rebuild_last.log`.

## Data Note

This repository is prepared for public release, but the third-party raw datasets are not redistributed here by default.

Expected local raw-data layout for full rebuild:

- `FastCharge (1)/`: FastCharge-style JSON files
- `data-driven-prediction-of-battery-cycle-life-before-capacity-degradation-master/Data/`: Severson raw data files

The public release provides:

- a repository-contained minimal JSON example under `examples/sample_battery_input.json`
- rebuild instructions for processed feature tables
- generated results and supplementary tables used in the manuscript
- deployment-ready model artifacts and regression tests

## Manuscript Materials

Key public manuscript files:

- `manuscript/Scientific_Reports_Article.md`
- `manuscript/Cover_Letter_Draft.md`
- `manuscript/Data_Code_Availability_Draft.md`
- `manuscript/figures/`
- `manuscript/tables/`
- `manuscript/Scientific_Reports_supplementary_tables.xlsx`

Internal Chinese project notes, PPT files, acceptance checklists, and other private working documents are intentionally excluded from the public repository view.

## Release Preparation

What still needs a real account-backed action later:

1. archive a release on Zenodo or another DOI-minting service
2. add the DOI-backed archive link to the manuscript and citation metadata

## License

This project is released under the MIT License. See `LICENSE`.

## Citation

If you use this repository, please cite the software metadata in `CITATION.cff`. Add the final DOI-backed archive metadata before manuscript submission or public dissemination.
