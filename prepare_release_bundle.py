from __future__ import annotations

import shutil
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
BUNDLE_DIR = BASE_DIR / "release_bundle"


FILES_TO_COPY = [
    "requirements.txt",
    "predictor.py",
    "app.py",
    "run_predict.py",
    "run_strict_rebuild.py",
    "phase1_baseline.py",
    "phase1_fast_run.py",
    "phase1_final.py",
    "phase1_raw_extract.py",
    "phase2_feature_fusion.py",
    "phase3_delta_q_visualization.py",
    "phase3_error_analysis.py",
    "phase3_interpretability.py",
    "phase3_model_export.py",
    "phase4_cross_dataset_generalization.py",
    "phase4_upper_bound_validation.py",
    "phase4b_early_cycle_limits.py",
    "phase4c_protocol_holdout.py",
    "phase4d_protocol_early_windows.py",
    "phase4_model_stability_check.py",
    "phase4_final_model_export.py",
    "phase4e_supplementary_figures.py",
]

DIRS_TO_COPY = [
    "model_artifacts",
    "results_phase4",
    "tests",
    "项目文档/Scientific_Reports投稿材料",
]

DOCS_TO_COPY = [
    "项目文档/Scientific_Reports_正式稿.md",
    "项目文档/Scientific_Reports_正式稿_中文版.md",
    "项目文档/Scientific_Reports_投稿准备清单.md",
    "项目文档/最终交付说明.md",
    "项目文档/最终验收清单.md",
    "项目文档/环境固化说明.md",
]

OPTIONAL_SAMPLE_FILES = [
    "FastCharge (1)/FastCharge_000000_CH19_structure.json",
]

EXCLUDED_NOTE = [
    ".idea/",
    "__pycache__/",
    "scratch/",
    "tmp/",
    "FastCharge (1)/",
    "data-driven-prediction-of-battery-cycle-life-before-capacity-degradation-master/",
    "results_phase1/",
    "results_phase2/",
    "results_phase3/",
    "*.log",
]


def ensure_inside_workspace(path: Path) -> None:
    path.resolve().relative_to(BASE_DIR.resolve())


def copy_file(rel_path: str) -> None:
    src = BASE_DIR / rel_path
    dst = BUNDLE_DIR / rel_path
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def copy_dir(rel_path: str) -> None:
    src = BASE_DIR / rel_path
    dst = BUNDLE_DIR / rel_path
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def write_bundle_readme() -> None:
    text = """# Release Bundle

This directory is a non-destructive, release-oriented copy of the project.

Included:
- core experiment scripts
- deployment entrypoints
- model_artifacts/
- results_phase4/
- tests/
- Scientific Reports manuscript materials
- one minimal sample JSON for regression testing

Excluded from the bundle:
- raw/intermediate scratch files
- tmp build outputs
- IDE caches
- local raw dataset folders
- old phase-by-phase result folders not required for the current paper release

Recommended public-release starting point:
1. add root README.md
2. add LICENSE
3. add CITATION.cff
4. replace repository placeholders in manuscript and data/code availability statement
"""
    (BUNDLE_DIR / "README_RELEASE.md").write_text(text, encoding="utf-8")


def main() -> None:
    ensure_inside_workspace(BUNDLE_DIR)
    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    for rel in FILES_TO_COPY + DOCS_TO_COPY:
        copy_file(rel)
    for rel in OPTIONAL_SAMPLE_FILES:
        copy_file(rel)
    for rel in DIRS_TO_COPY:
        copy_dir(rel)

    write_bundle_readme()
    print("Prepared release bundle at:", BUNDLE_DIR)
    print("Excluded patterns:")
    for item in EXCLUDED_NOTE:
        print("-", item)


if __name__ == "__main__":
    main()
