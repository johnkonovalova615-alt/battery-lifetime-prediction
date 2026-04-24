from __future__ import annotations

import argparse
import subprocess
import sys
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "results_phase4" / "strict_rebuild_last.log"

STEPS = [
    (
        "phase2",
        "Phase 2 raw feature rebuild",
        [sys.executable, "phase2_feature_fusion.py", "--force-rebuild-features"],
    ),
    (
        "phase4a",
        "Phase 4A cross-dataset generalization",
        [sys.executable, "phase4_cross_dataset_generalization.py"],
    ),
    (
        "phase4b",
        "Phase 4B early-cycle limit validation",
        [sys.executable, "phase4b_early_cycle_limits.py"],
    ),
    (
        "phase4c",
        "Phase 4C protocol holdout validation",
        [sys.executable, "phase4c_protocol_holdout.py"],
    ),
    (
        "phase4d",
        "Phase 4D protocol x early-window validation",
        [sys.executable, "phase4d_protocol_early_windows.py"],
    ),
    (
        "export-v2",
        "Export Phase 4 v2 deployment models",
        [sys.executable, "phase4_final_model_export.py"],
    ),
    (
        "export-v1",
        "Export Phase 3 v1 compatibility model",
        [sys.executable, "phase3_model_export.py"],
    ),
]


def log(message: str, log_file) -> None:
    print(message, flush=True)
    log_file.write(message + "\n")
    log_file.flush()


def select_steps(start_at: str | None, stop_after: str | None):
    keys = [step[0] for step in STEPS]
    start_index = keys.index(start_at) if start_at else 0
    stop_index = keys.index(stop_after) if stop_after else len(STEPS) - 1
    if start_index > stop_index:
        raise ValueError("--start-at 不能晚于 --stop-after")
    return STEPS[start_index : stop_index + 1]


def parse_args() -> argparse.Namespace:
    keys = [step[0] for step in STEPS]
    parser = argparse.ArgumentParser(description="严格全链路复现：从原始数据重建特征表并顺序重跑实验链")
    parser.add_argument("--start-at", choices=keys, help="从指定步骤开始，便于中断后续跑。")
    parser.add_argument("--stop-after", choices=keys, help="在指定步骤完成后停止。")
    parser.add_argument("--dry-run", action="store_true", help="只打印将执行的命令，不实际运行。")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected_steps = select_steps(args.start_at, args.stop_after)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("w", encoding="utf-8") as log_file:
        log("=" * 72, log_file)
        log("Strict full-chain rebuild", log_file)
        log(f"Started at: {datetime.now().isoformat(timespec='seconds')}", log_file)
        log(f"Workspace: {BASE_DIR}", log_file)
        log("=" * 72, log_file)

        for index, (key, title, command) in enumerate(selected_steps, start=1):
            command_text = " ".join(command)
            log("", log_file)
            log(f"[{index}/{len(selected_steps)}] {key}: {title}", log_file)
            log(f"Command: {command_text}", log_file)

            if args.dry_run:
                continue

            started = datetime.now()
            process = subprocess.run(command, cwd=BASE_DIR)
            elapsed = datetime.now() - started
            log(f"Exit code: {process.returncode} | elapsed: {elapsed}", log_file)
            if process.returncode != 0:
                log(f"[FAILED] stopped at step: {key}", log_file)
                return process.returncode

        log("", log_file)
        log(f"[DONE] Strict rebuild finished at: {datetime.now().isoformat(timespec='seconds')}", log_file)
        log(f"Log saved to: {LOG_PATH}", log_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
