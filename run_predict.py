"""
run_predict.py
==============
命令行预测工具。

示例:
  python run_predict.py --profiles
  python run_predict.py --input "FastCharge (1)/FastCharge_000000_CH19_structure.json"
  python run_predict.py --input "FastCharge (1)/FastCharge_000000_CH19_structure.json" --profile window80_balanced
  python run_predict.py --batch "FastCharge (1)" --output results_phase4/batch_predictions_v2.csv
  python run_predict.py --csv results_phase2/features_fusion_phase2.csv --id FastCharge_000000_CH19_structure
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from predictor import BatteryPredictor


def print_profiles(predictor: BatteryPredictor) -> None:
    print("=" * 64)
    print("可用部署版本")
    print("=" * 64)
    for profile in predictor.list_profiles():
        default_tag = " [默认]" if profile["is_default"] else ""
        print(
            f"- {profile['profile_key']}{default_tag}\n"
            f"  名称: {profile['display_name']}\n"
            f"  所需圈数: {profile['required_cycles']}\n"
            f"  模型: {profile['model_name']}\n"
            f"  特征数: {profile['feature_count']}\n"
            f"  说明: {profile['description']}"
        )


def cmd_single(args: argparse.Namespace, predictor: BatteryPredictor) -> None:
    json_path = Path(args.input)
    if not json_path.exists():
        print(f"[ERROR] 文件不存在: {json_path}")
        sys.exit(1)

    result = predictor.predict_from_json(
        json_path,
        profile=args.profile,
        auto_select=not args.no_auto_select,
    )
    print(BatteryPredictor.format_result(result))

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
        print(f"\n结果已保存: {out_path}")


def cmd_batch(args: argparse.Namespace, predictor: BatteryPredictor) -> None:
    batch_dir = Path(args.batch)
    if not batch_dir.exists():
        print(f"[ERROR] 目录不存在: {batch_dir}")
        sys.exit(1)

    json_files = sorted(batch_dir.glob("*.json"))
    if not json_files:
        print(f"[ERROR] 目录中未找到 JSON 文件: {batch_dir}")
        sys.exit(1)

    print(f"批量预测开始，共 {len(json_files)} 个文件。")
    rows = []
    for fp in json_files:
        try:
            result = predictor.predict_from_json(
                fp,
                profile=args.profile,
                auto_select=not args.no_auto_select,
            )
            ci = result["confidence_interval"]
            rows.append(
                {
                    "battery_id": result.get("battery_id", fp.stem),
                    "profile_key": result.get("profile_key"),
                    "profile_display_name": result.get("profile_display_name"),
                    "required_cycles": result.get("required_cycles"),
                    "available_cycles": result.get("available_cycles"),
                    "predicted_cycles": result.get("predicted_cycles"),
                    "predicted_log10_cycles": result.get("predicted_log10_cycles"),
                    "ci_low": ci[0],
                    "ci_high": ci[1],
                    "actual_cycles": result.get("actual_cycles"),
                    "missing_features": ";".join(result.get("missing_features", [])),
                }
            )
            print(
                f"  {fp.stem:<40} -> {result['predicted_cycles']:>5} 圈 | "
                f"{result['profile_key']} | CI=[{ci[0]}, {ci[1]}]"
            )
        except Exception as exc:
            print(f"  {fp.stem:<40} -> [跳过] {exc}")

    df = pd.DataFrame(rows)
    default_out = BASE_DIR / "results_phase4" / "batch_predictions_v2.csv"
    out_path = Path(args.output) if args.output else default_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n批量预测完成，共输出 {len(df)} 条结果: {out_path}")


def cmd_csv(args: argparse.Namespace, predictor: BatteryPredictor) -> None:
    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"[ERROR] CSV 文件不存在: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    if df.empty:
        print(f"[ERROR] CSV 文件为空: {csv_path}")
        sys.exit(1)

    if args.id:
        if "battery_id" not in df.columns:
            print("[ERROR] CSV 中没有 battery_id 列，无法配合 --id 使用。")
            sys.exit(1)
        row_df = df[df["battery_id"] == args.id]
        if row_df.empty:
            print(f"[ERROR] 未找到 battery_id={args.id}")
            sys.exit(1)
        row = row_df.iloc[0].to_dict()
    else:
        row = df.iloc[0].to_dict()

    result = predictor.predict_from_row(row, profile=args.profile)
    if "battery_id" not in result or not result["battery_id"]:
        result["battery_id"] = row.get("battery_id")
    if "cycle_life" in row and pd.notna(row["cycle_life"]):
        result["actual_cycles"] = int(float(row["cycle_life"]))
    print(BatteryPredictor.format_result(result))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="电池寿命预测命令行工具（v2 双版本部署入口）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--input", type=str, help="单个 JSON 文件路径")
    parser.add_argument("--batch", type=str, help="批量预测目录路径")
    parser.add_argument("--csv", type=str, help="特征 CSV 文件路径")
    parser.add_argument("--id", type=str, help="指定 battery_id（配合 --csv 使用）")
    parser.add_argument("--profile", type=str, help="显式指定 profile_key")
    parser.add_argument("--no-auto-select", action="store_true", help="禁用按可用圈数自动选择 profile")
    parser.add_argument("--profiles", action="store_true", help="列出所有可用 profile")
    parser.add_argument("--output", type=str, help="结果输出路径（JSON 或 CSV）")
    parser.add_argument(
        "--artifacts",
        type=str,
        default=None,
        help=f"模型文件目录，默认: {BASE_DIR / 'model_artifacts'}",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    artifact_dir = Path(args.artifacts) if args.artifacts else None
    try:
        predictor = BatteryPredictor(artifact_dir=artifact_dir)
    except FileNotFoundError as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)

    if args.profiles:
        print_profiles(predictor)
        if not any([args.input, args.batch, args.csv]):
            return

    if not any([args.input, args.batch, args.csv]):
        parser.print_help()
        return

    if args.input:
        cmd_single(args, predictor)
    elif args.batch:
        cmd_batch(args, predictor)
    elif args.csv:
        cmd_csv(args, predictor)


if __name__ == "__main__":
    main()
