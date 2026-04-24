from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

import phase4b_early_cycle_limits as p4b


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_ARTIFACT_DIR = BASE_DIR / "model_artifacts"
PHASE2_FEATURE_CSV = BASE_DIR / "results_phase2" / "features_fusion_phase2.csv"


V1_FEATURE_LABELS = {
    "M01_dQ_100_10": "ΔQ(100-10) 放电容量衰减量",
    "M03_EE_slope": "能量效率斜率",
    "M07_EE_mean": "前 10-100 圈平均能量效率",
    "U01_dq_var_100_2": "ΔQ(100-2) 方差",
    "U02_dq_min_100_2": "ΔQ(100-2) 最小值",
    "U03_dq_skew": "ΔQ(100-2) 偏度",
    "U04_dq_var_100_10": "ΔQ(100-10) 方差",
    "U05_dq_min_100_10": "ΔQ(100-10) 最小值",
}


V2_PROFILE_TEXT = {
    "window100_high_accuracy": {
        "display_name": "V2-100圈高精度版",
        "description": "基于 Phase 4D 最优窗口的部署模型，适合已拥有 100 圈数据时追求更高精度。",
    },
    "window80_balanced": {
        "display_name": "V2-80圈平衡版",
        "description": "基于 Phase 4D 最佳平衡窗口的部署模型，适合未见协议场景下兼顾提前量与稳健性。",
    },
}


class BatteryPredictor:
    def __init__(self, artifact_dir: Optional[Path] = None, profile: Optional[str] = None):
        self.artifact_dir = Path(artifact_dir) if artifact_dir else DEFAULT_ARTIFACT_DIR
        self.deployment_version = "unknown"
        self.profiles: Dict[str, Dict[str, Any]] = {}
        self.default_profile_key: Optional[str] = None
        self.active_profile_key: Optional[str] = None
        self.model = None
        self.feature_names: List[str] = []
        self.meta: Dict[str, Any] = {}
        self.load_notes: List[str] = []
        self._v2_rebuild_attempted = False
        self._v1_rebuild_attempted = False

        manifest_path = self.artifact_dir / "deployment_profiles_v2.json"
        if manifest_path.exists():
            self._load_v2_manifest(manifest_path)
        else:
            self._load_v1_artifacts()

        target_profile = profile or self.default_profile_key
        if target_profile is None:
            raise FileNotFoundError("未找到可用模型。")
        self.set_active_profile(target_profile)

    def _load_v2_manifest(self, manifest_path: Path, allow_rebuild: bool = True) -> None:
        with manifest_path.open("r", encoding="utf-8") as fh:
            manifest = json.load(fh)

        self.deployment_version = str(manifest.get("deployment_version", "v2"))
        self.default_profile_key = str(manifest.get("default_profile", "window100_high_accuracy"))

        profiles = manifest.get("profiles", [])
        if not profiles:
            raise FileNotFoundError(f"v2 manifest 中没有 profile: {manifest_path}")

        loaded_profiles: Dict[str, Dict[str, Any]] = {}
        try:
            for raw_meta in profiles:
                meta = dict(raw_meta)
                profile_key = str(meta["profile_key"])
                profile_text = V2_PROFILE_TEXT.get(profile_key, {})
                meta["display_name"] = profile_text.get("display_name", meta.get("display_name", profile_key))
                meta["description"] = profile_text.get("description", meta.get("description", ""))
                meta["required_cycles"] = int(meta.get("window_end_cycle", 100))

                model_path = BASE_DIR / Path(str(meta["artifact_path"]))
                if not model_path.exists():
                    raise FileNotFoundError(f"缺少部署模型文件: {model_path}")

                meta["model_path"] = model_path
                meta["model"] = joblib.load(model_path)

                feature_names = list(meta.get("feature_names", []))
                meta["feature_names"] = feature_names
                meta["feature_labels"] = {
                    name: str(meta.get("feature_labels", {}).get(name, name))
                    for name in feature_names
                }
                meta["feature_fill_values"] = self._resolve_v2_fill_values(meta)
                loaded_profiles[profile_key] = meta
        except Exception as exc:
            if allow_rebuild and not self._v2_rebuild_attempted:
                self._rebuild_v2_artifacts(exc)
                return self._load_v2_manifest(manifest_path, allow_rebuild=False)
            raise RuntimeError(
                f"加载 v2 部署模型失败，且自动重建未能修复问题。原始错误: {exc}"
            ) from exc

        self.profiles = loaded_profiles
        if self.default_profile_key not in self.profiles:
            self.default_profile_key = next(iter(self.profiles))

    def _load_v1_artifacts(self, allow_rebuild: bool = True) -> None:
        model_path = self.artifact_dir / "voting_ensemble_v1.pkl"
        features_path = self.artifact_dir / "feature_names_v1.json"
        meta_path = self.artifact_dir / "model_meta_v1.json"

        for path in [model_path, features_path, meta_path]:
            if not path.exists():
                raise FileNotFoundError(f"缺少模型文件: {path}")

        try:
            with features_path.open("r", encoding="utf-8") as fh:
                feature_names = json.load(fh)
            with meta_path.open("r", encoding="utf-8") as fh:
                raw_meta = json.load(fh)

            feature_labels = {name: V1_FEATURE_LABELS.get(name, name) for name in feature_names}
            meta = {
                **raw_meta,
                "profile_key": "legacy_v1",
                "display_name": "V1-100圈兼容版",
                "description": "Phase 3 单模型兼容入口，仅在 v2 双版本部署不可用时回退。",
                "required_cycles": 100,
                "window_end_cycle": 100,
                "feature_names": list(feature_names),
                "feature_labels": feature_labels,
                "feature_fill_values": self._load_v1_fill_values(feature_names),
                "model_path": model_path,
                "model": joblib.load(model_path),
            }
        except Exception as exc:
            if allow_rebuild and not self._v1_rebuild_attempted:
                self._rebuild_v1_artifacts(exc)
                return self._load_v1_artifacts(allow_rebuild=False)
            raise RuntimeError(
                f"加载 v1 兼容模型失败，且自动重建未能修复问题。原始错误: {exc}"
            ) from exc

        self.deployment_version = "v1"
        self.default_profile_key = "legacy_v1"
        self.profiles = {"legacy_v1": meta}

    def _rebuild_v2_artifacts(self, cause: Exception) -> None:
        self._v2_rebuild_attempted = True
        self.load_notes.append(f"检测到 v2 模型与当前环境不兼容，开始自动重建。原因: {cause}")
        try:
            import phase4_final_model_export as exporter

            exporter.main()
            self.load_notes.append("已使用当前环境成功重建 v2 部署模型。")
        except Exception as rebuild_exc:  # pragma: no cover
            self.load_notes.append(f"v2 自动重建失败: {rebuild_exc}")
            raise RuntimeError(
                f"检测到 v2 模型与当前环境不兼容，尝试自动重建失败。原始错误: {cause}; 重建错误: {rebuild_exc}"
            ) from rebuild_exc

    def _rebuild_v1_artifacts(self, cause: Exception) -> None:
        self._v1_rebuild_attempted = True
        self.load_notes.append(f"检测到 v1 模型与当前环境不兼容，开始自动重建。原因: {cause}")
        try:
            import phase3_model_export as exporter

            exporter.main()
            self.load_notes.append("已使用当前环境成功重建 v1 兼容模型。")
        except Exception as rebuild_exc:  # pragma: no cover
            self.load_notes.append(f"v1 自动重建失败: {rebuild_exc}")
            raise RuntimeError(
                f"检测到 v1 模型与当前环境不兼容，尝试自动重建失败。原始错误: {cause}; 重建错误: {rebuild_exc}"
            ) from rebuild_exc

    def _resolve_v2_fill_values(self, profile_meta: Dict[str, Any]) -> Dict[str, float]:
        feature_names = list(profile_meta.get("feature_names", []))
        raw_fill = profile_meta.get("feature_fill_values", {})
        if raw_fill:
            return {name: float(raw_fill.get(name, 0.0)) for name in feature_names}

        window = int(profile_meta.get("window_end_cycle", 100))
        feature_csv = BASE_DIR / "results_phase4" / "phase4b_features" / f"phase4b_fastcharge_features_w{window:03d}.csv"
        if not feature_csv.exists():
            return {name: 0.0 for name in feature_names}

        df = pd.read_csv(feature_csv)
        fill_values = {}
        for name in feature_names:
            series = pd.to_numeric(df.get(name), errors="coerce")
            series = series.replace([np.inf, -np.inf], np.nan)
            median = series.median()
            fill_values[name] = 0.0 if pd.isna(median) else float(median)
        return fill_values

    def _load_v1_fill_values(self, feature_names: List[str]) -> Dict[str, float]:
        if not PHASE2_FEATURE_CSV.exists():
            return {name: 0.0 for name in feature_names}

        df = pd.read_csv(PHASE2_FEATURE_CSV)
        fill_values = {}
        for name in feature_names:
            series = pd.to_numeric(df.get(name), errors="coerce")
            series = series.replace([np.inf, -np.inf], np.nan)
            median = series.median()
            fill_values[name] = 0.0 if pd.isna(median) else float(median)
        return fill_values

    def list_profiles(self) -> List[Dict[str, Any]]:
        rows = []
        for profile_key, meta in self.profiles.items():
            rows.append(
                {
                    "profile_key": profile_key,
                    "display_name": meta.get("display_name", profile_key),
                    "description": meta.get("description", ""),
                    "required_cycles": int(meta.get("required_cycles", meta.get("window_end_cycle", 100))),
                    "feature_count": len(meta.get("feature_names", [])),
                    "feature_set_name": meta.get("feature_set_name", "-"),
                    "model_name": meta.get("model_name", type(meta["model"]).__name__),
                    "reference_r2_log10": meta.get("phase4d_reference_r2_log10"),
                    "reference_mape_percent": meta.get("phase4d_reference_mape_percent"),
                    "is_default": profile_key == self.default_profile_key,
                }
            )
        rows.sort(key=lambda item: (item["required_cycles"], item["profile_key"]), reverse=True)
        return rows

    def get_supported_profiles(self, available_cycles: int) -> List[Dict[str, Any]]:
        return [
            profile
            for profile in self.list_profiles()
            if available_cycles >= int(profile["required_cycles"])
        ]

    def get_recommended_profile(self, available_cycles: int) -> str:
        supported = self.get_supported_profiles(available_cycles)
        if not supported:
            minimum = min(
                int(meta.get("required_cycles", meta.get("window_end_cycle", 100)))
                for meta in self.profiles.values()
            )
            raise ValueError(f"当前样本仅有 {available_cycles} 圈数据，至少需要 {minimum} 圈才能预测。")

        if self.deployment_version == "v2":
            if available_cycles >= 100 and "window100_high_accuracy" in self.profiles:
                return "window100_high_accuracy"
            if available_cycles >= 80 and "window80_balanced" in self.profiles:
                return "window80_balanced"
        return supported[0]["profile_key"]

    def set_active_profile(self, profile_key: str) -> None:
        if profile_key not in self.profiles:
            valid = ", ".join(self.profiles)
            raise KeyError(f"未知 profile: {profile_key}。可选项: {valid}")

        self.active_profile_key = profile_key
        profile_meta = self.profiles[profile_key]
        self.model = profile_meta["model"]
        self.feature_names = list(profile_meta["feature_names"])
        self.meta = profile_meta

    def get_profile_meta(self, profile_key: Optional[str] = None) -> Dict[str, Any]:
        key = profile_key or self.active_profile_key
        if key is None or key not in self.profiles:
            raise KeyError("当前没有可用 profile。")

        meta = dict(self.profiles[key])
        meta.pop("model", None)
        meta.pop("model_path", None)
        return meta

    def detect_available_cycles(self, data: Dict[str, Any]) -> int:
        summary = data.get("summary", {})
        cycles = summary.get("cycle_index", [])
        if cycles:
            return int(len(cycles))
        return int(data.get("cycle_life", 0))

    def _resolve_profile_key(
        self,
        profile: Optional[str],
        available_cycles: Optional[int] = None,
        auto_select: bool = True,
    ) -> str:
        if profile is not None:
            if profile not in self.profiles:
                valid = ", ".join(self.profiles)
                raise KeyError(f"未知 profile: {profile}。可选项: {valid}")
            profile_key = profile
        elif auto_select and available_cycles is not None:
            profile_key = self.get_recommended_profile(available_cycles)
        elif self.active_profile_key is not None:
            profile_key = self.active_profile_key
        else:
            profile_key = self.default_profile_key or next(iter(self.profiles))

        required_cycles = int(self.profiles[profile_key].get("required_cycles", 100))
        if available_cycles is not None and available_cycles < required_cycles:
            raise ValueError(
                f"当前样本仅有 {available_cycles} 圈数据，profile `{profile_key}` 需要至少 {required_cycles} 圈。"
            )
        return profile_key

    def _sanitize_scalar(self, value: Any, default: float = 0.0) -> float:
        try:
            out = float(value)
        except Exception:
            return default
        if not math.isfinite(out):
            return default
        return out

    def _prepare_feature_row(self, row: Dict[str, Any], profile_meta: Dict[str, Any]) -> Dict[str, Any]:
        feature_values: Dict[str, float] = {}
        missing_features: List[str] = []
        fill_values = profile_meta.get("feature_fill_values", {})

        for name in profile_meta["feature_names"]:
            raw_value = row.get(name, np.nan)
            numeric = self._sanitize_scalar(raw_value, default=np.nan)
            if not math.isfinite(numeric):
                missing_features.append(name)
                numeric = self._sanitize_scalar(fill_values.get(name, 0.0), default=0.0)
            feature_values[name] = numeric

        return {
            "feature_values": feature_values,
            "missing_features": missing_features,
        }

    def _extract_features_v2(self, data: Dict[str, Any], profile_meta: Dict[str, Any]) -> Dict[str, Any]:
        battery_id = str(data.get("barcode") or data.get("cell_id") or "__input__")
        end_cycle = int(profile_meta["window_end_cycle"])
        row = p4b.extract_fastcharge_window_rows(data, battery_id=battery_id, end_cycle=end_cycle)
        available_cycles = self.detect_available_cycles(data)
        if row is None:
            raise ValueError(
                f"当前 JSON 仅包含 {available_cycles} 圈可用数据，无法提取 {end_cycle} 圈 profile 所需特征。"
            )
        prepared = self._prepare_feature_row(row, profile_meta)
        return {
            **prepared,
            "battery_id": battery_id,
            "actual_cycles": int(self._sanitize_scalar(row.get("cycle_life", available_cycles), default=available_cycles)),
            "available_cycles": available_cycles,
        }

    def _extract_features_v1(self, data: Dict[str, Any], profile_meta: Dict[str, Any]) -> Dict[str, Any]:
        summary = data.get("summary", {})
        available_cycles = self.detect_available_cycles(data)
        required_cycles = int(profile_meta.get("required_cycles", 100))
        if available_cycles < required_cycles:
            raise ValueError(f"当前 JSON 仅包含 {available_cycles} 圈数据，v1 兼容模型需要至少 {required_cycles} 圈。")

        def get_stats(key: str, start: int = 10, end: int = 100) -> tuple[float, float, float]:
            values = summary.get(key, [])
            if len(values) < end:
                return (np.nan, np.nan, np.nan)
            subset = np.asarray(values[start:end], dtype=float)
            subset = subset[np.isfinite(subset)]
            if len(subset) == 0:
                return (np.nan, np.nan, np.nan)
            if len(subset) == 1:
                return (float(np.mean(subset)), float(np.var(subset)), 0.0)
            slope = float(np.polyfit(np.arange(start, start + len(subset)), subset, 1)[0])
            return (float(np.mean(subset)), float(np.var(subset)), slope)

        ee_mean, _, ee_slope = get_stats("energy_efficiency")
        ir_mean, _, _ = get_stats("dc_internal_resistance")
        charge_key = "charge_duration" if "charge_duration" in summary else "charge_time"

        row: Dict[str, Any] = {
            "battery_id": str(data.get("barcode") or "__input__"),
            "cycle_life": available_cycles,
            "M01_dQ_100_10": np.nan,
            "M03_EE_slope": ee_slope,
            "M07_EE_mean": ee_mean,
            "U01_dq_var_100_2": np.nan,
            "U02_dq_min_100_2": np.nan,
            "U03_dq_skew": np.nan,
            "U04_dq_var_100_10": np.nan,
            "U05_dq_min_100_10": np.nan,
            "M02_Qd_slope": get_stats("discharge_capacity")[2],
            "M05_ChgTime_slope": get_stats(charge_key)[2],
            "M06_IR_mean": ir_mean,
        }

        discharge_capacity = summary.get("discharge_capacity", [])
        if len(discharge_capacity) >= 100:
            row["M01_dQ_100_10"] = float(discharge_capacity[99] - discharge_capacity[9])

        cycles_interpolated = data.get("cycles_interpolated", {})
        if "discharge_capacity" in cycles_interpolated and "cycle_index" in cycles_interpolated:
            cycle_index = np.asarray(cycles_interpolated["cycle_index"], dtype=np.int32)
            q_values = np.asarray(cycles_interpolated["discharge_capacity"], dtype=float)
            unique_cycles = np.unique(cycle_index)

            def get_cycle_q(cycle_value: int) -> Optional[np.ndarray]:
                positions = np.where(cycle_index == cycle_value)[0]
                if len(positions) < 1000:
                    return None
                return q_values[positions[:2000]]

            if len(unique_cycles) >= 100:
                q2 = get_cycle_q(unique_cycles[1])
                q10 = get_cycle_q(unique_cycles[9])
                q100 = get_cycle_q(unique_cycles[99])

                if q100 is not None and q2 is not None:
                    dq_100_2 = q100[: min(len(q100), len(q2))] - q2[: min(len(q100), len(q2))]
                    valid = dq_100_2[np.isfinite(dq_100_2)]
                    if len(valid) > 500:
                        row["U01_dq_var_100_2"] = float(np.log10(np.nanvar(valid) + 1e-10))
                        row["U02_dq_min_100_2"] = float(np.log10(abs(np.nanmin(valid)) + 1e-10))
                        row["U03_dq_skew"] = float(pd.Series(valid).skew())

                if q100 is not None and q10 is not None:
                    dq_100_10 = q100[: min(len(q100), len(q10))] - q10[: min(len(q100), len(q10))]
                    valid = dq_100_10[np.isfinite(dq_100_10)]
                    if len(valid) > 500:
                        row["U04_dq_var_100_10"] = float(np.log10(np.nanvar(valid) + 1e-10))
                        row["U05_dq_min_100_10"] = float(np.log10(abs(np.nanmin(valid)) + 1e-10))

        prepared = self._prepare_feature_row(row, profile_meta)
        return {
            **prepared,
            "battery_id": row["battery_id"],
            "actual_cycles": available_cycles,
            "available_cycles": available_cycles,
        }

    def _extract_features(self, data: Dict[str, Any]) -> Dict[str, float]:
        profile_meta = self.profiles[self.active_profile_key or self.default_profile_key]
        if self.deployment_version == "v2":
            return self._extract_features_v2(data, profile_meta)["feature_values"]
        return self._extract_features_v1(data, profile_meta)["feature_values"]

    def _build_confidence_interval(self, x_vector: np.ndarray, predicted_cycles: float) -> List[int]:
        estimators = getattr(self.model, "estimators_", None)
        if estimators:
            member_predictions = []
            for estimator in estimators:
                try:
                    pred_log = float(np.asarray(estimator.predict(x_vector)).ravel()[0])
                    member_predictions.append(float(np.power(10.0, pred_log)))
                except Exception:
                    continue
            if member_predictions:
                low = int(round(np.percentile(member_predictions, 2.5)))
                high = int(round(np.percentile(member_predictions, 97.5)))
                if low > high:
                    low, high = high, low
                return [max(low, 1), max(high, 1)]

        span = max(int(round(predicted_cycles * 0.15)), 50)
        low = max(int(round(predicted_cycles - span)), 1)
        high = max(int(round(predicted_cycles + span)), 1)
        return [low, high]

    def predict_from_row(self, feature_row: Dict[str, Any], profile: Optional[str] = None) -> Dict[str, Any]:
        profile_key = self._resolve_profile_key(profile, auto_select=False)
        if profile_key != self.active_profile_key:
            self.set_active_profile(profile_key)
        profile_meta = self.profiles[profile_key]

        prepared = self._prepare_feature_row(feature_row, profile_meta)
        x_df = pd.DataFrame([prepared["feature_values"]], columns=profile_meta["feature_names"])
        x_vector = x_df.to_numpy(dtype=float)

        pred_log = float(np.asarray(self.model.predict(x_vector)).ravel()[0])
        pred_cycles = float(np.power(10.0, pred_log))
        ci = self._build_confidence_interval(x_vector, pred_cycles)

        actual_cycles = None
        for key in ["cycle_life", "actual_cycles"]:
            if key in feature_row and pd.notna(feature_row[key]):
                actual_cycles = int(round(self._sanitize_scalar(feature_row[key], default=0.0)))
                break

        return {
            "deployment_version": self.deployment_version,
            "profile_key": profile_key,
            "profile_display_name": profile_meta.get("display_name", profile_key),
            "profile_description": profile_meta.get("description", ""),
            "required_cycles": int(profile_meta.get("required_cycles", 100)),
            "predicted_log10_cycles": round(pred_log, 6),
            "predicted_cycles": int(round(pred_cycles)),
            "confidence_interval": ci,
            "feature_values": prepared["feature_values"],
            "feature_labels": profile_meta.get("feature_labels", {}),
            "missing_features": prepared["missing_features"],
            "actual_cycles": actual_cycles,
            "battery_id": feature_row.get("battery_id"),
        }

    def predict_from_data(
        self,
        data: Dict[str, Any],
        profile: Optional[str] = None,
        auto_select: bool = True,
    ) -> Dict[str, Any]:
        available_cycles = self.detect_available_cycles(data)
        profile_key = self._resolve_profile_key(profile, available_cycles=available_cycles, auto_select=auto_select)
        if profile_key != self.active_profile_key:
            self.set_active_profile(profile_key)
        profile_meta = self.profiles[profile_key]

        if self.deployment_version == "v2":
            extracted = self._extract_features_v2(data, profile_meta)
        else:
            extracted = self._extract_features_v1(data, profile_meta)

        result = self.predict_from_row(
            {
                **extracted["feature_values"],
                "battery_id": extracted.get("battery_id"),
                "cycle_life": extracted.get("actual_cycles"),
            },
            profile=profile_key,
        )
        result["actual_cycles"] = extracted.get("actual_cycles")
        result["available_cycles"] = extracted.get("available_cycles", available_cycles)
        result["battery_id"] = extracted.get("battery_id")
        return result

    def predict_from_json(
        self,
        json_path: Path | str,
        profile: Optional[str] = None,
        auto_select: bool = True,
    ) -> Dict[str, Any]:
        path = Path(json_path)
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        result = self.predict_from_data(data, profile=profile, auto_select=auto_select)
        if not result.get("battery_id"):
            result["battery_id"] = path.stem
        return result

    def explain_from_feature_values(self, feature_row: Dict[str, Any], profile: Optional[str] = None) -> Dict[str, Any]:
        prediction = self.predict_from_row(feature_row, profile=profile)
        x_df = pd.DataFrame([prediction["feature_values"]], columns=self.feature_names)
        return {
            "profile_key": prediction["profile_key"],
            "x": x_df,
            "feature_labels": prediction["feature_labels"],
            "prediction": prediction,
        }

    @staticmethod
    def format_result(result: Dict[str, Any]) -> str:
        lines = [
            "=" * 56,
            "电池寿命预测结果",
            "=" * 56,
            f"部署版本: {result.get('deployment_version', 'unknown')}",
            f"使用 profile: {result.get('profile_display_name', result.get('profile_key', 'unknown'))}",
            f"所需圈数: {result.get('required_cycles', '-')}",
        ]

        available_cycles = result.get("available_cycles")
        if available_cycles is not None:
            lines.append(f"可用圈数: {available_cycles}")

        lines.extend(
            [
                f"预测寿命: {result['predicted_cycles']} 圈",
                f"预测 log10(寿命): {result['predicted_log10_cycles']:.4f}",
                f"置信区间: [{result['confidence_interval'][0]}, {result['confidence_interval'][1]}] 圈",
            ]
        )

        if result.get("actual_cycles"):
            lines.append(f"实际寿命: {result['actual_cycles']} 圈")
        if result.get("battery_id"):
            lines.append(f"电池 ID: {result['battery_id']}")
        if result.get("missing_features"):
            lines.append("缺失特征(已自动填补): " + ", ".join(result["missing_features"]))
        return "\n".join(lines)
