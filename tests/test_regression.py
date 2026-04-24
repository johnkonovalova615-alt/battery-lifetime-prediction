from __future__ import annotations

import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
SAMPLE_JSON = BASE_DIR / "FastCharge (1)" / "FastCharge_000000_CH19_structure.json"


class DeploymentRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        sys.path.insert(0, str(BASE_DIR))
        from predictor import BatteryPredictor

        cls.predictor = BatteryPredictor()
        cls.sample_data = json.loads(SAMPLE_JSON.read_text(encoding="utf-8"))

    def test_predictor_loads_v2_models(self) -> None:
        self.assertEqual(self.predictor.deployment_version, "v2")

        profile_keys = {profile["profile_key"] for profile in self.predictor.list_profiles()}
        self.assertIn("window100_high_accuracy", profile_keys)
        self.assertIn("window80_balanced", profile_keys)

        default_meta = self.predictor.get_profile_meta()
        self.assertEqual(default_meta["profile_key"], "window100_high_accuracy")
        self.assertEqual(default_meta["model_name"], "ExtraTrees")

    def test_run_predict_profiles_command(self) -> None:
        completed = subprocess.run(
            [sys.executable, "run_predict.py", "--profiles"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("window100_high_accuracy", completed.stdout)
        self.assertIn("window80_balanced", completed.stdout)

    def test_sample_prediction_stays_near_expected_value(self) -> None:
        result = self.predictor.predict_from_data(self.sample_data)

        self.assertEqual(result["deployment_version"], "v2")
        self.assertEqual(result["profile_key"], "window100_high_accuracy")
        self.assertEqual(result["available_cycles"], 491)
        self.assertGreaterEqual(result["predicted_cycles"], 490)
        self.assertLessEqual(result["predicted_cycles"], 500)

    def test_under_80_cycles_is_rejected(self) -> None:
        short_data = copy.deepcopy(self.sample_data)
        summary = short_data["summary"]
        for key, value in list(summary.items()):
            if isinstance(value, list):
                summary[key] = value[:50]

        with self.assertRaisesRegex(ValueError, "至少需要 80 圈"):
            self.predictor.predict_from_data(short_data)


if __name__ == "__main__":
    unittest.main()
