"""Regression checks for Colab-v1 artifacts, 2-layer Elman RNN inference, and 5-level Fuzzy."""
from io import BytesIO
import unittest

import numpy as np
import pandas as pd

from air_data import read_data
from fuzzy_system import fuzzy_detail
from inference import DEFAULT, MODEL_KEYS, forecast, load_run


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runinfo = load_run()
        cls.example = pd.read_csv(DEFAULT / "contoh_sensor.csv")
        cls.results_co = pd.read_csv(DEFAULT / "test_predictions_co.csv")
        cls.results_nox = pd.read_csv(DEFAULT / "test_predictions_nox.csv")

    def test_colab_ga_and_pso_metadata(self):
        self.assertEqual(self.runinfo["data"]["complete_rows"], 827)
        self.assertEqual(len(self.runinfo["feature_cols"]), 11)
        self.assertEqual(self.runinfo["best_ga_bits"], "11010101100")
        self.assertEqual(len(self.runinfo["selected_features"]), 6)
        self.assertEqual(self.runinfo["best_pso_seed"], 42)
        expected_pso_keys = {"seq_len", "hidden_units", "learning_rate", "dropout", "batch_size", "l2_reg"}
        self.assertEqual(set(self.runinfo["pso_best_params"].keys()), expected_pso_keys)

    def test_checkpoint_reproduces_colab_test_prediction(self):
        prediction = forecast(self.example).iloc[-1]
        target = pd.Timestamp(self.example.timestamp.iloc[-1]) + pd.Timedelta(hours=1)
        self.assertEqual(prediction.timestamp_target, target)
        actual_co = self.results_co.set_index("timestamp_target").loc[str(target), "hybrid"]
        actual_nox = self.results_nox.set_index("timestamp_target").loc[str(target), "hybrid"]
        self.assertAlmostEqual(prediction.CO_mg_m3, actual_co, places=4)
        self.assertAlmostEqual(prediction.NOx_ppb, actual_nox, places=3)
        from_csv = forecast(BytesIO(self.example.to_csv(index=False).encode())).iloc[-1]
        self.assertEqual(from_csv.prioritas, prediction.prioritas)

    def test_four_models_present_in_results(self):
        self.assertEqual(set(self.runinfo["models"].keys()), set(MODEL_KEYS))
        for mk in MODEL_KEYS:
            self.assertIn("CO(GT)", self.runinfo["models"][mk]["test"])
            self.assertIn("NOx(GT)", self.runinfo["models"][mk]["test"])

    def test_csv_header_and_empty_errors_are_actionable(self):
        invalid_files = [
            b"",
            b"\n\n",
            b"timestamp,T,T\n2005-02-05 02:00:00,14,15\n",
            b'timestamp,T\n"2005-02-05 02:00:00,14\n',
        ]
        for contents in invalid_files:
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                read_data(BytesIO(contents), [])

    def test_two_input_fuzzy_boundaries_and_monotonicity(self):
        self.assertLess(fuzzy_detail(0.0, 0.0)[0], fuzzy_detail(4.0, 300.0)[0])
        self.assertLess(fuzzy_detail(4.0, 300.0)[0], fuzzy_detail(10.0, 800.0)[0])
        diag = [fuzzy_detail(c, n)[0] for c, n in [(0, 0), (2.5, 200), (4.5, 350), (7.0, 600), (10.5, 900)]]
        self.assertTrue(np.all(np.diff(diag) >= 0))
        for bad_co, bad_nox in [(-1, 100), (2, -5), (np.nan, 100), (2, np.inf)]:
            with self.assertRaises(ValueError):
                fuzzy_detail(bad_co, bad_nox)


if __name__ == "__main__":
    unittest.main()
