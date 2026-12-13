"""Regression checks for leakage, stored CO/NOx metrics, chronological prediction, and 2-input fuzzy."""
from io import BytesIO
import unittest

import numpy as np
import pandas as pd

from air_data import FEATURES, MIN_STEPS, TARGETS, fit_transform, make_windows, prepare, read_data
from fuzzy_system import fuzzy_detail
from inference import DEFAULT, forecast, load_run
from train import MODELS, metrics


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runinfo = load_run()
        cls.example = pd.read_csv(DEFAULT / "contoh_sensor.csv")
        cls.results_co = pd.read_csv(DEFAULT / "test_predictions_co.csv")
        cls.results_nox = pd.read_csv(DEFAULT / "test_predictions_nox.csv")

    def test_checkpoint_reproduces_test_prediction_for_co_and_nox(self):
        prediction = forecast(self.example).iloc[0]
        target = pd.Timestamp(self.example.timestamp.iloc[-1]) + pd.Timedelta(hours=1)
        self.assertEqual(prediction.timestamp_target, target)
        actual_co = self.results_co.set_index("timestamp_target").loc[str(target), "hybrid"]
        actual_nox = self.results_nox.set_index("timestamp_target").loc[str(target), "hybrid"]
        self.assertAlmostEqual(prediction.CO_mg_m3, actual_co, places=5)
        self.assertAlmostEqual(prediction.NOx_ppb, actual_nox, places=4)
        from_csv = forecast(BytesIO(self.example.to_csv(index=False).encode())).iloc[0]
        self.assertEqual(from_csv.prioritas, prediction.prioritas)

    def test_four_independent_results_for_both_targets(self):
        for tname, df in [("CO(GT)", self.results_co), ("NOx(GT)", self.results_nox)]:
            tres = self.runinfo["targets"][tname]
            self.assertEqual(len(df), tres["splits"]["test"]["n"])
            self.assertEqual(set(tres["models"].keys()), set(MODELS.keys()))
            for key, spec in tres["models"].items():
                recalculated = metrics(df.aktual.to_numpy(), df[key].to_numpy())
                for m in ["mae", "rmse", "r2", "bias"]:
                    self.assertAlmostEqual(spec["test"][m], recalculated[m], places=5)

    def test_validation_convergence_and_six_pso_params(self):
        expected_pso_keys = {"length", "units", "lr", "dropout", "batch_size", "l2"}
        for tname in TARGETS:
            tres = self.runinfo["targets"][tname]
            for group in ["ga", "pso_full", "pso_ga"]:
                for log in tres[group]:
                    self.assertTrue(np.all(np.diff(log["history"]) <= 1e-12))
                    self.assertGreater(len(log["candidates"]), 1)
                    if group.startswith("pso"):
                        self.assertEqual(set(log["parameters"].keys()), expected_pso_keys)

    def test_input_and_recency_checks(self):
        for bad in [self.example.iloc[1:], self.example.drop(columns=[self.example.columns[-1]]),
                    pd.concat([self.example, self.example.tail(1)]), self.example.drop(2)]:
            with self.assertRaises(ValueError):
                forecast(bad)
        bad = self.example.copy()
        bad.iloc[-MIN_STEPS:, 1] = -200
        self.assertEqual(forecast(bad).iloc[-1].prioritas, "Data kurang")

    def test_csv_header_and_empty_errors_are_actionable(self):
        invalid_files = [b"", b"\n\n", b"timestamp,T,T\n2005-02-05 02:00:00,14,15\n",
                         b'timestamp,T\n"2005-02-05 02:00:00,14\n',
                         b"timestamp,,T\n2005-02-05 02:00:00,55,14\n"]
        for contents in invalid_files:
            with self.subTest(contents=contents), self.assertRaises(ValueError):
                read_data(BytesIO(contents), [])

    def test_uci_decimal_comma_and_blank_trailing_columns(self):
        contents = b"Date;Time;T;RH;;\n05/02/2005;02.00.00;14,2;55,1;;\n"
        result = read_data(BytesIO(contents), ["T", "RH"])
        self.assertEqual(list(result.columns), ["T", "RH"])
        self.assertEqual(result.index[0], pd.Timestamp("2005-02-05 02:00:00"))
        self.assertAlmostEqual(result.iloc[0]["T"], 14.2)

    def test_timezones_and_non_hourly_times_report_validation_errors(self):
        for timestamp in ["2005-02-05T02:00:00Z", "2005-02-05T02:00:00+08:00",
                          "2005-02-05 02:30:00", "bukan waktu"]:
            bad = self.example.copy()
            bad.loc[0, "timestamp"] = timestamp
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                forecast(bad)

    def test_invalid_physical_values_and_numeric_overflow(self):
        for column, value in [(self.example.columns[1], -1), ("RH", 101), ("CO(GT)", -5),
                              ("NOx(GT)", -10), (self.example.columns[1], 1e100)]:
            bad = self.example.copy()
            bad[column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                forecast(bad)
        sentinel = self.example.copy()
        sentinel.loc[0, self.example.columns[1]] = -200
        out = forecast(sentinel).iloc[0]
        self.assertTrue(np.isfinite(out.CO_mg_m3) and np.isfinite(out.NOx_ppb))

    def test_short_training_series_fails_before_window_construction(self):
        frame = pd.DataFrame(1., columns=FEATURES,
                             index=pd.date_range("2020-01-01", periods=3, freq="h"))
        with self.assertRaisesRegex(ValueError, "terlalu pendek"):
            prepare(frame, target="CO(GT)")

    def test_true_hour_ahead_and_train_only_transform(self):
        n = 160
        frame = pd.DataFrame(np.repeat(np.arange(n)[:, None], len(FEATURES), axis=1).astype(float),
                             columns=FEATURES, index=pd.date_range("2020-01-01", periods=n, freq="h"))
        frame.loc[frame.index[120], "NOx(GT)"] = np.nan
        prep, x, _, splits, (cut, _) = prepare(frame, target="NOx(GT)")
        changed = frame.copy()
        changed.iloc[cut:] = 9000
        self.assertEqual(prep, fit_transform(changed, cut, target="NOx(GT)"))
        self.assertNotIn(120, splits["val"])
        i = int(splits["test"][0])
        np.testing.assert_equal(make_windows(x, 6)[i - 6], x[i - 6:i])
        for earlier, later in [("train", "val"), ("val", "test")]:
            self.assertLess(max(splits[earlier]), min(splits[later]))

    def test_two_input_fuzzy_boundaries_and_monotonicity(self):
        co_grid = np.linspace(0, 15, 151)
        scores_co = np.array([fuzzy_detail(x, 0.0)[0] for x in co_grid])
        self.assertTrue(((scores_co >= 0) & (scores_co <= 100)).all())
        self.assertLess(fuzzy_detail(0.0, 0.0)[0], fuzzy_detail(4.0, 300.0)[0])
        self.assertLess(fuzzy_detail(4.0, 300.0)[0], fuzzy_detail(10.0, 800.0)[0])
        # Diagonal severity progression across the 5 linguistic centers
        diag = [fuzzy_detail(c, n)[0] for c, n in [(0, 0), (2, 150), (4, 300), (7, 550), (10, 800)]]
        self.assertTrue(np.all(np.diff(diag) >= 0))
        for bad_co, bad_nox in [(-1, 100), (2, -5), (np.nan, 100), (2, np.inf)]:
            with self.assertRaises(ValueError):
                fuzzy_detail(bad_co, bad_nox)


if __name__ == "__main__":
    unittest.main()
