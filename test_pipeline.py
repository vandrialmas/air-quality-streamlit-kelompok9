"""Regression checks for leakage, stored metrics, chronological prediction and fuzzy decisions."""
from io import BytesIO
import unittest

import numpy as np
import pandas as pd

from air_data import FEATURES, MIN_STEPS, TARGET, fit_transform, make_windows, prepare, read_data
from fuzzy_system import fuzzy_detail
from inference import DEFAULT, forecast, load_run
from train import metrics


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runinfo = load_run()
        cls.example = pd.read_csv(DEFAULT / "contoh_sensor.csv")
        cls.results = pd.read_csv(DEFAULT / "test_predictions.csv")

    def test_checkpoint_reproduces_test_prediction(self):
        prediction = forecast(self.example).iloc[0]
        target = pd.Timestamp(self.example.timestamp.iloc[-1]) + pd.Timedelta(hours=1)
        self.assertEqual(prediction.timestamp_target, target)
        actual = self.results.set_index("timestamp_target").loc[str(target), "hybrid"]
        self.assertAlmostEqual(prediction.CO_mg_m3, actual, places=5)
        self.assertEqual(forecast(BytesIO(self.example.to_csv(index=False).encode())).iloc[0].prioritas,
                         prediction.prioritas)

    def test_four_independent_results(self):
        self.assertEqual(len(self.results), self.runinfo["data"]["splits"]["test"]["n"])
        for key, spec in self.runinfo["models"].items():
            recalculated = metrics(self.results.aktual.to_numpy(), self.results[key].to_numpy())
            for m in ["mae", "rmse", "r2", "bias"]:
                self.assertAlmostEqual(spec["test"][m], recalculated[m], places=6)

    def test_validation_convergence(self):
        for group in ["ga", "pso_full", "pso_ga"]:
            for log in self.runinfo[group]:
                self.assertTrue(np.all(np.diff(log["history"]) <= 1e-12))
                self.assertGreater(len(log["candidates"]), 1)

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
        for column, value in [(self.example.columns[1], -1), ("RH", 101), ("T", -274),
                              (self.example.columns[1], 1e100)]:
            # Test known fields independently of the channels selected by the stored model.
            bad = self.example.copy()
            bad[column] = value
            with self.subTest(column=column, value=value), self.assertRaises(ValueError):
                forecast(bad)
        sentinel = self.example.copy()
        sentinel.loc[0, self.example.columns[1]] = -200
        self.assertTrue(np.isfinite(forecast(sentinel).iloc[0].CO_mg_m3))

    def test_short_training_series_fails_before_window_construction(self):
        frame = pd.DataFrame(1., columns=[*FEATURES, TARGET],
                             index=pd.date_range("2020-01-01", periods=3, freq="h"))
        with self.assertRaisesRegex(ValueError, "terlalu pendek"):
            prepare(frame)

    def test_true_hour_ahead_and_train_only_transform(self):
        n = 160
        frame = pd.DataFrame(np.repeat(np.arange(n)[:, None], len(FEATURES) + 1, axis=1).astype(float),
                             columns=[*FEATURES, TARGET], index=pd.date_range("2020-01-01", periods=n, freq="h"))
        frame.loc[frame.index[120], TARGET] = np.nan
        prep, x, _, splits, (cut, _) = prepare(frame)
        changed = frame.copy()
        changed.iloc[cut:] = 9000
        self.assertEqual(prep, fit_transform(changed, cut))
        self.assertNotIn(120, splits["val"])
        i = int(splits["test"][0])
        np.testing.assert_equal(make_windows(x, 6)[i-6], x[i-6:i])
        for earlier, later in [("train", "val"), ("val", "test")]:
            self.assertLess(max(splits[earlier]), min(splits[later]))

    def test_fuzzy_boundaries_and_monotonicity(self):
        grid = np.linspace(0, 15, 1501)
        scores = np.array([fuzzy_detail(x)[0] for x in grid])
        self.assertTrue(np.all(np.diff(scores) >= -1e-10))
        self.assertTrue(((scores >= 0) & (scores <= 100)).all())
        self.assertAlmostEqual(fuzzy_detail(3)[0], 37.5, places=5)
        for invalid in [-1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                fuzzy_detail(invalid)


if __name__ == "__main__":
    unittest.main()
