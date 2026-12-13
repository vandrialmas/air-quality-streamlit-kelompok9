"""Exercise Streamlit pages, Light/Dark mode toggle, 6-HP PSO view, both inference routes, and bad CSVs."""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import unittest

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest
from inference import DEFAULT, forecast


class DashboardTests(unittest.TestCase):
    def open_app(self, page=None):
        app = AppTest.from_file(str(Path(__file__).with_name("app.py")), default_timeout=35).run()
        if page:
            app.sidebar.radio[0].set_value(page).run()
        self.assertFalse(app.exception)
        return app

    @staticmethod
    def predict_button(app):
        return next(button for button in app.button if button.label == "Hitung prakiraan")

    @staticmethod
    def theme_button(app):
        return next(button for button in app.button if "Mode Gelap" in button.label or "Mode Terang" in button.label)

    def test_pages_light_and_dark_mode_and_manual_forecast(self):
        expected = forecast(pd.read_csv(DEFAULT / "contoh_sensor.csv"), DEFAULT).iloc[-1]
        a = self.open_app()
        for label in a.sidebar.radio[0].options:
            a.sidebar.radio[0].set_value(label).run()
            self.assertFalse(a.exception, label)
            if label == "Optimasi PSO":
                pso_cols = list(a.dataframe[0].value.columns)
                for hp in ["length (jam)", "units", "lr", "dropout", "batch_size", "l2"]:
                    self.assertIn(hp, pso_cols)
            if label == "Prediksi dan simulasi":
                self.predict_button(a).click().run()
                self.assertFalse(a.exception)
                self.assertEqual(a.metric[0].value, f"{expected.CO_mg_m3:.3f} mg/m³")
                self.assertEqual(a.metric[1].value, f"{expected.NOx_ppb:.1f} ppb")
                self.assertEqual(a.metric[2].value, f"{expected.skor:.2f} / 100")
                self.assertIn(expected.prioritas, a.success[0].value)

        # Toggle Dark Mode from top-of-page button and verify all pages render without error
        self.assertIn("Mode Gelap", self.theme_button(a).label)
        self.theme_button(a).click().run()
        self.assertFalse(a.exception)
        self.assertIn("Mode Terang", self.theme_button(a).label)
        for label in a.sidebar.radio[0].options:
            a.sidebar.radio[0].set_value(label).run()
            self.assertFalse(a.exception, f"Dark mode failed on {label}")

    def test_manual_result_survives_rerun_and_navigation(self):
        app = self.open_app("Prediksi dan simulasi")
        self.predict_button(app).click().run()
        expected = [(metric.label, metric.value) for metric in app.metric]
        self.assertTrue(expected)
        app.run()
        self.assertFalse(app.exception)
        self.assertEqual([(metric.label, metric.value) for metric in app.metric], expected)
        app.sidebar.radio[0].set_value("Ringkasan").run()
        app.sidebar.radio[0].set_value("Prediksi dan simulasi").run()
        self.assertFalse(app.exception)
        self.assertEqual([(metric.label, metric.value) for metric in app.metric], expected)

    def test_changed_manual_input_requires_recalculation(self):
        app = self.open_app("Prediksi dan simulasi")
        self.predict_button(app).click().run()
        edited = pd.read_csv(DEFAULT / "contoh_sensor.csv")
        edited.iloc[-1, 1] += 10
        with patch.object(st, "data_editor", return_value=edited):
            app.run()
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertTrue(any("Masukan berubah" in item.value for item in app.info))

    def test_comparison_date_filter_and_actual_only_chart(self):
        app = self.open_app("Perbandingan model")
        first = app.date_input[0].value[0]
        app.date_input[0].set_value((first,)).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Pilih tanggal awal dan akhir" in item.value for item in app.info))

        predictions = pd.read_csv(DEFAULT / "test_predictions_co.csv", parse_dates=["timestamp_target"])
        counts = predictions.set_index("timestamp_target").resample("D").size()
        missing_day = counts[counts.eq(0)].index[0].date()
        app.date_input[0].set_value((missing_day, missing_day)).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("Tidak ada target uji" in item.value for item in app.info))

        app.date_input[0].set_value((first, first)).run()
        app.multiselect[0].set_value([]).run()
        self.assertFalse(app.exception)
        self.assertFalse(any("Tidak ada target uji" in item.value for item in app.info))
        self.assertTrue(any("target ditampilkan" in item.value for item in app.caption))

    def test_uploaded_csv_and_missing_column(self):
        sample = (DEFAULT / "contoh_sensor.csv").read_bytes()
        expected = forecast(pd.read_csv(DEFAULT / "contoh_sensor.csv"), DEFAULT).iloc[0]
        for contents, valid in [(sample, True), (b"timestamp,T\n2005-02-05 02:00:00,14\n", False)]:
            with patch.object(st, "file_uploader", side_effect=lambda label, **kw:
                              BytesIO(contents) if label == "Riwayat per jam" else None):
                a = self.open_app("Prediksi dan simulasi")
                if valid:
                    values = a.dataframe[-1].value
                    self.assertEqual(values.iloc[0].prioritas, expected.prioritas)
                    self.assertAlmostEqual(values.iloc[0].CO_mg_m3, expected.CO_mg_m3, places=5)
                    self.assertAlmostEqual(values.iloc[0].NOx_ppb, expected.NOx_ppb, places=4)
                else:
                    self.assertTrue(any("Kolom wajib" in e.value for e in a.error))

    def test_empty_uploaded_csv_has_readable_error(self):
        with patch.object(st, "file_uploader", side_effect=lambda label, **kw:
                          BytesIO(b"") if label == "Riwayat per jam" else None):
            app = self.open_app("Prediksi dan simulasi")
            self.assertTrue(app.error)


if __name__ == "__main__":
    unittest.main()
