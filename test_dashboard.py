"""Exercise all 8 Streamlit pages, Light/Dark mode toggle, Colab 6-HP PSO view, and inference routes."""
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
                for hp in ["seq_len", "hidden_units", "learning_rate", "dropout", "batch_size", "l2_reg"]:
                    self.assertIn(hp, pso_cols)
            if label == "Prediksi dan simulasi":
                self.predict_button(a).click().run()
                self.assertFalse(a.exception)
                self.assertEqual(a.metric[0].value, f"{expected.CO_mg_m3:.3f} mg/m³")
                self.assertEqual(a.metric[1].value, f"{expected.NOx_ppb:.1f} ppb")
                self.assertEqual(a.metric[2].value, f"{expected.skor:.2f} / 100")
                self.assertIn(expected.prioritas, a.success[0].value)

        self.assertIn("Mode Gelap", self.theme_button(a).label)
        self.theme_button(a).click().run()
        self.assertFalse(a.exception)
        self.assertIn("Mode Terang", self.theme_button(a).label)
        for label in a.sidebar.radio[0].options:
            a.sidebar.radio[0].set_value(label).run()
            self.assertFalse(a.exception, f"Dark mode failed on {label}")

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
                    self.assertAlmostEqual(values.iloc[0].CO_mg_m3, expected.CO_mg_m3, places=4)
                    self.assertAlmostEqual(values.iloc[0].NOx_ppb, expected.NOx_ppb, places=3)
                else:
                    self.assertTrue(any("Kolom wajib" in e.value for e in a.error))


if __name__ == "__main__":
    unittest.main()
