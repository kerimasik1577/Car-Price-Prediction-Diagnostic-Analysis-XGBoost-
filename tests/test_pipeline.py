"""Unit and regression tests for grouped evaluation and raw listing serving."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from car_price.data import enrich, group_ids, normalize, read_training, split_title
from car_price.evaluate import comparable_baseline, evaluate
from car_price.model import CarPriceModel, crossfit, fit


def fixture() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Twelve rows with six observable listing groups and varying labels within groups."""
    rows = pd.DataFrame([
        {"title": title, "mileage": miles, "year": year, "fuel": fuel, "engine_l": engine}
        for title, miles, year, fuel, engine in [
            ("Land Rover Discovery", 47000, 2015, "Diesel", "2.0L"),
            ("Alfa Romeo Mito", 50000, 2017, "Petrol", 1.4),
            ("BMW 3 Series", 70000, 2013, "Diesel", None),
            ("Ford Fiesta", 34000, 2018, "Petrol", 1.0),
            ("MINI Hatch", 31000, 2020, "Petrol", 1.5),
            ("Audi A3", 49000, 2017, "Diesel", 1.6),
        ] for _ in range(2)
    ])
    raw = normalize(rows)
    price = np.array([12000, 12200, 5100, 5150, 6100, 6000, 7500, 7450, 10000, 10100, 9450, 9500], dtype=float)
    return raw, price, group_ids(raw)


class CarPipelineTests(unittest.TestCase):
    def test_normalization_and_multiword_makes(self):
        raw = normalize(pd.DataFrame([{"title": " Land  Rover Discovery ", "Mileage(miles)": 25000,
                                       "Registration_Year": 2018, "Engine": " 2.0 L "}]))
        self.assertEqual(raw.engine_l.iat[0], 2.0)
        self.assertEqual(split_title(raw.title.iat[0]), ("land rover", "discovery"))
        self.assertEqual(split_title("alfa romeo mito"), ("alfa romeo", "mito"))
        self.assertEqual(split_title("mercedes-benz c class"), ("mercedes benz", "c class"))

    def test_invalid_raw_values_are_rejected(self):
        sample = {"title": "Ford Fiesta", "mileage": 60000, "year": 2017}
        for col, value in [("mileage", -1), ("mileage", "inf"), ("year", 2040), ("owners", 1.9), ("engine_l", "bad")]:
            with self.subTest(col=col), self.assertRaises(ValueError):
                normalize(pd.DataFrame([{**sample, col: value}]))
        with self.assertRaisesRegex(ValueError, "Missing required"):
            normalize(pd.DataFrame([{"title": "Ford Fiesta"}]))

    def test_price_and_export_index_do_not_change_groups(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "sample.csv"
            pd.DataFrame([{"title": " Ford  Fiesta ", "Mileage(miles)": 12, "Registration_Year": 2018, "Price": 600},
                          {"title": "ford fiesta", "Mileage(miles)": 12, "Registration_Year": 2018, "Price": 800}]).to_csv(out)
            _, value, groups = read_training(out)
        self.assertNotEqual(value[0], value[1])
        self.assertEqual(groups[0], groups[1])

    def test_crossfitting_excludes_own_group_labels(self):
        raw, value, groups = fixture()
        features = enrich(raw, 2026)
        original = crossfit(features, np.log1p(value), groups)
        altered = value.copy()
        altered[:2] *= 50
        changed = crossfit(features, np.log1p(altered), groups)
        np.testing.assert_allclose(original[:2], changed[:2], rtol=0, atol=0)
        self.assertFalse(np.array_equal(original[2:], changed[2:]))

    def test_shared_folds_have_no_group_overlap(self):
        raw, value, groups = fixture()
        report, predictions = evaluate(raw, value, groups)
        self.assertEqual(len(report["folds"]), 5)
        self.assertEqual(report["xgboost"]["n"], 12)
        self.assertEqual(report["comparable_median"]["n"], 12)
        self.assertTrue(all(f["overlapping_groups"] == 0 for f in report["folds"]))
        self.assertTrue(all(predictions.groupby(groups)["fold"].nunique().eq(1)))

    def test_baseline_uses_train_only_fallback(self):
        raw, value, _ = fixture()
        features = enrich(raw, 2026)
        price = comparable_baseline(features.iloc[:2], value[:2], features.iloc[2:3])
        self.assertEqual(price[0], 12100)

    def test_unknown_input_and_artifact_roundtrip(self):
        raw, value, groups = fixture()
        model = fit(raw, value, groups)
        row = pd.DataFrame([{"title": "Unknown Vehicle", "year": 2023, "mileage": 10000, "fuel": "Unknown"}])
        self.assertFalse(model.support(row)["known_model"])
        self.assertEqual(model.support(row)["outside_training_range"], ["year", "mileage"])
        self.assertTrue(np.isfinite(model.predict(row)).all())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            model.save(path, "fixture")
            clone = CarPriceModel.load(path)
            np.testing.assert_array_equal(model.predict(row), clone.predict(row))
            manifest = json.loads((path / "pipeline.json").read_text())
            self.assertEqual(manifest["source_sha256"], "fixture")
            (path / "model.ubj").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                CarPriceModel.load(path)


if __name__ == "__main__":
    unittest.main()
