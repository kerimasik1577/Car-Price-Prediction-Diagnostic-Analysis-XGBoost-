"""Tests for similarity ranking, deduplication, and no-comparable UI states."""

import unittest

import numpy as np
import pandas as pd

from car_price.comparables import ComparableIndex
from car_price.data import normalize


class ComparableTests(unittest.TestCase):
    def setUp(self):
        self.inputs = normalize(pd.DataFrame([
            {"title": "Ford Fiesta", "year": 2017, "mileage": 49000, "fuel": "Petrol"},
            {"title": "Ford Fiesta", "year": 2017, "mileage": 49000, "fuel": "Petrol"},
            {"title": "Ford Fiesta", "year": 2018, "mileage": 52000, "fuel": "Petrol"},
            {"title": "Ford Focus", "year": 2017, "mileage": 50000, "fuel": "Petrol"},
            {"title": "Alfa Romeo Mito", "year": 2017, "mileage": 51000, "fuel": "Petrol"},
        ]))
        self.prices = np.array([5500, 6500, 5100, 8050, 9000])
        self.index = ComparableIndex.from_sales(self.inputs, self.prices)

    def request(self, title, year=2017, mileage=50000):
        return pd.DataFrame([{"title": title, "year": year, "mileage": mileage, "fuel": "Petrol"}])

    def test_same_model_preferred_and_duplicates_collapsed(self):
        kind, records = self.index.search(self.request("Ford Fiesta"))
        self.assertEqual(kind, "Same model")
        self.assertEqual(len(records), 2)
        self.assertEqual(records["source_rows"].tolist(), [2, 1])
        self.assertEqual(records["median_asking_price_gbp"].tolist(), [6000, 5100])

    def test_price_does_not_affect_rank(self):
        query = self.request("Ford Fiesta")
        _, original = self.index.search(query)
        _, changed = ComparableIndex.from_sales(self.inputs, self.prices[::-1]).search(query)
        self.assertEqual(original["mileage"].tolist(), changed["mileage"].tolist())

    def test_make_fallback_and_no_false_matches(self):
        kind, records = self.index.search(self.request("Ford Ka"))
        self.assertEqual(kind, "Same make only")
        self.assertTrue(records["title"].str.startswith("ford ").all())
        first, empty = self.index.search(self.request("Unknown model"))
        self.assertEqual(first, "No close comparables")
        self.assertTrue(empty.empty)
        self.assertTrue(self.index.search(self.request("Ford Fiesta", 1980))[1].empty)
