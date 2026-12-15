"""Exercise the Streamlit listing form with a locally trained benchmark artifact."""

from pathlib import Path
import unittest

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]


class AppTests(unittest.TestCase):
    def open(self):
        page = AppTest.from_file(ROOT / "app" / "streamlit_app.py", default_timeout=20).run()
        self.assertFalse(page.exception)
        self.assertFalse(page.warning)
        return page

    def test_valid_listing_has_price_and_comparables(self):
        page = self.open()
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertTrue(page.metric[0].value.startswith("£"))
        self.assertEqual(page.metric[1].value, "5")
        self.assertEqual(len(page.dataframe[0].value), 5)

    def test_unseen_title_and_outside_source_ranges_are_flagged(self):
        page = self.open()
        page.text_input(key="listing_title").set_value("Unseen Vehicle")
        page.number_input(key="listing_year").set_value(2025)
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.metric[1].value, "0")
        self.assertTrue(any("not present in training" in entry.value for entry in page.warning))
        self.assertTrue(any("Outside the observed training range" in entry.value for entry in page.warning))
        self.assertTrue(any("No nearby" in entry.value for entry in page.info))

    def test_empty_title_fails_without_prediction(self):
        page = self.open()
        page.text_input(key="listing_title").set_value("")
        page.button[0].click().run()
        self.assertFalse(page.exception)
        self.assertTrue(any("title must contain" in entry.value for entry in page.error))
        self.assertFalse(page.metric)
