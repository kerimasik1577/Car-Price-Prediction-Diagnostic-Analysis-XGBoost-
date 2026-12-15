"""Find comparable historical listing profiles without ranking them by price."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from car_price.data import REFERENCE_YEAR, enrich, group_ids, normalize

YEAR_WINDOW = 4
MILEAGE_WINDOW = 40_000
MAX_RESULTS = 5


@dataclass
class ComparableIndex:
    """Distinct observable profiles and their historical median asking prices."""

    catalog: pd.DataFrame
    reference_year: int = REFERENCE_YEAR

    @classmethod
    def from_sales(cls, raw: pd.DataFrame, prices: np.ndarray,
                   reference_year: int = REFERENCE_YEAR) -> "ComparableIndex":
        """Collapse duplicate observations into one profile, retaining source counts."""
        frame = enrich(raw, reference_year).assign(price_gbp=prices, fingerprint=group_ids(raw))
        medians = frame.groupby("fingerprint").price_gbp.agg(
            median_asking_price_gbp="median", source_rows="size"
        )
        catalog = frame.drop(columns="price_gbp").drop_duplicates("fingerprint").join(medians, on="fingerprint")
        return cls(catalog, reference_year)

    def search(self, listing: pd.DataFrame, limit: int = MAX_RESULTS) -> tuple[str, pd.DataFrame]:
        """Prefer the same model; fall back to same-make only within the same windows."""
        if len(listing) != 1 or not 1 <= limit <= MAX_RESULTS:
            raise ValueError(f"Supply one listing and a limit between 1 and {MAX_RESULTS}.")
        row = enrich(normalize(listing, self.reference_year), self.reference_year).iloc[0]
        d = self.catalog.assign(
            year_gap=(self.catalog.year - row.year).abs(),
            mileage_gap=(self.catalog.mileage - row.mileage).abs(),
        )
        d = d.loc[d.year_gap.le(YEAR_WINDOW) & d.mileage_gap.le(MILEAGE_WINDOW)].copy()
        candidates = d.loc[d.model_key.eq(row.model_key)].copy()
        kind = "Same model"
        if candidates.empty:
            candidates = d.loc[d.brand.eq(row.brand)].copy()
            kind = "Same make only" if not candidates.empty else "No close comparables"
        delta = candidates.year_gap / YEAR_WINDOW + candidates.mileage_gap / MILEAGE_WINDOW
        for key in ("fuel", "gearbox"):
            if row[key]:
                delta += candidates[key].ne(row[key]).astype(float) * 0.25
        candidates = candidates.assign(distance=delta).sort_values(
            ["distance", "year_gap", "mileage_gap", "fingerprint"], kind="stable"
        )
        return kind, candidates.head(limit).loc[:, [
            "title", "year", "mileage", "fuel", "gearbox", "median_asking_price_gbp", "source_rows",
        ]]
