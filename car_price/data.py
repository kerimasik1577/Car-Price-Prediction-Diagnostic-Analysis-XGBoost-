"""Normalize UK listing data without learning from any dataset split."""

from pathlib import Path
import unicodedata

import numpy as np
import pandas as pd

REFERENCE_YEAR = 2026  # Preserves the notebook's age reference; not a live valuation date.
ALIASES = {
    "Mileage(miles)": "mileage", "Registration_Year": "year", "Previous Owners": "owners",
    "Fuel type": "fuel", "Body type": "body", "Engine": "engine_l", "Gearbox": "gearbox",
    "Doors": "doors", "Seats": "seats", "Emission Class": "emission", "Service history": "service_history",
}
NUMERIC_RAW = ("mileage", "year", "owners", "engine_l", "doors", "seats")
CATEGORIES = ("fuel", "body", "gearbox", "emission", "service_history")
REQUIRED = ("title", "mileage", "year")
RAW = ("title", *NUMERIC_RAW, *CATEGORIES)
NUMERIC = (*NUMERIC_RAW, "age", "miles_per_year", "engine_per_age")
MULTIWORD_BRANDS = (
    "mercedes benz", "land rover", "alfa romeo", "aston martin", "rolls royce",
    "great wall", "range rover",
)


def clean_text(value: object) -> str:
    """Normalize text keys consistently at training and inference."""
    if not pd.api.types.is_scalar(value):
        raise ValueError("Listing fields must be scalar values.")
    if value is None or pd.isna(value):
        return ""
    return " ".join(unicodedata.normalize("NFKC", str(value)).strip().casefold().split())


def split_title(title: str) -> tuple[str, str]:
    """Keep composite makes such as Land Rover and Alfa Romeo together."""
    for prefix in MULTIWORD_BRANDS:
        variant = prefix.replace(" ", "-")
        for spelling in (prefix, variant):
            if title == spelling or title.startswith(spelling + " "):
                return ("land rover" if prefix == "range rover" else prefix,
                        title if prefix == "range rover" else title[len(spelling):].strip())
    brand, _, model = title.partition(" ")
    return brand, model


def normalize(frame: pd.DataFrame, reference_year: int = REFERENCE_YEAR) -> pd.DataFrame:
    """Validate the raw schema and convert units; missing optional values stay missing."""
    frame = frame.rename(columns=lambda x: ALIASES.get(str(x).strip(), str(x).strip()))
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names after mapping CSV headers.")
    if missing := set(REQUIRED).difference(frame.columns):
        raise ValueError(f"Missing required fields: {', '.join(sorted(missing))}.")
    if frame.empty:
        raise ValueError("Provide at least one listing.")
    out = frame.reindex(columns=RAW).copy()
    out["title"] = out["title"].map(clean_text)
    if out["title"].eq("").any() or out["title"].str.len().gt(120).any():
        raise ValueError("Each title must contain 1–120 characters.")
    for key in CATEGORIES:
        out[key] = out[key].map(clean_text)
    limits = {
        "mileage": (0, 2_000_000), "year": (1886, reference_year),
        "owners": (0, 100), "engine_l": (0, 20), "doors": (1, 12), "seats": (1, 99),
    }
    for key, (lo, hi) in limits.items():
        raw = out[key].map(clean_text)
        if key == "engine_l":
            raw = raw.str.replace(r"\s*l$", "", regex=True)
        val = pd.to_numeric(raw, errors="coerce").astype(float)
        bad = raw.ne("") & (~np.isfinite(val) | ~val.between(lo, hi))
        if key != "engine_l":
            bad |= val.notna() & val.mod(1).ne(0)
        if key in REQUIRED:
            bad |= val.isna()
        if bad.any():
            raise ValueError(f"Invalid {key}; expected {'a number' if key == 'engine_l' else 'an integer'} between {lo} and {hi}.")
        out[key] = val
    return out


def enrich(raw: pd.DataFrame, reference_year: int) -> pd.DataFrame:
    """Build features using only the supplied listing and a pinned reference year."""
    out = raw.copy()
    parts = out["title"].map(split_title)
    out["brand"] = parts.map(lambda p: p[0])
    out["model_key"] = parts.map(lambda p: f"{p[0]} {p[1]}".strip())
    out["age"] = (reference_year - out["year"]).clip(lower=1)
    out["miles_per_year"] = out["mileage"] / out["age"]
    out["engine_per_age"] = out["engine_l"] / out["age"]
    return out


def group_ids(raw: pd.DataFrame) -> np.ndarray:
    """Group equivalent observable inputs; neither price nor the CSV index participates."""
    return pd.util.hash_pandas_object(raw.loc[:, list(RAW)], index=False).to_numpy()


def read_training(path: Path, reference_year: int = REFERENCE_YEAR) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Read existing repository CSV and build grouping keys before any fitted preprocessing."""
    data = pd.read_csv(path)
    if "Price" not in data:
        raise ValueError("Training CSV needs a Price column in GBP.")
    price = pd.to_numeric(data["Price"], errors="coerce").to_numpy(dtype=float)
    if not (np.isfinite(price) & (price > 0)).all():
        raise ValueError("All training prices must be finite and strictly positive.")
    inputs = normalize(data, reference_year)
    return inputs, price, group_ids(inputs)
