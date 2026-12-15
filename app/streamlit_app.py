"""Local portfolio demo for historical UK asking prices and similar listings."""

import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import xgboost

from car_price.comparables import ComparableIndex, MILEAGE_WINDOW, YEAR_WINDOW
from car_price.data import read_training
from car_price.model import CarPriceModel

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "used_cars_UK.csv"
ARTIFACTS = ROOT / "artifacts"
SAMPLE = ROOT / "examples" / "listing.json"
DEFAULT_LABEL = "Land Rover Range Rover Evoque"


@st.cache_resource
def load_demo(state_stamp: tuple[int, ...]) -> tuple[CarPriceModel, ComparableIndex]:
    """Cache one local, integrity-checked model and its source comparable index."""
    manifest = json.loads((ARTIFACTS / "pipeline.json").read_text())
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != manifest["source_sha256"]:
        raise ValueError("The current CSV does not match the trained artifact. Retrain first.")
    model = CarPriceModel.load(ARTIFACTS)
    raw, prices, _ = read_training(DATA, model.state["reference_year"])
    return model, ComparableIndex.from_sales(raw, prices, model.state["reference_year"])


def optional_value(label: str, field: str, value: int | None, low: int, high: int, step: int = 1) -> int | None:
    """Collect an optional number without replacing blanks with real values."""
    return st.number_input(label, min_value=low, max_value=high, value=value, step=step, key=field)


def main() -> None:
    """Render one listing form, prediction, and independently ranked comparables."""
    st.set_page_config(page_title="UK Car Price Explorer", page_icon="🚗", layout="wide")
    st.caption("UK USED CARS   /   HISTORICAL LISTINGS")
    st.title("Car Price Explorer")
    st.markdown("Estimate an asking price from a vehicle's details, then compare it with nearby historical listings.")
    st.caption("Portfolio demo. Not a live quote, sale price or appraisal. All prices are in GBP.")

    try:
        stamp = tuple(path.stat().st_mtime_ns for path in (ARTIFACTS / "pipeline.json", ARTIFACTS / "model.ubj", DATA))
        model, comparable = load_demo(stamp)
    except FileNotFoundError:
        st.warning("Train the local model first: python -m car_price.train")
        return
    except (ValueError, KeyError, OSError, xgboost.core.XGBoostError) as exc:
        st.error(f"The local model could not be loaded: {exc}")
        return

    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    year_limit = model.state["reference_year"]
    st.subheader("Vehicle details")
    with st.form("listing_form"):
        title = st.text_input("Make and model", DEFAULT_LABEL, key="listing_title", max_chars=120)
        c1, c2 = st.columns(2)
        year = c1.number_input("Registration year", min_value=1886, max_value=year_limit,
                               value=min(sample["year"], year_limit), step=1, key="listing_year")
        mileage = c2.number_input("Mileage (miles)", min_value=0, max_value=2_000_000,
                                  value=sample["mileage"], step=1000, key="listing_mileage")
        fuel_col, gearbox_col = st.columns(2)
        fuel = fuel_col.selectbox("Fuel", ["Unknown", "Diesel", "Petrol", "Electric", "Petrol Hybrid",
                                        "Petrol Plug-in Hybrid", "Diesel Hybrid"], index=1, key="listing_fuel")
        gearbox = gearbox_col.selectbox("Gearbox", ["Unknown", "Automatic", "Manual"], index=1, key="listing_gearbox")
        o1, o2 = st.columns(2)
        engine_l = o1.number_input("Engine size (litres, optional)", min_value=0.0, max_value=20.0,
                                   value=sample["engine_l"], step=.1, key="listing_engine")
        body = o2.selectbox("Body type", ["Unknown", "SUV", "Hatchback", "Coupe", "Estate",
                                        "Saloon", "Convertible", "MPV", "Minibus", "Combi Van", "Pickup"], index=1)
        with st.expander("More optional details"):
            owners = optional_value("Previous owners", "listing_owners", None, 0, 100, 1)
            doors = optional_value("Doors", "listing_doors", None, 1, 12, 1)
            seats = optional_value("Seats", "listing_seats", None, 1, 99, 1)
            emission = st.selectbox("Emission class", ["Unknown", *[f"Euro {n}" for n in range(1, 7)]])
            service = st.selectbox("Service history", ["Unknown", "Full"])
        submitted = st.form_submit_button("Estimate asking price", type="primary")

    if not submitted:
        st.info("Try the pre-filled example, or edit the fields for another car. Choose Unknown or clear optional values you do not know.")
        return
    def select(value: str) -> str | None:
        return None if value == "Unknown" else value

    listing = pd.DataFrame([{
        "title": title, "year": year, "mileage": mileage, "engine_l": engine_l, "fuel": select(fuel),
        "gearbox": select(gearbox), "body": select(body), "owners": owners, "doors": doors,
        "seats": seats, "emission": select(emission), "service_history": select(service),
    }])
    try:
        price = model.predict(listing)[0]
        support = model.support(listing)
        kind, matches = comparable.search(listing)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.divider()
    a, b = st.columns(2)
    a.metric("Estimated asking price", f"£{price:,.0f}")
    b.metric("Comparable profiles shown", len(matches))
    if not support["known_model"]:
        st.warning("This model name was not present in training. The estimate uses fallback encodings.")
    if support["outside_training_range"]:
        fields = ", ".join(support["outside_training_range"])
        st.warning(f"Outside the observed training range: {fields}. Review the estimate with extra care.")
    if kind != "Same model" or len(matches) < 3:
        st.info("Limited same-model evidence. Comparable prices are context, not an uncertainty interval.")

    st.subheader("Comparable historical listings")
    st.caption(f"{kind}. Within ±{YEAR_WINDOW} registration years and ±{MILEAGE_WINDOW:,} miles. Duplicate profiles are grouped.")
    if matches.empty:
        st.info("No nearby same-model or same-make profiles in the available data.")
    else:
        visible = matches.rename(columns={
            "title": "Listing", "year": "Year", "mileage": "Miles",
            "fuel": "Fuel", "gearbox": "Gearbox",
            "median_asking_price_gbp": "Asking price (£)", "source_rows": "Source rows",
        })
        st.dataframe(visible, hide_index=True, column_config={
            "Year": st.column_config.NumberColumn(format="%d"),
            "Miles": st.column_config.NumberColumn(format="localized"),
            "Asking price (£)": st.column_config.NumberColumn(format="%.0f"),
        })
        st.caption("Asking price is the observed price or the median of identical profiles. Ranking uses vehicle details, never price.")
    with st.expander("How this was evaluated"):
        st.write("Five grouped folds separated identical observable listings. Mean absolute error was £1,030 overall, "
                 "£1,834 for models unseen in a training fold, and £5,217 on the 20 listings priced above £20,000. "
                 "These are group-level evaluation results, not a probability range for this car.")


if __name__ == "__main__":
    main()
