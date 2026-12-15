"""Export the locally trained car model to a static GitHub Pages payload."""

import gzip
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

from car_price.comparables import ComparableIndex, MILEAGE_WINDOW, YEAR_WINDOW
from car_price.data import CATEGORIES, MULTIWORD_BRANDS, NUMERIC, RAW, read_training
from car_price.model import CarPriceModel, HIGH

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Export only numeric trees, frozen transforms, and grouped public comparables."""
    bundle = ROOT / "artifacts"
    data = ROOT / "used_cars_UK.csv"
    manifest = json.loads((bundle / "pipeline.json").read_text())
    if hashlib.sha256(data.read_bytes()).hexdigest() != manifest["source_sha256"]:
        raise ValueError("The bundled listing CSV is not the source of this model.")
    app = CarPriceModel.load(bundle)
    learner = json.loads(app.estimator.get_booster().save_raw(raw_format="json"))["learner"]
    model = learner["gradient_booster"]["model"]
    if learner["objective"]["name"] != "reg:squarederror" or any(model["tree_info"]):
        raise ValueError("This exporter expects a single-output squared-error regressor.")
    if any(any(tree["split_type"]) for tree in model["trees"]):
        raise ValueError("This exporter supports numeric tree splits only.")
    keys = ("left_children", "right_children", "split_indices", "split_conditions", "default_left")
    raw, price, _ = read_training(data, app.state["reference_year"])
    comp = ComparableIndex.from_sales(raw, price, app.state["reference_year"])
    comparables = []
    for row in comp.catalog.itertuples(index=False):
        comparables.append([
            row.title, row.model_key, row.brand, int(row.year), int(row.mileage),
            row.fuel, row.gearbox, float(row.median_asking_price_gbp), int(row.source_rows),
            str(row.fingerprint).zfill(20),
        ])
    example = json.loads((ROOT / "examples" / "listing.json").read_text())
    payload = {
        "schema": 1, "state": app.state, "numeric": NUMERIC, "categorical": CATEGORIES, "high": HIGH,
        "multiword": MULTIWORD_BRANDS, "yearWindow": YEAR_WINDOW, "mileageWindow": MILEAGE_WINDOW,
        "baseScore": float(learner["learner_model_param"]["base_score"].strip("[]")),
        "trees": [[tree[key] for key in keys] for tree in model["trees"]],
        "comparables": comparables, "example": example,
    }
    path = ROOT / "docs" / "car-model.json.gz"
    path.parent.mkdir(exist_ok=True)
    path.write_bytes(gzip.compress(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode(), mtime=0))
    print(f"{len(payload['trees'])} trees, {len(comparables)} distinct profiles, {path.stat().st_size:,} bytes")
    if len(sys.argv) == 2:
        # Optional ephemeral parity fixture; never publish it in Pages.
        samples = json.loads(raw.loc[:, list(RAW)].to_json(orient="records"))
        samples += [example, {"title": "Novel Vehicle", "year": 2025, "mileage": 16000}]
        expected = app.predict(pd.DataFrame(samples)).tolist()
        spot = []
        for i in [0, 5, 16, 27, 59, 110, 240, 390, 1950, 3685, 3686]:
            frame = pd.DataFrame([samples[i]])
            group, result = comp.search(frame)
            spot.append({"i": i, "kind": group, "match_prices": result["median_asking_price_gbp"].tolist(),
                         "support": app.support(frame)})
        Path(sys.argv[1]).write_text(json.dumps({"rows": samples, "prices": expected, "spot": spot}), encoding="utf-8")


if __name__ == "__main__":
    main()
