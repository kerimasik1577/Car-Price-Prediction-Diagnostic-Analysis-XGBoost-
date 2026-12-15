"""Predict a historical UK asking price from one raw listing JSON file."""

import argparse
import json
from pathlib import Path

import pandas as pd

from car_price.model import CarPriceModel


def main() -> None:
    """Validate the listing and print a JSON prediction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("listing", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    try:
        row = json.loads(args.listing.read_text(encoding="utf-8"))
        if not isinstance(row, dict):
            raise ValueError("Expected one JSON object with listing fields.")
        frame = pd.DataFrame([row])
        model = CarPriceModel.load(args.model)
        print(json.dumps({"estimated_asking_price_gbp": round(float(model.predict(frame)[0]), 2),
                          **model.support(frame)}, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Prediction failed: {exc}\n")


if __name__ == "__main__":
    main()
