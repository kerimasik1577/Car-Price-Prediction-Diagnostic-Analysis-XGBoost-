"""Run the price benchmark, then fit and save a full-data inference bundle."""

import argparse
import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
import sklearn
import xgboost

from car_price.data import REFERENCE_YEAR, read_training
from car_price.evaluate import evaluate
from car_price.model import PARAMETERS, fit

DEFAULT_DATA = Path("used_cars_UK.csv")
DEFAULT_OUT = Path("artifacts")


def main() -> None:
    """Evaluate on held-out groups before fitting the deployable artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--reference-year", type=int, default=REFERENCE_YEAR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        raw, prices, groups = read_training(args.data, args.reference_year)
        report, scored = evaluate(raw, prices, groups, args.reference_year)
        digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
        report.update({
            "input_sha256": digest, "xgboost_parameters": PARAMETERS,
            "versions": {"pandas": pd.__version__, "scikit_learn": sklearn.__version__, "xgboost": xgboost.__version__},
        })
        model = fit(raw, prices, groups, args.reference_year)
        model.save(args.out, digest)
        (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        scored.to_csv(args.out / "oof_predictions.csv", index=False)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"Training failed: {exc}\n")
    logging.info("Grouped CV: %s rows, %s groups, £%.2f XGBoost MAE.", len(raw),
                 report["observable_listing_groups"], report["xgboost"]["mae_gbp"])
    logging.info("Saved model, preprocessing manifest and reports in %s", args.out)


if __name__ == "__main__":
    main()
