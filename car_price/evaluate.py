"""Grouped evaluation against a train-only comparable-listing baseline."""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold

from car_price.data import REFERENCE_YEAR, enrich
from car_price.model import SEED, fit


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Describe errors in pounds and percentages; report the sample size."""
    if not len(actual):
        return {"n": 0}
    return {
        "n": int(len(actual)),
        "mae_gbp": float(mean_absolute_error(actual, predicted)),
        "rmse_gbp": float(root_mean_squared_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)) if len(actual) > 1 and np.ptp(actual) > 0 else None,
        "median_ape_pct": float(np.median(np.abs(predicted - actual) / actual) * 100),
        "mean_signed_error_gbp": float(np.mean(predicted - actual)),
    }


def comparable_baseline(train: pd.DataFrame, prices: np.ndarray, test: pd.DataFrame) -> np.ndarray:
    """Use training medians in order: model/year, model, global."""
    fitted = train[["model_key", "year"]].assign(price=prices)
    by_year = fitted.groupby(["model_key", "year"]).price.median()
    by_model = fitted.groupby("model_key").price.median()
    keys = pd.MultiIndex.from_frame(test[["model_key", "year"]])
    found = pd.Series(by_year.reindex(keys).to_numpy(), index=test.index)
    return found.fillna(test["model_key"].map(by_model)).fillna(float(np.median(prices))).to_numpy()


def evaluate(raw: pd.DataFrame, prices: np.ndarray, groups: np.ndarray,
             reference_year: int = REFERENCE_YEAR) -> tuple[dict, pd.DataFrame]:
    """Use the same five group-disjoint folds for the model and baseline."""
    if len(np.unique(groups)) < 5:
        raise ValueError("The benchmark requires at least five observable listing groups.")
    outer = GroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    predicted = np.full(len(raw), np.nan)
    baseline = predicted.copy()
    fold_ids = np.full(len(raw), -1)
    unseen = np.zeros(len(raw), dtype=bool)
    enriched = enrich(raw, reference_year)
    fold_scores = []
    for fold, (tr, te) in enumerate(outer.split(raw, prices, groups), 1):
        if np.intersect1d(groups[tr], groups[te]).size:
            raise RuntimeError("Test and train listing groups overlap.")
        estimator = fit(raw.iloc[tr], prices[tr], groups[tr], reference_year)
        predicted[te] = estimator.predict(raw.iloc[te])
        baseline[te] = comparable_baseline(enriched.iloc[tr], prices[tr], enriched.iloc[te])
        unseen[te] = ~enriched["model_key"].iloc[te].isin(enriched["model_key"].iloc[tr])
        fold_ids[te] = fold
        fold_scores.append({
            "fold": fold, "train_groups": int(len(np.unique(groups[tr]))),
            "test_groups": int(len(np.unique(groups[te]))), "overlapping_groups": 0,
            "xgboost": metrics(prices[te], predicted[te]), "comparable_median": metrics(prices[te], baseline[te]),
        })
    if not np.isfinite(predicted).all() or (fold_ids < 1).any():
        raise RuntimeError("The benchmark did not score every listing.")
    slices = {
        "seen_model": ~unseen, "unseen_model": unseen,
        "up_to_15000_gbp": prices <= 15000,
        "15000_to_20000_gbp": (prices > 15000) & (prices <= 20000),
        "above_20000_gbp": prices > 20000,
    }
    report = {
        "procedure": "Five group-disjoint outer folds; training-only transforms and grouped inner target cross-fitting",
        "reference_year": reference_year,
        "rows": len(raw),
        "observable_listing_groups": int(len(np.unique(groups))),
        "xgboost": metrics(prices, predicted),
        "comparable_median": metrics(prices, baseline),
        "slices": {name: {"xgboost": metrics(prices[mask], predicted[mask]),
                          "comparable_median": metrics(prices[mask], baseline[mask])}
                   for name, mask in slices.items()},
        "folds": fold_scores,
    }
    predictions = pd.DataFrame({
        "fold": fold_ids, "price_gbp": prices, "prediction_gbp": predicted,
        "baseline_gbp": baseline, "unseen_model_in_fold": unseen,
    })
    return report, predictions
