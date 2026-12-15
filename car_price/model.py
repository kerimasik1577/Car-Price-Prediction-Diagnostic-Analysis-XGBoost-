"""Train and load a raw-listing predictor with grouped cross-fitted encodings."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import GroupKFold

from car_price.data import CATEGORIES, NUMERIC, REFERENCE_YEAR, enrich, normalize

SEED = 42
INNER_SEED = 18
SMOOTHING = 10.0
HIGH = ("brand", "model_key")
PARAMETERS = {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 6, "random_state": SEED, "n_jobs": 1}


def learn_encoding(frame: pd.DataFrame, target: np.ndarray) -> dict:
    """Fit smoothed log-price means using only this training subset."""
    mean = float(target.mean())
    maps = {}
    for name in HIGH:
        grouped = pd.Series(target, index=frame[name].to_numpy()).groupby(level=0).agg(["sum", "count"])
        maps[name] = ((grouped["sum"] + SMOOTHING * mean) / (grouped["count"] + SMOOTHING)).to_dict()
    return {"prior": mean, "maps": maps}


def encode(frame: pd.DataFrame, state: dict) -> np.ndarray:
    """Encode unseen categories with the training-subset mean."""
    return np.column_stack([frame[col].map(state["maps"][col]).fillna(state["prior"]) for col in HIGH])


def crossfit(frame: pd.DataFrame, target: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Each training row's category values are derived from other groups only."""
    count = min(5, len(np.unique(groups)))
    if count < 2:
        raise ValueError("At least two distinct listing groups are needed for training.")
    result = np.full((len(frame), len(HIGH)), np.nan)
    inner = GroupKFold(n_splits=count, shuffle=True, random_state=INNER_SEED)
    for tr, va in inner.split(frame, target, groups):
        result[va] = encode(frame.iloc[va], learn_encoding(frame.iloc[tr], target[tr]))
    if not np.isfinite(result).all():
        raise ValueError("Cross-fitting did not produce finite encodings for every row.")
    return result


def base_matrix(frame: pd.DataFrame, state: dict) -> np.ndarray:
    """Apply frozen numeric medians and categorical levels in a fixed order."""
    numeric = frame[list(NUMERIC)].fillna(state["medians"]).to_numpy(dtype=float)
    dummy = [
        frame[name].eq(level).to_numpy(dtype=float)
        for name in CATEGORIES for level in state["levels"][name]
    ]
    return np.column_stack([numeric, *dummy])


@dataclass
class CarPriceModel:
    """A tree ensemble and the exact raw-input preprocessing used with it."""

    estimator: xgb.XGBRegressor
    state: dict

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Return estimated historical UK asking prices in pounds."""
        year = self.state["reference_year"]
        features = enrich(normalize(frame, year), year)
        matrix = np.column_stack([base_matrix(features, self.state), encode(features, self.state["encoding"])])
        return np.maximum(np.expm1(self.estimator.predict(matrix).astype(float)), 0.0)

    def support(self, frame: pd.DataFrame) -> dict:
        """Flag unseen makes/models and values outside the observed source range."""
        if len(frame) != 1:
            raise ValueError("Support details expect one listing.")
        year = self.state["reference_year"]
        row = enrich(normalize(frame, year), year).iloc[0]
        return {
            "known_model": row["model_key"] in self.state["encoding"]["maps"]["model_key"],
            "known_brand": row["brand"] in self.state["encoding"]["maps"]["brand"],
            "outside_training_range": [
                name for name, (lo, hi) in self.state["ranges"].items() if not lo <= row[name] <= hi
            ],
        }

    def save(self, out: Path, source_sha256: str) -> None:
        """Store a native XGBoost artifact and a versioned JSON preprocessing manifest."""
        out.mkdir(parents=True, exist_ok=True)
        binary = out / "model.ubj"
        self.estimator.save_model(binary)
        manifest = {
            "format_version": 1,
            "xgboost_version": xgb.__version__,
            "source_sha256": source_sha256,
            "model_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
            "preprocessing": self.state,
        }
        (out / "pipeline.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> "CarPriceModel":
        """Load trusted, locally built artifacts without executing a Python pickle."""
        manifest = json.loads((directory / "pipeline.json").read_text(encoding="utf-8"))
        binary = directory / "model.ubj"
        if manifest["format_version"] != 1 or manifest["xgboost_version"] != xgb.__version__:
            raise ValueError("Model/runtime versions differ. Recreate the bundle with the pinned environment.")
        if hashlib.sha256(binary.read_bytes()).hexdigest() != manifest["model_sha256"]:
            raise ValueError("Model checksum mismatch. Recreate the bundle.")
        estimator = xgb.XGBRegressor(n_jobs=1)
        estimator.load_model(binary)
        return cls(estimator, manifest["preprocessing"])


def fit(raw: pd.DataFrame, prices: np.ndarray, groups: np.ndarray,
        reference_year: int = REFERENCE_YEAR) -> CarPriceModel:
    """Learn all transforms from this split, then fit on grouped out-of-fold encodings."""
    frame = enrich(raw, reference_year)
    target = np.log1p(prices)
    state = {
        "reference_year": reference_year,
        "medians": frame[list(NUMERIC)].median().fillna(0).to_dict(),
        "levels": {name: sorted(frame[name].unique()) for name in CATEGORIES},
        "encoding": learn_encoding(frame, target),
        "ranges": {name: [float(frame[name].min()), float(frame[name].max())] for name in ("year", "mileage")},
    }
    matrix = np.column_stack([base_matrix(frame, state), crossfit(frame, target, groups)])
    estimator = xgb.XGBRegressor(**PARAMETERS)
    estimator.fit(matrix, target)
    return CarPriceModel(estimator, state)
