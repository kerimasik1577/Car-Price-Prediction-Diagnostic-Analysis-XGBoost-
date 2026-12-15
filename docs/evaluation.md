# Evaluation notes

[Project overview](../README.md) · [Recorded metrics](../reports/grouped_benchmark.json)

## Historical audit

The [original notebook](../uk_used_car_price_prediction.ipynb) is unchanged. Re-running its XGBoost configuration and 80/20 split (seed 42) recovered £785.38 MAE, £1,591.14 RMSE, 0.8834 R² and 9.98% median absolute percentage error. Of 737 test rows, 184 matched a training row exactly, excluding the exported row number: £136.05 MAE for those rows versus £1,001.44 for the other 553. This is a descriptive comparison, not a causal estimate of duplication. The historical table compares four models, not Ridge. Only six test listings were above £20,000, all underestimated.

## Revised benchmark

1. Normalize listing fields and group observable input fingerprints **without price or the exported row number**. No identical normalized input crosses train and test within a fold. This does not prove distinct vehicle identities.
2. Use five shuffled `GroupKFold` splits (seed 42). Train numeric imputation and one-hot levels only on the outer training fold. Learn smoothed log-price encodings for brand and brand-qualified model; each training row is encoded using other inner groups only. Use the training mean for unseen categories.
3. Keep XGBoost at 200 trees, depth 6 and 0.05 learning rate, with `log1p` training and inverse-transformed pound estimates. The baseline uses medians fitted on the same training folds (model/year → model → global).
4. Pool out-of-fold MAE, RMSE, R², median APE, and signed error (estimate minus asking price). Each listing row counts once, including repeated rows kept together in one fold. The evaluation does not establish performance on future or external listings.

The 352 unseen-model listings had £1,834.29 MAE; seen models (3,333 rows) had £945.31. The 20 listings over £20,000 had £5,216.73 MAE and mean signed error of −£4,664.19. These slices are descriptive. The original and grouped benchmarks differ in both splits and preprocessing.

## Raw input and artifacts

Supply `title`, `year` (registration year), and `mileage` (miles). Optional fields: `owners`, `fuel`, `body`, `engine_l` (litres), `gearbox`, `doors`, `seats`, `emission`, and `service_history`. The notebook's original CSV headers are also accepted. The age reference is fixed to 2026 for reproducibility; that is not an observation date.

The bundle consists of `artifacts/model.ubj` plus `artifacts/pipeline.json`, with a format version and model checksum. Train it locally; do not execute the old pickle. The saved model fits all rows after evaluation and does not generate the held-out benchmark. The source CSV's Git blob `14faa471cb30a22d18591c7a9c2aa7659a5aea93` matches the file downloaded from the [Kaggle dataset](https://www.kaggle.com/datasets/muhammadawaistayyab/used-cars-prices-in-uk).
