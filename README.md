# UK Used-Car Asking Price Prediction

**[Open the live demo](https://kerimasik1577.github.io/Car-Price-Prediction-Diagnostic-Analysis-XGBoost-/)** · Runs in your browser, no installation needed.

Estimate a historical UK **asking price in GBP** from a listing's model, mileage, year and available specifications. The [original exploratory notebook](uk_used_car_price_prediction.ipynb) is preserved; the Python pipeline is used for reproducible training and inference.

![Grouped MAE: £1,030 overall XGBoost, £2,201 comparable median, £1,834 unseen model, £5,217 above £20,000.](images/grouped-mae.svg)

| Model · identical grouped folds | MAE | RMSE | R² | Median APE |
| --- | ---: | ---: | ---: | ---: |
| XGBoost | £1,030.23 | £1,533.62 | 0.883 | 16.15% |
| Comparable-listing median | £2,201.30 | £3,598.93 | 0.355 | 31.80% |

The notebook's **£785.38 MAE** used a different test: 184 of 737 test rows matched training rows exactly. The new benchmark uses **3,685 listings in 2,857 observable groups** across five folds. No group crosses train and test within a fold. The data has no VIN or reliable listing timestamp. See [evaluation notes](docs/evaluation.md) and [recorded metrics](reports/grouped_benchmark.json).

## Quick start

Python 3.12:

```bash
git clone https://github.com/kerimasik1577/Car-Price-Prediction-Diagnostic-Analysis-XGBoost-.git
cd Car-Price-Prediction-Diagnostic-Analysis-XGBoost-
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m car_price.train
python -m car_price.predict examples/listing.json
```

Training writes metrics, fold predictions, and a local model bundle to `artifacts/`. The bundle contains the native XGBoost model and its exact preprocessing state. The legacy pickle is not needed.

## Streamlit demo

After training locally with the bundled CSV:

```bash
python -m pip install -r requirements-demo.txt
python -m streamlit run app/streamlit_app.py
```

Enter a vehicle to see an asking-price estimate and up to five comparable historical profiles. The app groups repeated profiles, ranks by vehicle details rather than price, and flags unseen models, sparse matches and inputs outside the observed year or mileage range. Comparable prices are context, not a calibrated prediction interval.

<details>
<summary>See the demo running on an example listing</summary>

![Car Price Explorer showing an example asking-price estimate and five historical comparable listings.](images/car-price-explorer.jpg)

</details>

## Data and limitations

The bundled CSV matches [Muhammad Awais Tayyab's Used Cars Prices in UK dataset](https://www.kaggle.com/datasets/muhammadawaistayyab/used-cars-prices-in-uk). The publisher describes Auto Trader listings and declares **CC0** on Kaggle. These are historical asking prices, not completed sales or a live valuation feed. Premium listings and models absent from the training fold had higher errors.
