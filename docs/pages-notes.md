# Browser deployment

The original Streamlit project is unchanged. This branch publishes a static browser version with the same trained trees and frozen feature preprocessing. Source data is the public historical CSV cited in the README, reduced to grouped comparable profiles and the fields the demo displays or ranks on. No user inputs are sent to a scoring server.

To rebuild after a model change: install the repository requirements, run `python -m car_price.train`, then `python -m scripts.export_pages`. Publish the `docs` folder of this branch. The compressed payload without external dependencies is generated, not hand-edited.

For a local parity check, write an ephemeral fixture with `python -m scripts.export_pages /tmp/car-pages-parity.json`, then run `node scripts/check_pages.mjs /tmp/car-pages-parity.json`. At the published revision, 3,685 source rows and two additional inputs match Python to within £0.01; the 11 comparable spot checks also match. These are implementation-parity checks, not validation on new data.
