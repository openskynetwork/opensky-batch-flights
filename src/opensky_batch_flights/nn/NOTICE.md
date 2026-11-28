# PlaneQuery airport network

The files in this directory are the work of Jonah Goode (PlaneQuery), vendored from
https://github.com/PlaneQuery/planequery-data at commit `c220668` (2026-10-28):

- `src/flights/airport_nn/features.py` → `features.py`
- `src/flights/airport_nn/model.py` → `model.py`
- `models/airport-nn-february-2026-10-21-days-20/model.pt` → `airport_nn_model.pt`

Edits: import lines only. `__init__.py` is ours (loading and batching).

These files are not covered by this repository's GPL-3.0 licence. The upstream repository has no
LICENSE file. The network is described in J. Goode, Evaluating and Improving Flight Derivation from ADS-B Data,
14th OpenSky Symposium (pre-print: https://symposium.opensky-network.org/preprints/papers/osn26-9326-goode.pdf).
The author has confirmed in writing that all code and the model are open.

The model was trained on ADSB.lol data (https://github.com/adsblol/globe_history_2026). Flights that
PlaneQuery produced with the same code and model: https://huggingface.co/datasets/ggman12/planequery-data-flights

Please credit Jonah Goode and PlaneQuery when you reuse these files.
