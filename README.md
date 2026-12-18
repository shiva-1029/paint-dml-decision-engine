# Paint SLA & Fulfillment Decision Engine (DoubleML-IRM)

Files
- `train_paint_dml.py`            Phase 3 modelling script -> writes `paint_dml_artifacts.pkl`
- `app_paint_decision_engine.py`  Streamlit dashboard (needs `train_paint_dml.py` in the same folder)
- `requirements.txt`              dependencies
- `.streamlit/config.toml`        light theme with the dashboard palette
- `generate_demo_data.py`         OPTIONAL synthetic stand-in CSV, only for trying the code without real data

## Run
    python -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

    # put indian_paint_supply_chain_dml.csv in this folder, then:
    python train_paint_dml.py --data indian_paint_supply_chain_dml.csv --out paint_dml_artifacts.pkl
    streamlit run app_paint_decision_engine.py

Training takes about 1 minute on a 60,000-row file with LightGBM (about 2 minutes with the HistGradientBoosting fallback).

Useful options
    python train_paint_dml.py --force-fallback     # no doubleml / lightgbm: cross-fitted AIPW + HistGradientBoosting
    PAINT_DATA=/path/data.csv PAINT_ARTIFACTS=/path/art.pkl streamlit run app_paint_decision_engine.py

No real data yet?
    python generate_demo_data.py                   # writes a synthetic indian_paint_supply_chain_dml.csv
