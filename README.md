# CofPred

Replication code and data for the study:

> **No Evidence That Off-the-Shelf Complex Models Beat the Random Walk:
> A Model Confidence Set Analysis of Vietnamese Domestic Robusta Coffee Prices**

## Overview

This repository reproduces a forecasting study of the **daily domestic Vietnamese Robusta coffee
price** (2020–2025). Twenty-three methods — spanning naive/statistical models, machine learning,
deep learning, and a foundation model — are compared in a unified, leakage-free walk-forward
design and evaluated with the Model Confidence Set (MCS), Diebold–Mariano, Clark–West /
Giacomini–White, and Superior Predictive Ability tests. The central result is that **no
off-the-shelf complex model beats the random walk at any horizon with statistical significance.**

The repository contains the full pipeline (data collection → feature construction → models →
inference → figures) together with the processed modeling dataset. Raw intermediate files and
generated result tables are not stored; they are reproduced by running the pipeline.

## Repository layout

```
CofPred/
├── data/processed/gia_cafe_master_full.csv   # processed modeling dataset (model input)
├── scripts/
│   ├── crawl/       # collect raw sources (weather, ENSO, fuel, USD/VND)
│   ├── process/     # clean + point-in-time merge -> master dataset
│   ├── model/       # 23-model roster, walk-forward
│   ├── analysis/    # MCS, DM, CW/GW, SPA, equivalence bounds, backtest, figures
│   └── visualize/   # exploratory plots
├── requirements.txt
└── README.md
```

The full step-by-step reproduction recipe is in
[`scripts/analysis/README_REPRODUCE.md`](scripts/analysis/README_REPRODUCE.md).

## Data

`data/processed/gia_cafe_master_full.csv` — 1,566 daily observations (1 Jan 2020 – 31 Dec 2025),
27 columns:

- **Target** (`Gia_target`): domestic Robusta price in VND/kg, the equal-weight average of the
  Dak Lak and Lam Dong daily trader purchase prices.
- **Features** (the nested F18/F24 sets): price lags and technical indicators, London/ICE futures,
  USD/VND, diesel and its volatility, climate variables (90-day rainfall, water balance, the ONI
  ENSO index), and Central-Highlands supply variables (area, output, yield, inventory, export
  volume and unit price).

Every feature carries an explicit release lag, so at each forecast origin a model sees only
already-published information. Original sources and point-in-time rules are documented in the
manuscript's data dictionary.

## Installation

Use a Python 3.11 environment (the project was developed with conda):

```bash
conda create -n cofpred python=3.11
conda activate cofpred
pip install -r requirements.txt
```

The deep-learning and foundation models require PyTorch, installed separately to match your
hardware (the study used `torch==2.11.0+cu128`):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
# pip install torch                                                    # CPU-only
```

All package versions are pinned in [`requirements.txt`](requirements.txt).

## Reproducing the results

Run from the repository root with the environment active; outputs are written to a local
`results/` tree.

```bash
# 1. (optional) rebuild the master dataset from raw sources
python scripts/process/41_build_master_full.py

# 2. fit the model roster and export walk-forward forecasts
python scripts/model/modeling_pipeline_multihorizon.py     # ML + naive
python scripts/model/ets_theta_combination.py              # ETS, Theta, combination
python scripts/model/run_rw_drift.py                       # random-walk-with-drift benchmark
python scripts/model/run_dl_models.py --horizons 1 5 21 63 # NHITS, NBEATSx
python scripts/model/run_lstm_gru.py  --horizons 1 5 21 63 # LSTM, GRU (5 seeds)

# 3. inference, robustness, economic value
python scripts/analysis/12_mcs.py --h 1 --loss mae         # Model Confidence Set
python scripts/analysis/cw_spa_tests.py --h 1 5 --loss mae # Clark-West / GW / SPA
python scripts/analysis/dmae_ci_tost.py --h 1 5 --loss mae # equivalence bounds
python scripts/analysis/04_backtest.py                     # trading backtest

# 4. figures
python scripts/analysis/06_figures.py
```

The grid-density robustness check is controlled by the `COFPRED_STEP` environment variable: unset
(or `5`) reproduces the main analysis; `COFPRED_STEP=1` re-evaluates at every trading day and
routes outputs to `results/*_s1`.

## Summary of findings

- At all four horizons (1, 5, 21, 63 trading days) no model — including LSTM, GRU, NHITS, NBEATSx
  and Chronos — beats the naive benchmark with statistical significance; the MCS and SPA tests
  agree.
- Complex models are eliminated at the most powerful discriminating cell (h = 1 under MAE).
- A directional h = 5 trading signal is profitable in-sample but regime-dependent: it earns its
  entire return in the 2024–2025 bull phase and loses money in the 2020–2023 sideways market.

## Citation

```bibtex
@misc{cofpred,
  author       = {Bao Trinh Tan Quang},
  title        = {No Evidence That Off-the-Shelf Complex Models Beat the Random Walk:
                  A Model Confidence Set Analysis of Vietnamese Domestic Robusta Coffee Prices},
  year         = {2026},
  doi          = {10.5281/zenodo.21703789},
  howpublished = {\url{https://github.com/Baottq-dev/cofpred}}
}
```

The archived release (v1.0) — code and processed dataset — is deposited on Zenodo:
<https://doi.org/10.5281/zenodo.21703789>.

## License and contact

The **code** is released under the MIT License (see [`LICENSE`](LICENSE)); the **processed dataset**
(`data/processed/gia_cafe_master_full.csv`) is released under the Creative Commons Attribution 4.0
International (CC BY 4.0) licence. Both apply to the repository contents only and are independent of
any copyright in the associated article.
**Bao Trinh Tan Quang**, AIT Laboratory, FPT University, Da Nang, Vietnam — `baottqde170271@fpt.edu.vn`.
