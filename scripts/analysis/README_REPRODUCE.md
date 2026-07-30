# Reproduction guide

Step-by-step recipe to reproduce every result in the study from the provided dataset.
All commands are run **from the repository root** (so that `data/processed/gia_cafe_master_full.csv`
resolves) with the `cofpred` environment active:

```bash
conda activate cofpred        # Python 3.11; see ../../requirements.txt
```

The modeling dataset is included (`data/processed/gia_cafe_master_full.csv`), so Stage 0 is
optional. Every stage writes to a local `results/` tree, which is not tracked by git.

---

## Stage 0 — (optional) rebuild the master dataset

Only needed if you want to regenerate the input from raw sources (otherwise skip).

```bash
python scripts/crawl/*.py                     # re-fetch raw sources (weather, ENSO, fuel, USD/VND)
python scripts/process/41_build_master_full.py  # clean + point-in-time merge -> data/processed/
```

## Stage 1 — fit the model roster and export forecasts  → `results/preds/`

Each model writes per-horizon forecasts as `results/preds/<Model>__h<H>.csv` on the shared
walk-forward grid.

```bash
python scripts/model/modeling_pipeline_multihorizon.py       # ML regressors, naive, SARIMAX
python scripts/model/ets_theta_combination.py                # ETS, Theta, combination
python scripts/model/run_rw_drift.py --horizons 1 5 21 63    # random-walk-with-drift benchmark
python scripts/model/run_dl_models.py  --horizons 1 5 21 63  # NHITS, NBEATSx, Chronos (5 seeds)
python scripts/model/run_lstm_gru.py   --horizons 1 5 21 63  # LSTM, GRU (5 seeds)
python scripts/model/dl_ensemble.py                          # aggregate seeds -> ensemble forecast
```

The classical statistical roster (ARIMA/SARIMAX, VECM, GARCH) is run from the notebook
`scripts/model/ts_model.ipynb`.

## Stage 2 — descriptive statistics and series properties  → `results/statistical/`

```bash
python scripts/analysis/01_descriptive_stats.py          # Table 1 Panel A, flat-run diagnostic
python scripts/analysis/01b_descriptive_all_features.py  # full-feature descriptive stats (Table S20)
python scripts/analysis/08_adf_kpss_test.py              # ADF / KPSS unit-root tests (Panel B)
python scripts/analysis/07_variance_ratio.py             # Lo–MacKinlay variance-ratio test (Panel C)
python scripts/analysis/05_cointegration_transmission.py # Engle–Granger, Johansen/VECM, ECM, Granger/ENSO (Panel D)
```

## Stage 3 — forecast comparison, MCS and equivalence bounds  → `results/robustness/`

```bash
# Model Confidence Set (one call per horizon; --h is required)
python scripts/analysis/12_mcs.py --h 1  --loss mae
python scripts/analysis/12_mcs.py --h 5  --loss mae
python scripts/analysis/12_mcs.py --h 1  --loss mse
# ... repeat for h = 21, 63 and both losses

# Clark–West / Giacomini–White and SPA (accepts multiple horizons)
python scripts/analysis/cw_spa_tests.py --h 1 5 21 63 --loss mae
python scripts/analysis/cw_spa_tests.py --h 1 5 21 63 --loss mse

# ΔMAE equivalence bounds (stationary-bootstrap CI vs the naive benchmark)
python scripts/analysis/dmae_ci_tost.py --h 1 5 21 63 --loss mae
```

Outputs: `mcs_h<H>_<loss>.csv`, `cw_gw_h<H>_<loss>.csv`, `spa_h<H>_<loss>.csv`,
`full_metrics_h<H>.csv`, `dmae_ci_h<H>_<loss>.csv`.

## Stage 4 — directional test and FDR correction  → `results/statistical/`

```bash
python scripts/analysis/02_direction_test.py                                    # logistic + Pesaran–Timmermann (F18 vs F24)
python scripts/analysis/03_fdr_correction.py --src results/statistical/direction_test.csv  # Benjamini–Hochberg
```

## Stage 5 — economic value (trading backtest)  → `results/backtest/`

```bash
python scripts/analysis/04_backtest.py --horizons 5 21          # Sharpe, MDD, permutation test
python scripts/analysis/09_backtest_regime_dca.py --horizons 5 21  # regime split + DCA variant
```

## Stage 6 — evaluation-grid robustness

```bash
python scripts/analysis/verify_grid.py --h 1 5 21 63           # confirm all models share one date grid
python scripts/analysis/grid_experiment.py --h 1 5 21 63       # grid-density experiment -> results/grid_experiment/
```

The grid-density robustness of Section 4.9 is produced by re-running Stages 1 and 3 with
`COFPRED_STEP=1` (re-evaluate at every trading day); outputs then route to `results/*_s1/`.
Leave `COFPRED_STEP` unset (or `5`) for the main analysis.

## Stage 7 — figures

```bash
python scripts/analysis/06_figures.py --break_date 2023-07-04 --horizon 5   # -> results/statistical/
python scripts/visualize/make_figures.py                                    # manuscript figures -> results/figures/
```

---

## Script reference

| Script | Produces | Output |
|---|---|---|
| `model/modeling_pipeline_multihorizon.py` | ML regressors, naive, SARIMAX | `results/preds/`, `results/ML_model/` |
| `model/ets_theta_combination.py` | ETS, Theta, combination | `results/preds/` |
| `model/run_rw_drift.py` | random-walk-with-drift | `results/preds/` |
| `model/run_dl_models.py`, `run_lstm_gru.py`, `dl_ensemble.py` | LSTM, GRU, NHITS, NBEATSx, Chronos | `results/preds/`, `results/DL_model/` |
| `analysis/01_descriptive_stats.py`, `01b_descriptive_all_features.py` | descriptive statistics | `results/statistical/` |
| `analysis/07_variance_ratio.py`, `08_adf_kpss_test.py`, `05_cointegration_transmission.py` | series-property tests | `results/statistical/` |
| `analysis/12_mcs.py`, `mcs_tsq.py` | Model Confidence Set | `results/robustness/` |
| `analysis/cw_spa_tests.py`, `dmae_ci_tost.py` | CW/GW, SPA, equivalence bounds | `results/robustness/` |
| `analysis/02_direction_test.py`, `03_fdr_correction.py` | directional accuracy + FDR | `results/statistical/` |
| `analysis/04_backtest.py`, `09_backtest_regime_dca.py` | trading backtest | `results/backtest/` |
| `analysis/verify_grid.py`, `grid_experiment.py` | evaluation-grid robustness | `results/`, `results/grid_experiment/` |
| `analysis/06_figures.py`, `visualize/make_figures.py` | figures | `results/statistical/`, `results/figures/` |

## Notes

- **Determinism.** The stationary bootstrap uses seed `1234` (MCS, CW/SPA, equivalence bounds);
  the backtest permutation test uses seed `42`; neural networks are reported as 5-seed ensembles.
  Exact figures can differ by a negligible amount across library versions or hardware.
- **Config.** Shared settings (dataset path, the F18/F24 feature sets, the walk-forward grid with
  `INITIAL_FRAC=0.60`, `STEP=5`, `HORIZONS=[1,5,21,63]`) live in `scripts/analysis/_config.py`.
- `12_mcs.py` requires `--h`; `cw_spa_tests.py` defaults to `--loss mse`, so pass `--loss mae`
  explicitly for the MAE tables.
