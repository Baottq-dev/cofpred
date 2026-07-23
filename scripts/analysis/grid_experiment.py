#!/usr/bin/env python3
# -*- coding: utf-8 -*-
'''
grid_experiment.py -- quantify the grid-misalignment artifact (paper Section "sec:grid")
========================================================================================
Compare the UNIFIED last-anchored grid used throughout the paper against the MISALIGNED
configuration that arises when model families anchor their walk-forward windows
differently (classical/ML start-anchored, deep learning end-anchored).

Grids for horizon h (n = aligned sample length, start = int(n*INITIAL_FRAC)):
  UNIFIED  O_U = sorted(range(n-1-h, start-1, -STEP))   # last-anchored (the paper's grid)
  FORWARD  O_F = list(range(start, n-h, STEP))          # start-anchored (the OLD stat/ML grid)

NOTE the two grids coincide EXACTLY whenever (n-1-h-start) % STEP == 0, and are otherwise
disjoint. Whether misalignment bites at all is therefore an arithmetic accident of the
sample length, the split point and STEP -- this is reported per horizon below.

--- Design (revised): the Unified column is never recomputed --------------------------
The Unified column for EVERY model is read straight from results/preds/<model>__h<h>.csv,
i.e. the very forecasts the main tables are built from. It therefore matches the main MCS
tables BY CONSTRUCTION and cannot drift from them.

Only the Misaligned (forward-grid) column requires re-fitting, and the re-fit must use the
main pipeline's exact specification:
  * ARIMA(1,1,1) -- statsmodels, enforce_stationarity=False, enforce_invertibility=False
                    (mirrors scripts/analysis/10_robustness_baseline.py:forecast_arima)
  * Ridge        -- F24 features, StandardScaler pipeline, delta target, horizon-specific
                    alpha, training rows tr = d-h+1 skipped when tr <= 20
                    (mirrors scripts/model/modeling_pipeline_multihorizon.py:walk_forward)
  * Deep learning -- never re-fit; the saved five-seed ensembles are reused on both grids.

--- Self-check gate -------------------------------------------------------------------
Before a model's misaligned number is reported, the same re-fit function is run on the
UNIFIED grid and its MAE compared with the stored forecasts. If the deviation exceeds
--gate percent the model is marked [FAIL] and DROPPED from the table for that horizon:
a re-fit that cannot reproduce the pipeline is not allowed to speak about it.

Run (cofpred env):
  python scripts/analysis/grid_experiment.py --h 1 5 21 63 --out results/grid_experiment
'''
import argparse, os, sys
import numpy as np
import pandas as pd

# ---- reuse the project's exact alignment / feature sets from _config.py ----
TARGET = 'Gia_target'; INITIAL_FRAC = 0.60; STEP = 5
_AR = ['target_lag1', 'target_lag2', 'target_lag3', 'target_ret_lag1',
       'MA5', 'MA10', 'std5', 'dayofweek', 'month']
_EXO = ['london_vnd_kg_lag1', 'usdvnd_lag1', 'diesel', 'diesel_chg_1m',
        'diesel_chg_3m', 'Luong_lag1m', 'rain_90d', 'oni', 'waterbal_90d']
_SUPPLY = ['area_tn', 'prod_tn', 'yield_tn', 'tonkho_tan',
           'dongia_lag1m', 'dongia_ret_lag1m']
F24 = _AR + _EXO + _SUPPLY

# Ridge regularisation per horizon -- copied from make_models() in
# scripts/model/modeling_pipeline_multihorizon.py (the _cfg dict).
RIDGE_ALPHA = {1: 0.5, 5: 1.0, 21: 5.0, 63: 10.0}

_cfg = None
_here = os.path.dirname(os.path.abspath(__file__))
for _c in [os.path.join(_here, 'analysis'), os.path.join(_here, '..', 'analysis'),
           os.path.join(_here, 'scripts', 'analysis'), _here]:
    if os.path.exists(os.path.join(_c, '_config.py')):
        sys.path.insert(0, _c)
        try:
            import _config as _cfg
            TARGET, INITIAL_FRAC, STEP, F24 = _cfg.TARGET, _cfg.INITIAL_FRAC, _cfg.STEP, _cfg.F24
        except Exception:
            _cfg = None
        break


def load_master(path):
    if _cfg is not None:
        return _cfg.load_master(path)
    df = pd.read_csv(path)
    for c in ['date', 'Date', 'Ngay', 'ngay']:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]); df = df.sort_values(c).reset_index(drop=True)
            if c != 'Ngay':
                df = df.rename(columns={c: 'Ngay'})
            break
    return df


def align_frame(df, feats):
    if _cfg is not None:
        return _cfg.align_frame(df, feats)
    d = df.copy(); d['prev_price'] = d[TARGET].shift(1)
    have = [c for c in feats if c in d.columns]
    d = d.dropna(subset=[TARGET, 'prev_price'] + have).reset_index(drop=True)
    print('[align] rows=' + str(len(d)) + ' features=' + str(len(have)))
    return d, have


def mae(a, p):
    a = np.asarray(a, float); p = np.asarray(p, float)
    return float(np.mean(np.abs(a - p)))


def smape(a, p):
    a = np.asarray(a, float); p = np.asarray(p, float)
    den = np.abs(a) + np.abs(p)
    return float(np.mean(np.where(den > 0, 2.0 * np.abs(a - p) / den, 0.0)) * 100.0)


def O_unified(n, h, start):
    return sorted(range(n - 1 - h, start - 1, -STEP))


def O_forward(n, h, start):
    return list(range(start, n - h, STEP))


# ------------------------- re-fit functions (pipeline-exact) -------------------------
def run_naive(X, price, origins, h):
    yt, pr = [], []
    for d in origins:
        if d + h >= len(price):
            continue
        yt.append(price[d + h]); pr.append(price[d])
    return np.array(yt), np.array(pr)


def run_arima(X, price, origins, h, order=(1, 1, 1)):
    """ARIMA(1,1,1), expanding window. Mirrors 10_robustness_baseline.forecast_arima --
    the enforce_* flags are part of the specification, not a detail."""
    from statsmodels.tsa.arima.model import ARIMA
    yt, pr = [], []
    for d in origins:
        if d + h >= len(price):
            continue
        try:
            res = ARIMA(price[:d + 1], order=order,
                        enforce_stationarity=False, enforce_invertibility=False).fit()
            fc = float(np.asarray(res.forecast(steps=h))[-1])
        except Exception:
            fc = float(price[d])          # same naive fallback as the main pipeline
        yt.append(price[d + h]); pr.append(fc)
    return np.array(yt), np.array(pr)


def run_ridge(X, price, origins, h):
    """Ridge on F24, delta target. Mirrors modeling_pipeline_multihorizon.walk_forward
    with mode='delta': train rows are only the completed pairs (t, t+h) with t <= d-h."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    alpha = RIDGE_ALPHA.get(h, 1.0)
    yt, pr = [], []
    for d in origins:
        if d + h >= len(price):
            continue
        tr = d - h + 1
        if tr <= 20:
            continue
        Xtr = X[:tr]
        ytr = price[h:h + tr] - price[:tr]                 # delta target
        mdl = Pipeline([('sc', StandardScaler()), ('m', Ridge(alpha=alpha))]).fit(Xtr, ytr)
        raw = float(mdl.predict(X[d:d + 1])[0])
        yt.append(price[d + h]); pr.append(price[d] + raw)
    return np.array(yt), np.array(pr)


REFIT = {'Naive': run_naive, 'ARIMA': run_arima, 'Ridge': run_ridge}


def load_saved(preds_dir, model, h):
    """Read the forecasts the main tables are built from."""
    f = os.path.join(preds_dir, model + '__h' + str(h) + '.csv')
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    return np.asarray(d['y_true'], float), np.asarray(d['pred'], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/processed/gia_cafe_master_full.csv')
    ap.add_argument('--preds', default='results/preds')
    ap.add_argument('--h', type=int, nargs='+', default=[1, 5, 21, 63])
    ap.add_argument('--dl', nargs='+', default=['LSTM', 'NHITS', 'GRU', 'NBEATSx'])
    ap.add_argument('--gate', type=float, default=0.05,
                    help='max %% deviation allowed when reproducing the stored forecasts')
    ap.add_argument('--out', default='results/grid_experiment')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    df = load_master(a.data)
    df, have = align_frame(df, F24)
    price = df[TARGET].values.astype(float)
    X = df[[c for c in F24 if c in have]].values.astype(float)
    n = len(df); start = int(n * INITIAL_FRAC)
    print('n=' + str(n) + '  start=' + str(start) + '  STEP=' + str(STEP) +
          '  features=' + str(X.shape[1]))

    gate_log = []
    for h in a.h:
        OU = O_unified(n, h, start); OF = O_forward(n, h, start)
        identical = (set(OU) == set(OF))
        print('')
        print('===== horizon h=' + str(h) + ' =====')
        print('|O_U|=' + str(len(OU)) + ' [' + str(OU[0]) + '..' + str(OU[-1]) + ']  ' +
              '|O_F|=' + str(len(OF)) + ' [' + str(OF[0]) + '..' + str(OF[-1]) + ']  ' +
              'grids identical=' + str(identical) +
              '  ((n-1-h-start) % STEP = ' + str((n - 1 - h - start) % STEP) + ')')

        rows = []
        # ---- statistical/ML: unified from saved, forward re-fit behind the gate ----
        for label, fn in REFIT.items():
            sav = load_saved(a.preds, label, h)
            if sav is None:
                print('  [skip] no saved preds for ' + label + ' at h=' + str(h))
                continue
            mae_sav = mae(sav[0], sav[1])

            yU, pU = fn(X, price, OU, h)            # reproduction on the SAME grid
            mae_re = mae(yU, pU)
            dev = abs(mae_re - mae_sav) / mae_sav * 100.0
            ok = dev <= a.gate
            print('  [{}] {:10s} saved={:10.2f}  refit(O_U)={:10.2f}  dev={:6.3f}%'
                  .format('OK  ' if ok else 'FAIL', label, mae_sav, mae_re, dev))
            gate_log.append(dict(h=h, model=label, MAE_saved=mae_sav,
                                 MAE_refit_unified=mae_re, dev_pct=dev, passed=ok))
            if not ok:
                print('       -> DROPPED from the table: the re-fit does not reproduce '
                      'the main pipeline, so its forward-grid number is not comparable.')
                continue

            if identical:
                # the two grids are the same set of origins; any difference would be
                # re-fit noise, not misalignment
                mae_f, smape_f = mae_sav, smape(sav[0], sav[1])
            else:
                yF, pF = fn(X, price, OF, h)
                mae_f, smape_f = mae(yF, pF), smape(yF, pF)

            rows.append(dict(model=label, group='stat/ML',
                             MAE_unified=mae_sav, sMAPE_unified=smape(sav[0], sav[1]),
                             MAE_forward=mae_f, sMAPE_forward=smape_f,
                             repro_dev_pct=round(dev, 4)))

        # ---- deep learning: saved five-seed ensembles, identical under both regimes ----
        for m in a.dl:
            dl = load_saved(a.preds, m, h)
            if dl is None:
                print('  [skip] no saved preds for ' + m + ' at h=' + str(h)); continue
            rows.append(dict(model=m, group='DL',
                             MAE_unified=mae(dl[0], dl[1]), sMAPE_unified=smape(dl[0], dl[1]),
                             MAE_forward=np.nan, sMAPE_forward=np.nan, repro_dev_pct=0.0))

        if not rows:
            print('  [warn] nothing to report at h=' + str(h)); continue

        res = pd.DataFrame(rows)
        res['grid_identical'] = identical
        # misaligned metric: stat/ML from the FORWARD grid, DL from the UNIFIED grid
        res['MAE_misaligned'] = np.where(res['group'] == 'stat/ML', res['MAE_forward'], res['MAE_unified'])
        res['sMAPE_misaligned'] = np.where(res['group'] == 'stat/ML', res['sMAPE_forward'], res['sMAPE_unified'])
        res['rank_unified'] = res['MAE_unified'].rank(method='min').astype(int)
        res['rank_misaligned'] = res['MAE_misaligned'].rank(method='min').astype(int)
        res = res.sort_values('rank_unified').reset_index(drop=True)
        fout = os.path.join(a.out, 'grid_experiment_h' + str(h) + '.csv')
        res.to_csv(fout, index=False)

        show = res[['model', 'group', 'MAE_unified', 'MAE_misaligned',
                    'sMAPE_unified', 'sMAPE_misaligned', 'rank_unified', 'rank_misaligned']]
        print(show.round(3).to_string(index=False))

        # data-driven verdict
        naive_u = res.loc[res['model'] == 'Naive', 'rank_unified'].iloc[0]
        naive_m = res.loc[res['model'] == 'Naive', 'rank_misaligned'].iloc[0]
        print('Naive rank: unified=' + str(naive_u) + '  misaligned=' + str(naive_m))
        if identical:
            print('VERDICT: the two grids are the SAME set of origins at this horizon '
                  '((n-1-h-start) is divisible by STEP), so misalignment has no effect '
                  'here by construction.')
        else:
            flipped = res[(res['rank_misaligned'] < naive_m) & (res['rank_unified'] > naive_u)]
            dl_flip = flipped[flipped['group'] == 'DL']
            if len(dl_flip):
                print('VERDICT: misalignment creates a SPURIOUS DL win for: ' +
                      ', '.join(dl_flip['model'].tolist()))
            elif len(flipped):
                print('VERDICT: misalignment lifts above Naive (no DL among them): ' +
                      ', '.join(flipped['model'].tolist()))
            else:
                print('VERDICT: no model overtakes Naive purely from misalignment at this '
                      'horizon; read the sMAPE gap between the two regimes.')
        print('saved -> ' + fout)

    if gate_log:
        gl = pd.DataFrame(gate_log)
        fp = os.path.join(a.out, 'reproduction_gate.csv')
        gl.to_csv(fp, index=False)
        print('')
        print('===== reproduction gate (threshold ' + str(a.gate) + '%) =====')
        print(gl.round(4).to_string(index=False))
        nfail = int((~gl['passed']).sum())
        print(('ALL PASSED' if nfail == 0 else str(nfail) + ' FAILED') + ' -> ' + fp)


if __name__ == '__main__':
    main()
