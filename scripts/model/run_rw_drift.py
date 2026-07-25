#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_rw_drift.py  --  Benchmark RANDOM WALK WITH DRIFT.

LY DO (referee point): mau out-of-sample gan nhu trung voi giai doan tang gia
2023-2025 (gia tang ~4,7 lan). Trong mot chuoi co drift manh nhu vay, RW-KHONG-drift
la benchmark kha dac thu; reviewer se hoi "phai chang chi la chon benchmark thuan loi?".
Them RW-with-drift la benchmark tu nhien, re, va tra loi trước cau hoi do.

DINH NGHIA (expanding, chi dung thong tin den goc o):
    drift_o = (price[o] - price[0]) / o          # trung binh thay doi ngay
    pred    = price[o] + h * drift_o
Ban rolling (tuy chon --window W):
    drift_o = (price[o] - price[o-W]) / W

CAN KHOP LUOI: script KHONG tu tinh lai dropna. No doc thang results/preds/Naive__h<h>.csv
(da co Ngay = ngay muc tieu o+h, anchor = price[o], y_true = price[o+h]) roi ANH XA
nguoc ve chi so goc o de tinh drift. Nho vay luoi ngay TRUNG KHIT tuyet doi voi Naive
va moi model khac -> MCS/SPA khong bi lech mau.

CHAY:
  python scripts/model/run_rw_drift.py
  python scripts/model/run_rw_drift.py --window 252     # them ban rolling drift
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_preds import save_preds, results_sfx

ROOT = r"E:\FPT\AI\SEM8_AI\DAP391m\project\CofPred"
DATA_PATH = os.path.join(ROOT, "data", "processed", "gia_cafe_master_full.csv")
PREDS_DIR = os.path.join(ROOT, "results", "preds" + results_sfx())   # '' khi STEP=5; '_s1' khi COFPRED_STEP=1
TARGET = "Gia_target"
HORIZONS = [1, 5, 21, 63]

# Cung bo feature can khop nhu run_dl_models.py -> N=1516
_ALIGN_FEATURES = ['target_lag1', 'target_lag2', 'target_lag3', 'target_ret_lag1',
                   'MA5', 'MA10', 'std5', 'dayofweek', 'month', 'london_vnd_kg_lag1',
                   'usdvnd_lag1', 'diesel', 'diesel_chg_1m', 'diesel_chg_3m',
                   'Luong_lag1m', 'rain_90d', 'oni', 'waterbal_90d']


def load_series():
    """Tra ve (dates, price) tren mau da can khop (ky vong N=1516)."""
    df = pd.read_csv(DATA_PATH)
    date_col = None
    for c in ["Ngay", "date", "Date", "ngay"]:
        if c in df.columns:
            date_col = c
            break
    if date_col is None:
        raise SystemExit("Khong tim thay cot ngay trong master")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    df["prev_price"] = df[TARGET].shift(1)
    have = [c for c in _ALIGN_FEATURES if c in df.columns]
    df = df.dropna(subset=[TARGET, "prev_price"] + have).reset_index(drop=True)
    print(f"[load] N={len(df)} (ky vong 1516), {df[date_col].min().date()} -> {df[date_col].max().date()}")
    return df[date_col].values, df[TARGET].astype(float).values


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", type=int, nargs="+", default=HORIZONS)
    ap.add_argument("--preds", default=PREDS_DIR)
    ap.add_argument("--window", type=int, default=0,
                    help="0 = expanding drift (mac dinh); W>0 = rolling drift W ngay, "
                         "xuat them model 'RWDriftRoll'")
    a = ap.parse_args()

    dates, price = load_series()
    posmap = {pd.Timestamp(d): i for i, d in enumerate(dates)}

    rows = []
    for h in a.horizons:
        nv_fp = os.path.join(a.preds, f"Naive__h{h}.csv")
        if not os.path.exists(nv_fp):
            print(f"[h={h}] thieu {nv_fp}; bo qua")
            continue
        nv = pd.read_csv(nv_fp)
        nv["Ngay"] = pd.to_datetime(nv["Ngay"])

        tdates, yt, anc, pred_exp, pred_roll = [], [], [], [], []
        for _, r in nv.iterrows():
            t = posmap.get(pd.Timestamp(r["Ngay"]))
            if t is None:
                continue
            o = t - h                       # chi so goc du bao
            if o <= 0:
                continue
            drift = (price[o] - price[0]) / o          # expanding
            tdates.append(r["Ngay"])
            yt.append(float(price[t]))
            anc.append(float(price[o]))
            pred_exp.append(float(price[o] + h * drift))
            if a.window > 0:
                w = min(a.window, o)
                pred_roll.append(float(price[o] + h * (price[o] - price[o - w]) / w))

        yt = np.asarray(yt); anc = np.asarray(anc); pe = np.asarray(pred_exp)
        save_preds("RWDrift", h, tdates, yt, pe, anchor=anc, outdir=a.preds)
        mae_d = float(np.mean(np.abs(yt - pe)))
        mae_n = float(np.mean(np.abs(yt - anc)))
        rec = dict(model="RWDrift", h=h, n=len(yt), MAE=round(mae_d, 1),
                   MAE_naive=round(mae_n, 1),
                   dMAE_pct=round(100 * (mae_d / mae_n - 1), 2) if mae_n > 0 else None)
        rows.append(rec)
        print(f"  RWDrift    h={h:2d}: MAE={mae_d:9.1f}  Naive={mae_n:9.1f}  "
              f"dMAE%={100*(mae_d/mae_n-1):+6.2f}  n={len(yt)}")

        if a.window > 0:
            pr = np.asarray(pred_roll)
            save_preds("RWDriftRoll", h, tdates, yt, pr, anchor=anc, outdir=a.preds)
            mae_r = float(np.mean(np.abs(yt - pr)))
            rows.append(dict(model="RWDriftRoll", h=h, n=len(yt), MAE=round(mae_r, 1),
                             MAE_naive=round(mae_n, 1),
                             dMAE_pct=round(100 * (mae_r / mae_n - 1), 2) if mae_n > 0 else None))
            print(f"  RWDriftRoll h={h:2d}: MAE={mae_r:9.1f}  dMAE%={100*(mae_r/mae_n-1):+6.2f}")

    out = pd.DataFrame(rows)
    od = os.path.join(ROOT, "results", "TS_model")
    os.makedirs(od, exist_ok=True)
    fp = os.path.join(od, "rw_drift_comparison.csv")
    out.to_csv(fp, index=False)
    print(f"\n[done] -> {fp}")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
