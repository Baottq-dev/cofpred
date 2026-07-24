# -*- coding: utf-8 -*-
"""
01_descriptive_stats.py  --  Thong ke mo ta + kiem dinh tinh dung + tuong quan.

TACH tu thongke.py cu (chi giu phan SO LIEU, bo phan ve hinh -> xem 06_figures.py).
SUA: dung ten cot dac trung DUNG voi master (london_vnd_kg_lag1, usdvnd_lag1, ...)
     thay vi ten tho de tranh bi bo qua thau lang.

Xuat: results/descriptive_stats.csv, results/stationarity.csv, in tuong quan ra man hinh.
Chay:  python analysis/01_descriptive_stats.py
"""
import os, sys, warnings
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis, jarque_bera
from statsmodels.tsa.stattools import adfuller, kpss
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _config import load_master, TARGET

os.makedirs("results/statistical", exist_ok=True)

# Bien ngoai sinh mo ta (ten DUNG voi master; contemporaneous neu co, else lag1)
EXO_DESC = ["london_vnd_kg", "usdvnd", "diesel", "oni", "rain_90d", "waterbal_90d"]


def _resolve(df, name):
    if name in df.columns:
        return name
    for alt in (f"{name}_lag1", f"{name}_lag1m"):
        if alt in df.columns:
            return alt
    return None


def desc(x):
    x = pd.Series(x).dropna().astype(float)
    jb, jbp = jarque_bera(x)[:2]
    return dict(N=len(x), mean=x.mean(), sd=x.std(), min=x.min(),
                p25=x.quantile(.25), median=x.median(), p75=x.quantile(.75),
                max=x.max(), skew=skew(x), kurt=kurtosis(x, fisher=False),
                JB=jb, JB_p=jbp)


def flat_runs(is_flat):
    """Do dai cac chuoi ngay LIEN TIEP khong doi gia (run-length encoding)."""
    runs, cur = [], 0
    for v in np.asarray(is_flat, dtype=bool):
        if v:
            cur += 1
        elif cur:
            runs.append(cur); cur = 0
    if cur:
        runs.append(cur)
    return np.asarray(runs, dtype=int)


def price_updating_diagnostic(df):
    """Chan doan quy trinh CAP NHAT GIA (referee point: gia khao sat co the bi 'dan').

    Bang 1 cho median log-return = 0.0000 -> dau hieu mot ty le dang ke ngay co gia
    KHONG DOI. Neu ty le do lon, hanh vi 'gan random walk' mot phan la ARTIFACT cua
    quy trinh cong bo gia chu khong phai bang chung hieu qua thi truong. Chan doan nay
    phai nam o Muc 2, khong phai day xuong Limitations.
    """
    rows = []
    series = [("Domestic (target)", df[TARGET])]
    for c in ["london_vnd_kg", "london_vnd_kg_lag1"]:
        if c in df.columns:
            series.append((f"London ({c})", df[c]))
            break

    for name, s in series:
        s = pd.Series(s).dropna().astype(float)
        d = s.diff().dropna()
        n = len(d)
        flat = (d == 0)
        runs = flat_runs(flat)
        rows.append(dict(
            series=name, N_changes=n,
            zero_change_days=int(flat.sum()),
            zero_change_pct=round(100.0 * flat.sum() / n, 2),
            n_flat_runs=int(len(runs)),
            flat_run_mean=round(float(runs.mean()), 2) if len(runs) else 0.0,
            flat_run_median=float(np.median(runs)) if len(runs) else 0.0,
            flat_run_max=int(runs.max()) if len(runs) else 0,
            flat_run_ge2_pct=round(100.0 * float((runs >= 2).sum()) / len(runs), 2) if len(runs) else 0.0,
        ))
    out = pd.DataFrame(rows)
    out.to_csv("results/statistical/price_updating.csv", index=False)

    print("\n=== PRICE-UPDATING DIAGNOSTIC (ngay dung gia / flat runs) ===")
    print(out.to_string(index=False))

    # phan bo do dai flat-run cua chuoi muc tieu
    d = pd.Series(df[TARGET]).dropna().astype(float).diff().dropna()
    runs = flat_runs(d == 0)
    if len(runs):
        vc = pd.Series(runs).value_counts().sort_index()
        dist = pd.DataFrame({"run_length": vc.index, "count": vc.values})
        dist["pct_of_runs"] = (100.0 * dist["count"] / dist["count"].sum()).round(2)
        dist.to_csv("results/statistical/price_flat_run_dist.csv", index=False)
        print("\n--- Phan bo do dai chuoi ngay dung gia (target) ---")
        print(dist.to_string(index=False))
    return out


def main():
    df = load_master()
    df = df.dropna(subset=[TARGET]).copy()
    df["ret"] = np.log(df[TARGET]).diff()

    # --- Thong ke mo ta ---
    rows = []
    series = [("Gia (level)", df[TARGET]), ("Log-return", df["ret"])]
    for name in EXO_DESC:
        col = _resolve(df, name)
        if col is not None:
            series.append((col, df[col]))
        else:
            print(f"[bo qua] khong tim thay cot cho '{name}'")
    print("=== DESCRIPTIVE STATS ===")
    for name, s in series:
        d = desc(s)
        d = {"var": name, **{k: round(v, 4) for k, v in d.items()}}
        rows.append(d)
        print(name, {k: v for k, v in d.items() if k != "var"})
    pd.DataFrame(rows).to_csv("results/statistical/descriptive_stats.csv", index=False)

    # --- Tinh dung ADF + KPSS ---
    print("\n=== STATIONARITY ===")
    st_rows = []
    for name, s in [("Gia (level)", df[TARGET].dropna()),
                    ("Log-return", df["ret"].dropna())]:
        adf = adfuller(s, autolag="AIC")
        kp = kpss(s, regression="c", nlags="auto")
        st_rows.append(dict(series=name, ADF_stat=round(adf[0], 3), ADF_p=round(adf[1], 4),
                            KPSS_stat=round(kp[0], 3), KPSS_p=round(kp[1], 4)))
        print(f"{name}: ADF stat={adf[0]:.3f} p={adf[1]:.4f} | "
              f"KPSS stat={kp[0]:.3f} p={kp[1]:.4f}")
    pd.DataFrame(st_rows).to_csv("results/statistical/stationarity.csv", index=False)
    print("  (KPSS p la CAN: gia tri in ra co the bi chan o 0.01/0.10.)")

    # --- Tuong quan ret vs EXO ---
    print("\n=== CORRELATION (ret vs EXO) ===")
    cols = ["ret"] + [c for c in (_resolve(df, n) for n in EXO_DESC) if c]
    print(df[cols].corr().round(3).to_string())

    # --- Chan doan quy trinh cap nhat gia (ngay dung gia / flat runs) ---
    price_updating_diagnostic(df)

    print("\n[done] -> results/statistical/descriptive_stats.csv , results/statistical/stationarity.csv , "
          "results/statistical/price_updating.csv , results/statistical/price_flat_run_dist.csv")


if __name__ == "__main__":
    main()
