# -*- coding: utf-8 -*-
"""
01b_descriptive_all_features.py -- Thong ke mo ta cho TOAN BO dac trung F18/F24.

Muc dich (referee / chuan Journal of Forecasting): Table 1 Panel A trong bai chi co 8 bien
dau muc; cac bai JoF cung dang (Wu 2024 Table 2, Mendonca 2025 Table A1) cho thong ke mo ta
cho MOI bien dau vao. Script nay sinh Bang S20 (Supporting Information) phu het 22 dac trung
mo hinh = F24 tru 2 chi bao lich (dayofweek, month, la hang so tat dinh).

TAI DUNG:
- desc() nap nguyen ban tu 01_descriptive_stats.py (dam bao dung PHUONG PHAP: N, mean, sd,
  min, p25, median, p75, max, skew, kurt[fisher=False], JB, JB_p) -> khop Panel A.
- load_master, TARGET, AR/EXO/SUPPLY tu _config.py.

Mau: N=1,544 (df.dropna(subset=[TARGET])) -- GIONG Panel A. desc() bo NaN theo tung cot nen
N moi bien co the < 1544 (warm-up cua MA/rain_90d/lag), dung nhu Panel A bao cao.

KHONG dung/ghi de ket qua canonical STEP=5. Chi ghi FILE MOI:
  results/statistical/descriptive_stats_full.csv
  results/statistical/descriptive_stats_full_rows.tex   (fragment de dan vao supplement)

Chay tu goc repo:  conda run -n cofpred python scripts/analysis/01b_descriptive_all_features.py
"""
import os, sys, importlib.util
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from _config import load_master, TARGET, AR, EXO, SUPPLY  # noqa: E402

# --- nap desc() nguyen ban tu 01_descriptive_stats.py (ten file bat dau bang so -> importlib) ---
_spec = importlib.util.spec_from_file_location(
    "desc_mod", os.path.join(HERE, "01_descriptive_stats.py"))
_desc_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_desc_mod)
desc = _desc_mod.desc

os.makedirs("results/statistical", exist_ok=True)

# 22 dac trung = F24 tru 2 chi bao lich; giu thu tu theo 3 nhom (khop cau truc F18/F24 + Phu luc D)
CALENDAR = ["dayofweek", "month"]
PANEL_A = [c for c in AR if c not in CALENDAR]          # 7 endogenous/technical
PANEL_B = list(EXO)                                     # 9 exogenous
PANEL_C = list(SUPPLY)                                  # 6 supply (mo rong F24)

DISPLAY = {
    "target_lag1": "Price lag 1", "target_lag2": "Price lag 2", "target_lag3": "Price lag 3",
    "target_ret_lag1": "Lagged return", "MA5": "MA(5)", "MA10": "MA(10)", "std5": "Std(5)",
    "london_vnd_kg_lag1": "London (lag 1)", "usdvnd_lag1": "USD/VND (lag 1)",
    "diesel": "Diesel", "diesel_chg_1m": "Diesel chg.\\ 1m", "diesel_chg_3m": "Diesel chg.\\ 3m",
    "Luong_lag1m": "Export volume (lag 1m)", "rain_90d": "Rainfall 90-day",
    "oni": "ONI (ENSO)", "waterbal_90d": "Water balance 90-day",
    "area_tn": "Area (Central Highlands)", "prod_tn": "Output (Central Highlands)",
    "yield_tn": "Yield (Central Highlands)", "tonkho_tan": "Ending stocks",
    "dongia_lag1m": "Export unit price (lag 1m)",
    "dongia_ret_lag1m": "Export unit-price chg.\\ (lag 1m)",
}


def row_fmt(mean):
    """Chon (so chu so, dung phay ngan cach) theo do lon cua MEAN, ap CHUNG cho ca hang
    (mean/sd/min/median/max) de tranh lech dinh dang trong cung 1 hang."""
    m = abs(mean)
    if m >= 100:
        return 1, True      # bien muc/dem: 1 chu so, phay ngan cach
    if m >= 1:
        return 3, False     # bien nho (vd yield ~2.6): 3 chu so
    return 4, False         # ty le/loi suat (<1): 4 chu so


def fm(v, dec, comma):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "---"
    s = f"{v:,.{dec}f}" if comma else f"{v:.{dec}f}"
    return s.replace("-", "$-$")


def f3(v):
    return f"{v:.3f}".replace("-", "$-$")


def fjb(jb, p):
    stat = f"{jb:,.1f}".replace("-", "$-$")
    ptxt = "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"
    return f"{stat} ({ptxt})"


def main():
    df = load_master()
    df = df.dropna(subset=[TARGET]).copy()

    rows_csv, tex_panels = [], {}
    for panel_name, cols in [("A_endogenous", PANEL_A), ("B_exogenous", PANEL_B), ("C_supply", PANEL_C)]:
        tex_rows = []
        for c in cols:
            if c not in df.columns:
                print(f"[bo qua] khong tim thay cot '{c}' trong master")
                continue
            d = desc(df[c])
            rows_csv.append({"panel": panel_name, "var": c, "display": DISPLAY.get(c, c),
                             **{k: round(v, 6) for k, v in d.items()}})
            name = DISPLAY.get(c, c)
            dec, comma = row_fmt(d["mean"])
            tex_rows.append(
                f"{name} & {d['N']:,} & {fm(d['mean'], dec, comma)} & {fm(d['sd'], dec, comma)} & "
                f"{fm(d['min'], dec, comma)} & {fm(d['median'], dec, comma)} & {fm(d['max'], dec, comma)} & "
                f"{f3(d['skew'])} & {f3(d['kurt'])} & {fjb(d['JB'], d['JB_p'])} \\\\")
        tex_panels[panel_name] = tex_rows

    pd.DataFrame(rows_csv).to_csv("results/statistical/descriptive_stats_full.csv", index=False)

    labels = {"A_endogenous": "Panel A. Endogenous / technical features (VND/kg unless noted)",
              "B_exogenous": "Panel B. Exogenous features",
              "C_supply": "Panel C. Central-Highlands supply features (F24 extension)"}
    with open("results/statistical/descriptive_stats_full_rows.tex", "w", encoding="utf-8") as f:
        for pn in ["A_endogenous", "B_exogenous", "C_supply"]:
            f.write(f"%% {labels[pn]}\n")
            for r in tex_panels[pn]:
                f.write(r + "\n")
            f.write("\n")

    print("=== DESCRIPTIVE STATS (all F18/F24 features, N=1,544 sample) ===")
    print(pd.DataFrame(rows_csv)[["panel", "var", "N", "mean", "sd", "min", "median", "max",
                                  "skew", "kurt"]].to_string(index=False))
    print("\n[done] -> results/statistical/descriptive_stats_full.csv")
    print("[done] -> results/statistical/descriptive_stats_full_rows.tex (LaTeX fragment)")


if __name__ == "__main__":
    main()
