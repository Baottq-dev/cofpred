# -*- coding: utf-8 -*-
"""Sinh than bang LaTeX tu CSV robustness moi (Tier 1+2). Khop format main.tex."""
import os
from decimal import Decimal, ROUND_HALF_UP

import pandas as pd

R = r"E:\FPT\AI\SEM8_AI\DAP391m\project\CofPred\results\robustness"
OUT = r"E:\FPT\AI\SEM8_AI\DAP391m\project\CofPred\docs\paper\TABLES_TIER12.tex"


def disp(m):
    return {"ARIMAX(1,1,1)": "ARIMAX", "RWDrift": "RW-drift"}.get(m, m)


def num(x, dec=1):
    """Round half UP, not half-to-even.

    Python's round()/f-string use banker's rounding, so a value landing exactly on
    .x5 rounds differently depending on the preceding digit. That is how the MCS
    tables and the full-metrics tables came to print 1,576.8 and 1,576.7 for the
    same model. Fix the rule once, here, and use it for every table.
    """
    q = Decimal(1).scaleb(-dec) if dec else Decimal(1)
    s = str(Decimal(float(x)).quantize(q, rounding=ROUND_HALF_UP))
    whole, _, frac = s.partition(".")
    out = "{:,}".format(int(whole))
    return out + ("." + frac if frac else "")


def load_mcs(h, loss):
    d = pd.read_csv(os.path.join(R, f"mcs_h{h}_{loss}.csv"))
    if loss == "mae":
        # The MCS file stores MAE already rounded to 2 dp; rounding that again to 1 dp
        # double-rounds (1576.7473 -> 1576.75 -> 1576.8). Take the loss straight from
        # full_metrics, which is rounded exactly once from the raw forecasts.
        fm = pd.read_csv(os.path.join(R, f"full_metrics_h{h}.csv")).set_index("model")["MAE"]
        d["MAE_or_MSE"] = d["model"].map(fm).fillna(d["MAE_or_MSE"])
    # sort by loss value ascending (MAE_or_MSE)
    return d.sort_values("MAE_or_MSE").reset_index(drop=True)


def load_fm(h):
    return pd.read_csv(os.path.join(R, f"full_metrics_h{h}.csv")).sort_values("MAE").reset_index(drop=True)


lines = []
def w(s=""):
    lines.append(s)


# ============ MCS MAE (2a-2d): Model & MAE & MCS status & p (MCS) ============
for tag, h in [("2a", 1), ("2b", 5), ("2c", 21), ("2d", 63)]:
    d = load_mcs(h, "mae")
    n_in = int((d.status == "IN_MCS").sum())
    p_in = d.loc[d.status == "IN_MCS", "p_MCS"].max()
    w(f"%%%%% TABLE {tag}  (MCS MAE h={h}) | superior set {n_in}/{len(d)}, p={p_in} %%%%%")
    for _, r in d.iterrows():
        if r.status == "IN_MCS":
            st, pv = "IN", f"{p_in}"
        else:
            st, pv = "eliminated", f"{r.p_MCS}"
        w(f"{disp(r.model)} & {num(r.MAE_or_MSE)} & {st} & {pv} \\\\")
    w()


# ============ MCS MSE (3a h=1, 3b h=5): Model & MSE(million) & Status ============
for tag, h in [("3a", 1), ("3b", 5)]:
    d = load_mcs(h, "mse")
    n_in = int((d.status == "IN_MCS").sum())
    p_in = d.loc[d.status == "IN_MCS", "p_MCS"].max()
    w(f"%%%%% TABLE {tag}  (MCS MSE h={h}) | superior set {n_in}/{len(d)}, p={p_in} %%%%%")
    for _, r in d.iterrows():
        st = "IN" if r.status == "IN_MCS" else "eliminated"
        w(f"{disp(r.model)} & {num(r.MAE_or_MSE/1e6, 2)} & {st} \\\\")
    w()


# ============ MCS MSE 3cd (h21 + h63), sorted by h21 MSE ============
d21 = load_mcs(21, "mse").set_index("model")["MAE_or_MSE"] / 1e6
d63 = load_mcs(63, "mse").set_index("model")["MAE_or_MSE"] / 1e6
p21 = pd.read_csv(os.path.join(R, "mcs_h21_mse.csv"))
p63 = pd.read_csv(os.path.join(R, "mcs_h63_mse.csv"))
n21 = int((p21.status == "IN_MCS").sum()); pp21 = p21.loc[p21.status == "IN_MCS", "p_MCS"].max()
n63 = int((p63.status == "IN_MCS").sum()); pp63 = p63.loc[p63.status == "IN_MCS", "p_MCS"].max()
order = d21.sort_values().index
w(f"%%%%% TABLE 3cd (MCS MSE h21 & h63) | h21 {n21}/{len(p21)} p={pp21} ; h63 {n63}/{len(p63)} p={pp63} %%%%%")
for m in order:
    w(f"{disp(m)} & {num(d21[m], 2)} & {num(d63[m], 2)} \\\\")
w()


# ============ full_metrics (fm1-63): Model & MAE & RMSE & sMAPE & MASE ============
for tag, h in [("fm1", 1), ("fm5", 5), ("fm21", 21), ("fm63", 63)]:
    d = load_fm(h)
    w(f"%%%%% TABLE {tag} (full metrics h={h}) %%%%%")
    for _, r in d.iterrows():
        w(f"{disp(r.model)} & {num(r.MAE)} & {num(r.RMSE)} & {r['sMAPE(%)']:.2f} & {r.MASE:.2f} \\\\")
    w()


# ============ move_ratio side table (for reviewer #7) ============
w("%%%%% MOVE_RATIO (E|dyhat|/E|dy|) per horizon, ML+DL %%%%%")
mods = ["RW-drift", "Lasso", "Ridge", "ElasticNet", "SVR", "kNN", "XGBoost",
        "RandomForest", "LightGBM", "LSTM", "GRU", "NHITS", "NBEATSx"]
w("Model & $h{=}1$ & $h{=}5$ & $h{=}21$ & $h{=}63$ \\\\")
fmall = {h: load_fm(h).assign(model=lambda x: x.model.map(disp)).set_index("model") for h in (1, 5, 21, 63)}
for m in mods:
    cells = []
    for h in (1, 5, 21, 63):
        if m in fmall[h].index and pd.notna(fmall[h].loc[m, "move_ratio"]):
            cells.append(f"{fmall[h].loc[m,'move_ratio']:.3f}")
        else:
            cells.append("--")
    w(f"{m} & " + " & ".join(cells) + " \\\\")
w()

open(OUT, "w", encoding="utf-8").write("\n".join(lines))
print("wrote", OUT, "(", len(lines), "lines )")

