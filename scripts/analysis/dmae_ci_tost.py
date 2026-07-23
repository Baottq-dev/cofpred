#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dmae_ci_tost.py  --  Khoang tin cay bootstrap + kiem dinh tuong duong (TOST) cho dMAE%.

VAN DE (referee point): tieu de va abstract khang dinh "complex models do not beat the
random walk", nhung bang chung la mot chuoi p-value KHONG BAC BO. Voi mau nho, do la
"absence of evidence", khong phai "evidence of absence".

KHAC PHUC: bao cao KHOANG TIN CAY cho dMAE% = MAE_model/MAE_naive - 1, va tu do phat
bieu dang: "ta LOAI TRU duoc cai thien lon hon X% o h=1, nhung KHONG loai tru duoc
cai thien toi Y% o h=63". Manh va trung thuc hon nhieu so voi "p = 0.62".

PHUONG PHAP: stationary bootstrap (Politis-Romano) resample THEO NGAY tren cung mau
chung (giong MCS/SPA), tinh lai MAE cua model va cua Naive tren tung mau bootstrap ->
phan phoi cua dMAE% -> CI percentile. Dung CUNG bo may bootstrap voi cw_spa_tests.py
nen ket qua nhat quan voi cac bang khac.

DIEN GIAI CI:
  CI = [lo, hi] tinh bang %. lo < 0 nghia la du lieu con phu hop voi viec model TOT HON
  Naive toi |lo|%. Vay ta "loai tru duoc cai thien lon hon |lo|%".
  Neu hi < 0 -> model TOT HON co y nghia. Neu lo > 0 -> model TE HON co y nghia.

TOST (mot phia): H0: cai thien >= margin (%) ; bac bo H0 => loai tru duoc muc cai thien do.
  p_TOST = ty le mau bootstrap co dMAE% <= -margin.

CHAY:
  python scripts/analysis/dmae_ci_tost.py --preds results/preds --h 1 5 21 63 --loss mae
  python scripts/analysis/dmae_ci_tost.py --h 1 5 --loss mse --margins 5 10 25
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def load_preds(preds_dir, h):
    """Doc *__h<h>.csv, can chinh theo Ngay giao nhau. Tra ve (DataFrame pred, Series y)."""
    files = sorted(glob.glob(os.path.join(preds_dir, f'*__h{h}.csv')))
    if not files:
        raise SystemExit(f'Khong tim thay *__h{h}.csv trong {preds_dir}')
    series, ys = {}, {}
    for f in files:
        name = os.path.basename(f).split('__h')[0]
        d = pd.read_csv(f)
        d['Ngay'] = pd.to_datetime(d['Ngay'])
        d = d.sort_values('Ngay')
        series[name] = pd.Series(d['pred'].astype(float).values, index=d['Ngay'].values)
        ys[name] = pd.Series(d['y_true'].astype(float).values, index=d['Ngay'].values)
    preds = pd.DataFrame(series)
    ytrue = pd.DataFrame(ys).mean(axis=1)
    both = preds.join(ytrue.rename('__y__'), how='inner').dropna()
    y = both.pop('__y__')
    return both.sort_index(), y.sort_index()


def sb_idx(T, B, block, rng):
    """Politis-Romano stationary bootstrap: mang chi so (B, T)."""
    p = 1.0 / max(block, 1)
    idx = np.empty((B, T), dtype=np.int64)
    for b in range(B):
        cur = rng.integers(0, T)
        for t in range(T):
            if t == 0 or rng.random() < p:
                cur = rng.integers(0, T)
            else:
                cur = (cur + 1) % T
            idx[b, t] = cur
    return idx


def loss_vec(err, kind):
    err = np.asarray(err, float)
    return err ** 2 if kind == 'mse' else np.abs(err)


def main():
    ap = argparse.ArgumentParser()
    _sfx = "" if os.environ.get("COFPRED_STEP", "5") == "5" else "_s" + os.environ["COFPRED_STEP"]
    ap.add_argument('--preds', default='results/preds' + _sfx)
    ap.add_argument('--h', type=int, nargs='+', default=[1, 5, 21, 63])
    ap.add_argument('--loss', choices=['mae', 'mse'], default='mae')
    ap.add_argument('--benchmark', default='Naive')
    ap.add_argument('--out', default='results/robustness' + _sfx)
    ap.add_argument('--B', type=int, default=3000)
    ap.add_argument('--block', type=int, default=10)
    ap.add_argument('--alpha', type=float, default=0.10, help='CI muc 1-alpha (mac dinh 90%)')
    ap.add_argument('--margins', type=float, nargs='+', default=[5, 10, 25],
                    help='cac muc cai thien (%%) de kiem dinh TOST')
    ap.add_argument('--seed', type=int, default=1234)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    for h in a.h:
        df, y = load_preds(a.preds, h)
        names = list(df.columns)
        if a.benchmark not in names:
            print(f'[h={h}] thieu benchmark {a.benchmark}; bo qua')
            continue
        yv = y.values
        T = len(yv)
        rng = np.random.default_rng(a.seed)
        idx = sb_idx(T, a.B, a.block, rng)

        Lb = loss_vec(yv - df[a.benchmark].values, a.loss)      # loss benchmark
        Lb_boot = Lb[idx].mean(axis=1)                           # (B,)

        rows = []
        for m in names:
            if m == a.benchmark:
                continue
            Lm = loss_vec(yv - df[m].values, a.loss)
            Lm_boot = Lm[idx].mean(axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                d_boot = 100.0 * (Lm_boot / Lb_boot - 1.0)       # dLoss% tren tung mau
            d_boot = d_boot[np.isfinite(d_boot)]
            point = 100.0 * (Lm.mean() / Lb.mean() - 1.0)
            lo = float(np.percentile(d_boot, 100 * a.alpha / 2))
            hi = float(np.percentile(d_boot, 100 * (1 - a.alpha / 2)))
            rec = dict(model=m, n=T,
                       dLoss_pct=round(point, 2),
                       CI_lo=round(lo, 2), CI_hi=round(hi, 2),
                       rule_out_improvement_gt_pct=round(-lo, 2) if lo < 0 else 0.0,
                       verdict=('better' if hi < 0 else ('worse' if lo > 0 else 'indistinguishable')))
            for mg in a.margins:
                rec[f'p_TOST_{int(mg)}pct'] = round(float(np.mean(d_boot <= -mg)), 4)
            rows.append(rec)

        out = pd.DataFrame(rows).sort_values('dLoss_pct').reset_index(drop=True)
        fp = os.path.join(a.out, f'dmae_ci_h{h}_{a.loss}.csv')
        out.to_csv(fp, index=False)
        print(f'\n=== dLoss% vs {a.benchmark} | h={h} loss={a.loss} | T={T} | '
              f'CI {100*(1-a.alpha):.0f}% (stationary bootstrap B={a.B}, block={a.block}) ===')
        print(out.to_string(index=False))
        best = out.iloc[0]
        print(f"-> Model tot nhat ({best['model']}): dLoss%={best['dLoss_pct']}, "
              f"CI=[{best['CI_lo']}, {best['CI_hi']}] "
              f"=> loai tru duoc cai thien lon hon {best['rule_out_improvement_gt_pct']}%")
        print(f'-> luu: {fp}')


if __name__ == '__main__':
    main()
