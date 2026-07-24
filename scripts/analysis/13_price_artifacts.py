# -*- coding: utf-8 -*-
"""
13_price_artifacts.py -- flag days where the DOMESTIC survey price moves for
reasons that look like price-compilation rather than the market.

Why this exists.  The domestic series is a published survey price, not a traded
quote.  Two failure modes of such a series leave a visible signature:

  (A) STALE-THEN-CATCH-UP.  The survey repeats the previous value for k days
      while the world price moves, then closes the gap in a single step.
  (B) SPIKE-AND-REVERSE.  A single observation jumps and is undone the next day,
      with no matching move in the world price.

Both inflate the tails of the return distribution without carrying information a
forecaster could have used.  This matters because at h=1 the loss distribution is
extremely concentrated: a handful of days carry half the total absolute error.

The rule below is stated in terms of the MECHANISM, not the forecast error, so
that flagging cannot be accused of selecting on the outcome:

  a day t is flagged if  |r_dom(t)| > MOVE_MIN  AND  |r_lon(t)| < LON_MAX
  and additionally either
      (A) the price was unchanged on at least MIN_FLAT of the preceding days, or
      (B) the following day reverses at least REV_FRAC of the move.

Outputs results/statistical/price_artifacts.csv (one row per flagged day) and a
plain date list results/statistical/price_artifacts_dates.txt for downstream use.

Run:  python scripts/analysis/13_price_artifacts.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _config import TARGET, F18, align_frame, load_master

MOVE_MIN = 0.10      # domestic daily |log-return| that counts as extreme
LON_MAX = 0.05       # world price move below which the domestic move is unexplained
MIN_FLAT = 2         # preceding unchanged days that count as a stale stretch
REV_FRAC = 0.60      # share of the move undone next day that counts as a reversal

os.makedirs("results/statistical", exist_ok=True)


def main():
    df = load_master()
    d, _ = align_frame(df, F18)
    d = d.reset_index(drop=True)
    price = d[TARGET].values.astype(float)
    lon = d["london_vnd_kg_lag1"].values.astype(float)
    dates = pd.to_datetime(d["Ngay"]).dt.date.values

    r = np.diff(np.log(price))                 # r[i] is the move INTO day i+1
    rl = np.diff(np.log(lon))
    flat = np.diff(price) == 0

    rows = []
    for i in range(len(r)):
        if abs(r[i]) <= MOVE_MIN:
            continue
        if np.isfinite(rl[i]) and abs(rl[i]) >= LON_MAX:
            continue                            # the world price moved too: real news
        # (A) how many of the immediately preceding days were unchanged?
        k = 0
        j = i - 1
        while j >= 0 and flat[j]:
            k += 1
            j -= 1
        # (B) does the next day undo the move?
        rev = (i + 1 < len(r)) and (np.sign(r[i + 1]) != np.sign(r[i])) and \
              (abs(r[i + 1]) >= REV_FRAC * abs(r[i]))
        if k < MIN_FLAT and not rev:
            continue
        kinds = []
        if k >= MIN_FLAT:
            kinds.append(f"stale{k}")
        if rev:
            kinds.append("reversed")
        rows.append(dict(date=dates[i + 1], r_domestic=round(float(r[i]), 4),
                         r_london=(None if not np.isfinite(rl[i]) else round(float(rl[i]), 4)),
                         flat_days_before=k, reversed_next_day=bool(rev),
                         pattern="+".join(kinds),
                         price_prev=price[i], price=price[i + 1]))

    out = pd.DataFrame(rows)
    fp = "results/statistical/price_artifacts.csv"
    out.to_csv(fp, index=False)
    with open("results/statistical/price_artifacts_dates.txt", "w", encoding="utf-8") as f:
        for x in out["date"]:
            f.write(str(x) + "\n")

    n_ext = int((np.abs(r) > MOVE_MIN).sum())
    print(f"[rule] |r_dom|>{MOVE_MIN}, |r_lon|<{LON_MAX}, and "
          f"(>={MIN_FLAT} flat days before OR >={REV_FRAC:.0%} reversed next day)")
    print(f"extreme domestic days (|r|>{MOVE_MIN:.0%}): {n_ext}")
    print(f"of which flagged as compilation artifacts: {len(out)}")
    print(out.to_string(index=False))
    print(f"\n[done] -> {fp}")


if __name__ == "__main__":
    main()
