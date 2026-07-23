# -*- coding: utf-8 -*-
"""
verify_grid.py -- Kiem tra dieu kien tien quyet cua Appendix B cho MOT thu muc preds:
moi model phai duoc cham diem tren CUNG mot luoi ngay (test-point set trung khit) o moi horizon.
Chay SAU khi sinh preds (STEP=5 hoac STEP=1) de bao dam KHONG bi grid-misalignment.

Vi du:
  python scripts/analysis/verify_grid.py --preds results/preds_s1 --h 1 5
  python scripts/analysis/verify_grid.py --preds results/preds           # STEP=5 hien tai
"""
import argparse, glob, os, re
import pandas as pd


def load_dates(fp):
    d = pd.read_csv(fp, usecols=["Ngay"])
    return set(pd.to_datetime(d["Ngay"]).dt.normalize())


def main():
    ap = argparse.ArgumentParser()
    _sfx = "" if os.environ.get("COFPRED_STEP", "5") == "5" else "_s" + os.environ["COFPRED_STEP"]
    ap.add_argument("--preds", default="results/preds" + _sfx)
    ap.add_argument("--h", type=int, nargs="+", default=[1, 5, 21, 63])
    a = ap.parse_args()

    ok_all = True
    for h in a.h:
        files = sorted(glob.glob(os.path.join(a.preds, f"*__h{h}.csv")))
        if not files:
            print(f"[h={h}] KHONG co file preds nao trong {a.preds}")
            ok_all = False
            continue
        sets = {os.path.basename(f).split("__")[0]: load_dates(f) for f in files}
        common = set.intersection(*sets.values())
        union = set.union(*sets.values())
        coincide = (common == union)
        sizes = sorted({len(s) for s in sets.values()})
        print(f"[h={h}] {len(files):2d} model | "
              f"|common|={len(common)} |union|={len(union)} | "
              f"{'TRUNG KHIT' if coincide else 'LECH LUOI'} | sizes={sizes}")
        if not coincide:
            ok_all = False
            for name, s in sets.items():
                extra = len(s - common)
                if extra:
                    print(f"        - {name}: +{extra} ngay ngoai common ({len(s)} diem)")
    print("\n=> " + ("MOI HORIZON TRUNG KHIT (dat dieu kien Appendix B)."
                     if ok_all else "CO HORIZON LECH LUOI -- can ra soat truoc khi chay MCS/DM."))
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
