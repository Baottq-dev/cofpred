#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dl_ensemble.py  --  Chay mot model neuralforecast qua NHIEU SEED roi TRUNG BINH du bao.

LY DO (referee point): LSTM/GRU noi tieng nhay seed. Ket luan "DL trained-from-scratch
thua random walk" dua tren MOT draw duy nhat la diem de bi danh nhat. Chay 5 seed va
lay TRUNG BINH DU BAO (ensemble) la chuan thuc hanh, dong thoi cho phep bao cao do
on dinh giua cac seed.

QUY UOC LUU FILE (quan trong):
  - results/preds/<TAG>__h<h>.csv         : CHI ban ENSEMBLE (trung binh cac seed).
      Day la file MCS/SPA/CW doc qua glob '*__h<h>.csv'.
  - results/preds_seeds/<TAG>__h<h>__seed<s>.csv : du bao RAW tung seed.
      DE NGOAI results/preds/ vi neu de trong do, glob se coi moi seed la MOT MODEL
      rieng -> bang MCS co model "ma". Tuyet doi khong doi cho.

Ham cung cap:
  run_seed_ensemble(...) -> dict ket qua + ghi file + append dong on dinh seed.
"""
import os
import time
import numpy as np
import pandas as pd

from export_preds import save_preds

SEEDS_DEFAULT = [1, 2, 3, 4, 5]


def _cross_validate(nf, long_df, n_windows, step, refit_every, tag):
    """Goi cross_validation, fallback neu refit khong duoc ho tro."""
    if refit_every and refit_every > 0:
        try:
            return nf.cross_validation(df=long_df, n_windows=n_windows,
                                       step_size=step, refit=refit_every,
                                       verbose=False)
        except Exception as e:
            print(f"    [warn] {tag} refit loi ({type(e).__name__}); fit 1 lan.", flush=True)
    return nf.cross_validation(df=long_df, n_windows=n_windows,
                               step_size=step, verbose=False)


def run_seed_ensemble(Cls, tag, h, long_df, n_windows, step, seeds,
                      refit_every, accelerator, devices, extra_kw,
                      serie, date_values, preds_dir, seed_dir,
                      stability_rows, max_steps=500, resume=True):
    """
    Chay `Cls` qua tung seed trong `seeds`, can chinh theo cutoff, trung binh du bao.

    Tra ve dict(yt, yp, yn, cutoffs) cua ban ENSEMBLE, hoac None neu that bai.
    Ghi:
      - preds_dir/<tag>__h<h>.csv                (ensemble, KEM cot anchor)
      - seed_dir/<tag>__h<h>__seed<s>.csv        (tung seed)
      - append 1 dong vao `stability_rows`       (bang on dinh seed)
    """
    from neuralforecast import NeuralForecast

    os.makedirs(seed_dir, exist_ok=True)
    per_seed = {}
    y_ref = None
    for s in seeds:
        fp_seed = os.path.join(seed_dir, f"{tag}__h{h}__seed{s}.csv")

        # --- RESUME: neu seed nay da chay xong tu lan truoc thi dung lai, khong train lai.
        #     (job 6-12h rat de bi ngat; khong co resume thi mat trang cong da lam) ---
        if resume and os.path.exists(fp_seed):
            try:
                d = pd.read_csv(fp_seed)
                if "cutoff" in d.columns and len(d):
                    ci = d["cutoff"].values.astype(int)
                    per_seed[s] = pd.Series(d["pred"].values.astype(float), index=ci)
                    if y_ref is None:
                        y_ref = pd.Series(d["y_true"].values.astype(float), index=ci)
                    print(f"    seed={s}: RESUME tu file co san ({len(d)} diem)", flush=True)
                    continue
            except Exception as e:
                print(f"    seed={s}: file cu khong doc duoc ({type(e).__name__}); train lai.", flush=True)

        t0 = time.time()
        mdl = Cls(h=h, input_size=max(2 * h, 30), max_steps=max_steps,
                  scaler_type="robust", accelerator=accelerator, devices=devices,
                  enable_progress_bar=False, enable_model_summary=False,
                  random_seed=s, **extra_kw)
        nf = NeuralForecast(models=[mdl], freq=1)
        cv = _cross_validate(nf, long_df, n_windows, step, refit_every, tag)
        cv_h = (cv.sort_values("ds").groupby("cutoff", sort=False)
                  .tail(1).reset_index(drop=True))
        if tag not in cv_h.columns:
            print(f"    [!] khong thay cot {tag} (seed={s}); bo qua model nay.", flush=True)
            return None
        m = cv_h[tag].notna() & cv_h["y"].notna()
        cut = cv_h.loc[m, "cutoff"].values.astype(int)
        pv = cv_h.loc[m, tag].values.astype(float)
        yv = cv_h.loc[m, "y"].values.astype(float)
        per_seed[s] = pd.Series(pv, index=cut)
        if y_ref is None:
            y_ref = pd.Series(yv, index=cut)

        # --- GHI NGAY sau khi seed xong (kem cot cutoff de resume duoc) ---
        pd.DataFrame({
            "cutoff": cut,
            "Ngay": pd.to_datetime(np.asarray(date_values)[cut + h]),
            "y_true": yv,
            "pred": pv,
            "anchor": np.asarray([float(serie[int(c)]) for c in cut]),
        }).to_csv(fp_seed, index=False)
        print(f"    seed={s}: {time.time() - t0:.1f}s -> {os.path.basename(fp_seed)}", flush=True)

    # --- can chinh cac seed tren tap cutoff CHUNG (thuong la trung nhau hoan toan) ---
    common = None
    for sr in per_seed.values():
        common = sr.index if common is None else common.intersection(sr.index)
    common = np.sort(np.asarray(common))
    P = pd.DataFrame({s: per_seed[s].reindex(common) for s in seeds})  # (T, n_seed)

    yt = y_ref.reindex(common).values.astype(float)
    yn = np.asarray([float(serie[int(c)]) for c in common])   # anchor = gia tai cutoff
    Pv = P.values.astype(float)                               # (T, n_seed), cot theo thu tu `seeds`
    ok = np.isfinite(yt) & np.isfinite(yn) & np.isfinite(Pv).all(axis=1)
    common, Pv, yt, yn = common[ok], Pv[ok], yt[ok], yn[ok]

    yp_ens = Pv.mean(axis=1)                                  # ENSEMBLE = trung binh du bao
    pointwise_sd = Pv.std(axis=1, ddof=0)

    dts = pd.to_datetime(np.asarray(date_values)[common + h])  # diem du bao = cutoff + h

    # --- ghi ENSEMBLE vao results/preds/ (kem anchor -> DA & ty so |dy| tinh duoc) ---
    save_preds(tag, h, dts, yt, yp_ens, anchor=yn, outdir=preds_dir)

    # (file tung seed da duoc ghi NGAY sau khi seed do chay xong, o vong lap tren,
    #  vao seed_dir - NAM NGOAI preds_dir de glob cua MCS khong quet trung.)

    # --- bang on dinh giua cac seed (tra loi truc tiep referee point) ---
    mae_seed = {s: float(np.mean(np.abs(yt - Pv[:, i]))) for i, s in enumerate(seeds)}
    mae_ens = float(np.mean(np.abs(yt - yp_ens)))
    mae_naive = float(np.mean(np.abs(yt - yn)))
    row = dict(model=tag, h=h, n=int(len(yt)), n_seeds=len(seeds),
               MAE_ensemble=round(mae_ens, 1),
               MAE_seed_mean=round(float(np.mean(list(mae_seed.values()))), 1),
               MAE_seed_sd=round(float(np.std(list(mae_seed.values()), ddof=1)), 1)
               if len(seeds) > 1 else 0.0,
               MAE_seed_min=round(float(np.min(list(mae_seed.values()))), 1),
               MAE_seed_max=round(float(np.max(list(mae_seed.values()))), 1),
               MAE_naive=round(mae_naive, 1),
               dMAE_pct_ensemble=round(100 * (mae_ens / mae_naive - 1), 2) if mae_naive > 0 else None,
               pointwise_sd_mean=round(float(np.mean(pointwise_sd)), 1))
    for s in seeds:
        row[f"MAE_seed{s}"] = round(mae_seed[s], 1)
    stability_rows.append(row)

    print(f"  {tag:8s} h={h:2d}: MAE_ens={mae_ens:9.1f}  Naive={mae_naive:9.1f}  "
          f"seed range=[{row['MAE_seed_min']:.0f}, {row['MAE_seed_max']:.0f}]  "
          f"sd={row['MAE_seed_sd']:.1f}  n={len(yt)}", flush=True)

    return dict(yt=yt, yp=yp_ens, yn=yn, cutoffs=common)
