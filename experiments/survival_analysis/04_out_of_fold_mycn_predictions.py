# PhenoTrace — Pheno-MYCN survival analysis.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Out-of-split MYCN predictions for the survival analyses (05 and 07).

Each of the ten stratified hold-out splits (171 training / 9 validation / 9 test
slides) has its own trained Pheno-MYCN checkpoint; this runs each on that split's
test slides, giving one prediction per (slide, split). A slide can be held out by
several splits and 110 slides by none, so 05 and 07 average to one prediction per
held-out slide (79 slides). Inference only, on the CPU. Each split's AUC is checked
against its saved result.csv.

Needs the ten per-split checkpoints as plug_and_play/weights/pheno_mycn_k6_fold{0..9}.ckpt;
only split 9 is distributed with the repository.

Inputs ($PHENOTRACE_ROOT): data/cv_splits/neuroblastoma/fold{0..9}.csv,
    data/wsi_embeddings/uni_feats/pt_files/<slide>.pt,
    intermediate_outputs/training_checkpoints/pheno_mycn_gmm_k6/fold*/result.csv
Output (results/): oof_mycn_predictions.csv (slide, fold, true_label, mycn_prob, pred_label)
"""
import os
import sys
import glob

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

ROOT = os.environ.get("PHENOTRACE_ROOT", "/path/to/project")
# Resolve the repository root from this file, so the clone can be named anything.
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
from phenotrace.inference import PhenoTracePredictor   # noqa: E402

BASE     = ROOT
WEIGHTS  = os.path.join(REPO, "plug_and_play", "weights")   # per-split k6 checkpoints
CKPT_DIR = os.path.join(BASE, "intermediate_outputs/training_checkpoints/pheno_mycn_gmm_k6")  # for result.csv validation
CV_DIR   = os.path.join(BASE, "data/cv_splits/neuroblastoma")
FEAT_DIR = os.path.join(BASE, "data/wsi_embeddings/uni_feats/pt_files")
OUT      = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)

DEVICE  = "cpu"
N_FOLDS = int(os.environ.get("PHENO_OOF_NFOLDS", "10"))   # smoke-test override

rows, fold_auc = [], {}
for k in range(N_FOLDS):
    cv = pd.read_csv(os.path.join(CV_DIR, f"fold{k}.csv"))
    test = cv[["test", "test_label"]].dropna(subset=["test"])
    ckpt = os.path.join(WEIGHTS, f"pheno_mycn_k6_fold{k}.ckpt")
    assert os.path.exists(ckpt), f"fold{k}: checkpoint not found at {ckpt}"
    pred = PhenoTracePredictor.from_pretrained(ckpt_path=ckpt, device=DEVICE)

    probs, labels = [], []
    for _, r in test.iterrows():
        slide = r["test"]
        lab = int(r["test_label"])
        fpath = os.path.join(FEAT_DIR, slide + ".pt")
        if not os.path.exists(fpath):
            print(f"  [fold{k}] MISSING embedding: {slide}")
            continue
        feats = torch.load(fpath, map_location="cpu", weights_only=False)
        out = pred.predict(feats)
        rows.append(dict(slide=slide, fold=k, true_label=lab,
                         mycn_prob=out["mycn_probability"], pred_label=out["predicted_label"]))
        probs.append(out["mycn_probability"]); labels.append(lab)
    if len(set(labels)) > 1:
        fold_auc[k] = roc_auc_score(labels, probs)
    print(f"fold{k}: n_test={len(probs)}  AUC={fold_auc.get(k, float('nan')):.4f}", flush=True)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "oof_mycn_predictions.csv"), index=False)
print(f"\nSaved {len(df)} OOF predictions ({df.slide.nunique()} unique slides) -> results/oof_mycn_predictions.csv")
if len(df):
    print(f"overall OOF AUC = {roc_auc_score(df.true_label, df.mycn_prob):.4f}  "
          f"(accuracy = {(df.true_label == df.pred_label).mean():.4f})")

# ---- validation: recomputed per-split AUC vs the saved result.csv test AUC ----
print("\n=== validation: recomputed per-fold test AUC vs saved result.csv ===")
for k in range(N_FOLDS):
    rc = os.path.join(CKPT_DIR, f"fold{k}", "result.csv")
    saved = float(pd.read_csv(rc).iloc[0]["auc"]) if os.path.exists(rc) else float("nan")
    print(f"fold{k}: recomputed={fold_auc.get(k, float('nan')):.4f}  saved={saved:.4f}")
