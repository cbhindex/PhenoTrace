# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Olga Fourkioti  (https://github.com/olgarithmics)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Per-slide phenotype scores of the split-9 Pheno-MYCN model, summarised by MYCN
status for the training, validation and test slides.

Supports: the supplementary cluster-statistics table (mean score, t-test and
dominant-tile fraction per cluster); per_slide_stats.csv is also the input to
gmm_clustermap/ and survival_analysis/03, 05 and 06.

Inputs ($PHENOTRACE_ROOT):
    results/slide_inference/fold_9/pt_outputs/<slide>_gmm.pt   per-tile phenotype scores
    data/cv_splits/neuroblastoma/fold9.csv                     split membership and labels
Outputs (results/):
    per_slide_stats.csv               per slide: mean score (mean_cK) and fraction of
                                      tiles with score > 0.5 (dom_cK) for each cluster
    full_stats.csv                    per split and cluster: mean ± SD by MYCN status,
                                      Student t-test, dominant-tile percentage
    mean_responsibility_by_split.csv, mean_responsibility_all.csv, summary.txt

Run:  python compute_responsibilities.py
"""

import os
import torch
import pandas as pd
from scipy import stats

# ── paths ─────────────────────────────────────────────────────────────────────
BASE    = os.environ.get("PHENOTRACE_ROOT", "/path/to/project")
PT_DIR  = os.path.join(BASE, "results/slide_inference/fold_9/pt_outputs")
CV_CSV  = os.path.join(BASE, "data/cv_splits/neuroblastoma/fold9.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)

N_COMPONENTS = 6  # K = 6; Python index 0-5 = phenotypic clusters 1-6

# ── load split membership ─────────────────────────────────────────────────────
df = pd.read_csv(CV_CSV)

# slide_name -> (label, split); the val and test columns are only filled in the
# first rows (one per val/test slide)
slide_info = {}
for _, row in df.iterrows():
    slide_info[row["train"]] = (int(row["train_label"]), "train")
    if pd.notna(row["val"]):
        slide_info[row["val"]]  = (int(row["val_label"]),  "val")
    if pd.notna(row["test"]):
        slide_info[row["test"]] = (int(row["test_label"]), "test")

# ── per-slide mean phenotype scores ───────────────────────────────────────────
records = []
per_slide = []
missing = []

for slide_name, (label, split) in slide_info.items():
    pt_file = os.path.join(PT_DIR, slide_name + "_gmm.pt")
    if not os.path.exists(pt_file):
        missing.append(slide_name)
        continue
    resp = torch.load(pt_file, map_location="cpu", weights_only=False)[0]  # [num_tiles, 6]
    mean_resp = resp.mean(dim=0).tolist()
    rec = {"slide": slide_name, "label": label, "split": split,
           "label_str": "MYCN-amp" if label == 1 else "non-amp",
           "n_tiles": resp.shape[0]}
    ps = {"slide": slide_name, "label": label, "split": split}
    for c in range(N_COMPONENTS):
        rec[f"comp{c+1}"] = mean_resp[c]
        ps[f"mean_c{c+1}"] = mean_resp[c]
        ps[f"dom_c{c+1}"] = (resp[:, c] > 0.5).float().mean().item()
    records.append(rec)
    per_slide.append(ps)

if missing:
    print(f"WARNING: {len(missing)} slides not found in pt_outputs — skipped.")

slide_df = pd.DataFrame(records)
print(f"Loaded {len(slide_df)} slides  "
      f"(MYCN-amp: {(slide_df.label==1).sum()}, non-amp: {(slide_df.label==0).sum()})")

per_slide_df = pd.DataFrame(per_slide)
per_slide_df.to_csv(os.path.join(OUT_DIR, "per_slide_stats.csv"), index=False)

# ── per split and cluster: MYCN-amp vs non-amp (Student t-test) ──────────────
full_rows = []
for split in ["train", "val", "test", "all"]:
    sub = per_slide_df if split == "all" else per_slide_df[per_slide_df.split == split]
    amp, non = sub[sub.label == 1], sub[sub.label == 0]
    for c in range(1, N_COMPONENTS + 1):
        a, n = amp[f"mean_c{c}"], non[f"mean_c{c}"]
        t, p = stats.ttest_ind(a, n, equal_var=True)
        full_rows.append({
            "split": split, "component": c,
            "amp_mean": round(a.mean(), 3), "amp_sd": round(a.std(), 3),
            "nonamp_mean": round(n.mean(), 3), "nonamp_sd": round(n.std(), 3),
            "t": round(t, 3), "p": round(p, 4),
            "dom_amp_pct": round(100 * amp[f"dom_c{c}"].mean(), 1),
            "dom_nonamp_pct": round(100 * non[f"dom_c{c}"].mean(), 1),
            "n_amp": len(a), "n_nonamp": len(n),
        })
pd.DataFrame(full_rows).to_csv(os.path.join(OUT_DIR, "full_stats.csv"), index=False)

# ── helper: stats per group ───────────────────────────────────────────────────
def group_stats(sub_df):
    rows = []
    for label_str, grp in sub_df.groupby("label_str"):
        for c in range(1, N_COMPONENTS + 1):
            vals = grp[f"comp{c}"].values
            m = vals.mean()
            s = vals.std(ddof=1) if len(vals) > 1 else float("nan")
            rows.append({"label": label_str, "component": c,
                         "n_slides": len(vals), "mean": m, "sd": s})
    return pd.DataFrame(rows)

# ── per-split stats ───────────────────────────────────────────────────────────
split_rows = []
for split in ["train", "val", "test"]:
    sub = slide_df[slide_df.split == split]
    stats_df = group_stats(sub)
    stats_df.insert(0, "split", split)
    split_rows.append(stats_df)

split_stats = pd.concat(split_rows, ignore_index=True)
split_stats.to_csv(os.path.join(OUT_DIR, "mean_responsibility_by_split.csv"), index=False)

# ── all-slides stats ──────────────────────────────────────────────────────────
all_stats = group_stats(slide_df)
all_stats.insert(0, "split", "all")
all_stats.to_csv(os.path.join(OUT_DIR, "mean_responsibility_all.csv"), index=False)

# ── summary text ──────────────────────────────────────────────────────────────
lines = []
lines.append("=" * 70)
lines.append("PHENOTYPE SCORES BY MYCN STATUS — split-9 model, all 189 slides")
lines.append("=" * 70)
lines.append("")
lines.append("Mean slide-level phenotype score per cluster per MYCN class")
lines.append("(each value = mean ± SD across slides; n per class shown)")
lines.append("")

for split in ["train", "val", "test", "all"]:
    sub = slide_df if split == "all" else slide_df[slide_df.split == split]
    amp_n    = int((sub.label == 1).sum())
    nonamp_n = int((sub.label == 0).sum())
    lines.append(f"--- {split.upper()} SPLIT  (MYCN-amp n={amp_n}, non-amp n={nonamp_n}) ---")
    lines.append(f"{'Cluster':<12} {'MYCN-amp mean±SD':>20} {'non-amp mean±SD':>20}  {'Difference':>12}")
    lines.append("-" * 68)
    for c in range(1, N_COMPONENTS + 1):
        amp_vals    = sub[sub.label == 1][f"comp{c}"].values
        nonamp_vals = sub[sub.label == 0][f"comp{c}"].values
        amp_m  = amp_vals.mean()
        amp_s  = amp_vals.std(ddof=1) if len(amp_vals) > 1 else float("nan")
        na_m   = nonamp_vals.mean()
        na_s   = nonamp_vals.std(ddof=1) if len(nonamp_vals) > 1 else float("nan")
        diff   = amp_m - na_m
        marker = " <-- dominant tumour cluster" if c in (3, 5) else ""
        lines.append(f"  Cluster {c}:     {amp_m:.3f}±{amp_s:.3f}          {na_m:.3f}±{na_s:.3f}    {diff:+.3f}{marker}")
    lines.append("")

amp_df    = slide_df[slide_df.label == 1]
nonamp_df = slide_df[slide_df.label == 0]

lines.append("=" * 70)
lines.append("DOMINANT TUMOUR CLUSTERS 3 AND 5 (all 189 slides, split-9 model)")
lines.append("=" * 70)
lines.append("")
for c in [3, 5]:
    amp_m  = amp_df[f"comp{c}"].mean()
    amp_s  = amp_df[f"comp{c}"].std(ddof=1)
    na_m   = nonamp_df[f"comp{c}"].mean()
    na_s   = nonamp_df[f"comp{c}"].std(ddof=1)
    lines.append(f"Cluster {c}:")
    lines.append(f"  MYCN-amplified : {amp_m:.3f} ± {amp_s:.3f}  (n={len(amp_df)})")
    lines.append(f"  non-amplified  : {na_m:.3f} ± {na_s:.3f}  (n={len(nonamp_df)})")
    lines.append(f"  difference     : {amp_m - na_m:+.3f}")
    lines.append("")

test_sub = slide_df[slide_df.split == "test"]
test_amp    = test_sub[test_sub.label == 1]
test_nonamp = test_sub[test_sub.label == 0]
lines.append("--- TEST SLIDES ONLY ---")
lines.append("")
for c in [3, 5]:
    amp_m  = test_amp[f"comp{c}"].mean()
    amp_s  = test_amp[f"comp{c}"].std(ddof=1) if len(test_amp) > 1 else float("nan")
    na_m   = test_nonamp[f"comp{c}"].mean()
    na_s   = test_nonamp[f"comp{c}"].std(ddof=1) if len(test_nonamp) > 1 else float("nan")
    lines.append(f"Cluster {c}: MYCN-amp {amp_m:.3f}±{amp_s:.3f} vs non-amp {na_m:.3f}±{na_s:.3f}  "
                 f"(n_amp={len(test_amp)}, n_nonamp={len(test_nonamp)})")
lines.append("")

summary_text = "\n".join(lines)
print(summary_text)

with open(os.path.join(OUT_DIR, "summary.txt"), "w") as f:
    f.write(summary_text)

print("\nOutputs written to results/")
