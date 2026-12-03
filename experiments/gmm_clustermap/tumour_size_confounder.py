# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Is the necrosis -> MYCN association (clusters 2 and 6) explained by tumour size?

Tumour size is not recorded, so the number of tissue tiles per slide (the tissue
area on the section) is used as a proxy. The script tests size vs MYCN, size vs
necrosis, and the necrosis -> MYCN odds ratio with and without size adjustment.

Inputs:
    ../gmm_responsibility/results/per_slide_stats.csv
    results/slide_cluster_assignments.csv           (from plot_clustermap.py)
    $PHENOTRACE_ROOT/data/wsi_embeddings/resnet50_feats/h5_files/<slide>.h5
        tile coordinates; n_tiles = coords.shape[0]
Outputs (results/): tumour_size_confounder.csv, tumour_size_confounder.pdf

Run:  python tumour_size_confounder.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import h5py
import statsmodels.api as sm
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

HERE    = os.path.dirname(os.path.abspath(__file__))
IN_CSV  = os.path.join(HERE, "..", "gmm_responsibility", "results", "per_slide_stats.csv")
ASN_CSV = os.path.join(HERE, "results", "slide_cluster_assignments.csv")
H5_DIR  = os.path.join(os.environ.get("PHENOTRACE_ROOT", "/path/to/project"),
                       "data", "wsi_embeddings", "resnet50_feats", "h5_files")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

C_NON, C_AMP = "#4F74C8", "#D94F3D"
FLOOR = 1e-3
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.size": 9, "axes.linewidth": 0.8,
})


def n_tiles(slide):
    p = os.path.join(H5_DIR, slide + ".h5")
    if not os.path.exists(p):
        return np.nan
    with h5py.File(p, "r") as h:
        return int(h["coords"].shape[0])


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


def logit_or(y, cols, names):
    """Logistic regression on z-scored predictors; return per-term OR (95% CI, p)."""
    X = sm.add_constant(np.column_stack([z(c) for c in cols]))
    m = sm.Logit(y, X).fit(disp=0)
    out = {}
    for j, nm in enumerate(names, start=1):
        ci = np.exp(m.conf_int()[j])
        out[nm] = (float(np.exp(m.params[j])), float(ci[0]), float(ci[1]), float(m.pvalues[j]))
    return out


def main():
    df = pd.read_csv(IN_CSV)
    df["n_tiles"] = df["slide"].apply(n_tiles)
    miss = int(df["n_tiles"].isna().sum())
    df = df.dropna(subset=["n_tiles"]).reset_index(drop=True)
    print(f"n_tiles matched for {len(df)} slides ({miss} missing h5)")
    asn = pd.read_csv(ASN_CSV)[["slide", "k2"]]
    df = df.merge(asn, on="slide", how="left")

    y = df["label"].values.astype(int)
    lt = np.log10(df["n_tiles"].values)
    # C2/C6 as the renormalised 4-feature subcomposition used in the clustermap
    sub = df[["mean_c2", "mean_c3", "mean_c5", "mean_c6"]].values
    sub = sub / sub.sum(1, keepdims=True)
    C2, C6 = sub[:, 0], sub[:, 3]
    logC6 = np.log10(np.clip(C6, FLOOR, 1))
    logC2C6 = np.log10(np.clip(C2 + C6, FLOOR, 1))

    rows = []
    # (1) size vs MYCN
    amp, non = df.n_tiles[y == 1], df.n_tiles[y == 0]
    p_mw = mannwhitneyu(amp, non).pvalue
    rows.append({"test": "size_vs_MYCN", "detail": "median n_tiles amp vs non",
                 "value": f"{amp.median():.0f} vs {non.median():.0f}",
                 "stat": f"MannWhitney p={p_mw:.3f}; AUC={roc_auc_score(y, lt):.3f}"})
    # (2) size vs necrosis (C2 haemorrhagic, C6 acellular)
    for nm, x in [("C2_haemorrhagic_necrosis", C2), ("C6_acellular_necrosis", C6), ("C2+C6", C2 + C6)]:
        r, pp = spearmanr(df.n_tiles, x)
        rows.append({"test": "size_vs_phenotype", "detail": f"Spearman(n_tiles, {nm})",
                     "value": f"r={r:+.3f}", "stat": f"p={pp:.2g}"})
    # (3) logistic adjustment
    models = {
        "logC6": logit_or(y, [logC6], ["logC6"]),
        "log_tiles": logit_or(y, [lt], ["log_tiles"]),
        "logC6+log_tiles": logit_or(y, [logC6, lt], ["logC6", "log_tiles"]),
        "log(C2+C6)+log_tiles": logit_or(y, [logC2C6, lt], ["log(C2+C6)", "log_tiles"]),
    }
    for model, terms in models.items():
        for term, (orr, lo, hi, pv) in terms.items():
            rows.append({"test": "logistic_MYCN", "detail": f"[{model}] {term}",
                         "value": f"OR={orr:.2f}", "stat": f"95%CI {lo:.2f}-{hi:.2f}, p={pv:.3f}"})
    # (4) cluster A size
    for k, g in df.groupby("k2"):
        rows.append({"test": "clusterA_size", "detail": f"k2 cluster {int(k)} (amp={ (g.label==1).mean():.2f})",
                     "value": f"median n_tiles={g.n_tiles.median():.0f}", "stat": f"n={len(g)}"})
    p_clu = mannwhitneyu(df.n_tiles[df.k2 == 1], df.n_tiles[df.k2 == 2]).pvalue
    rows.append({"test": "clusterA_size", "detail": "clusterA vs rest", "value": "",
                 "stat": f"MannWhitney p={p_clu:.3f}"})
    # robustness: is the size proxy itself driven by sample type (biopsy vs resection)?
    st = df.slide.str.split(".").str[-1].str.replace("curent", "current", regex=False)
    pr, re = df.n_tiles[st == "primary diagnosis"], df.n_tiles[st == "current relapse"]
    rows.append({"test": "size_vs_sampletype", "detail": "median n_tiles primary vs relapse",
                 "value": f"{pr.median():.0f} vs {re.median():.0f}",
                 "stat": f"MannWhitney p={mannwhitneyu(pr, re).pvalue:.3f}"})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "tumour_size_confounder.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))

    # ── figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    # (a) size by MYCN — strip + median
    for lab, c, xpos in [(0, C_NON, 0), (1, C_AMP, 1)]:
        v = lt[y == lab]
        ax[0].scatter(np.random.default_rng(lab).normal(xpos, 0.06, len(v)), v,
                      s=10, color=c, alpha=0.55, linewidths=0)
        ax[0].hlines(np.median(v), xpos - 0.2, xpos + 0.2, color="black", lw=1.5)
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["non-amp", "MYCN-amp"])
    ax[0].set_ylabel("log10(n_tiles)  [tumour-size proxy]")
    ax[0].set_title(f"size vs MYCN — n.s. (p={p_mw:.2f})", fontsize=9)
    # (b) size vs necrosis (C2+C6), coloured by MYCN
    ax[1].scatter(lt, (C2 + C6) * 100, s=12, c=[C_AMP if v else C_NON for v in y],
                  alpha=0.6, linewidths=0)
    r, _ = spearmanr(df.n_tiles, C2 + C6)
    ax[1].set_xlabel("log10(n_tiles)"); ax[1].set_ylabel("haemorrhagic + acellular necrosis  (C2+C6, %)")
    ax[1].set_title(f"size -> necrosis (Spearman r={r:.2f})", fontsize=9)
    # (c) forest plot of MYCN odds ratios
    terms = [("logC6 (alone)", models["logC6"]["logC6"]),
             ("logC6 (+ size adj.)", models["logC6+log_tiles"]["logC6"]),
             ("log_tiles (alone)", models["log_tiles"]["log_tiles"]),
             ("log_tiles (+ C6 adj.)", models["logC6+log_tiles"]["log_tiles"])]
    yy = np.arange(len(terms))[::-1]
    for yi, (_, (orr, lo, hi, _)) in zip(yy, terms):
        ax[2].plot([lo, hi], [yi, yi], color="black", lw=1.2)
        ax[2].scatter([orr], [yi], s=30, color="#333333", zorder=5)
    ax[2].axvline(1.0, color="grey", ls="--", lw=0.8)
    ax[2].set_yticks(yy); ax[2].set_yticklabels([t[0] for t in terms], fontsize=8)
    ax[2].set_xscale("log"); ax[2].set_xlabel("MYCN odds ratio (per SD, 95% CI)")
    ax[2].set_title("necrosis OR is unchanged by size adjustment", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "tumour_size_confounder.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  saved tumour_size_confounder.{csv,pdf}")


if __name__ == "__main__":
    main()
