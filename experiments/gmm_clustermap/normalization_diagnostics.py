# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Why the slide clustering log-transforms the phenotype scores (plot_clustermap.py).

After dropping clusters 1 and 4 and renormalising the four tumour-associated
phenotypes (2, 3, 5, 6), this compares three transforms of each (raw, log10 after
clipping to [1e-3, 1], and log + z-score) by skewness, excess kurtosis and
Shapiro-W. At n = 189 a normality p-value rejects almost everything, so the
statistics are read comparatively (which transform is closest to symmetric).

Input:   ../gmm_responsibility/results/per_slide_stats.csv
Outputs (results/): dist_histograms.pdf, dist_qqplots.pdf, normality_stats.csv

Run:  python normalization_diagnostics.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE    = os.path.dirname(os.path.abspath(__file__))
IN_CSV  = os.path.join(HERE, "..", "gmm_responsibility", "results", "per_slide_stats.csv")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

# Dropped: C4 (artefact) and C1 (paucicellular tissue of varied composition).
KEEP = ["mean_c2", "mean_c3", "mean_c5", "mean_c6"]
LABELS = {"mean_c2": "C2", "mean_c3": "C3", "mean_c5": "C5", "mean_c6": "C6"}
LOG_FLOOR, LOG_CEIL = 1e-3, 1.0                    # present/absent detection floor

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "axes.linewidth": 0.7,
})


def transforms(X):
    """X: (n, 4) renormalised compositional matrix. Return dict name->matrix."""
    Xlog = np.log10(np.clip(X, LOG_FLOOR, LOG_CEIL))
    Xlz = (Xlog - Xlog.mean(0)) / Xlog.std(0, ddof=0)
    return {"raw": X, "log": Xlog, "log+z": Xlz}


def main():
    df = pd.read_csv(IN_CSV)
    X = df[KEEP].values.astype(float)
    X = X / X.sum(1, keepdims=True)                # renormalise the 4 to sum to 1
    tx = transforms(X)
    order = ["raw", "log", "log+z"]

    # ── normality stats ───────────────────────────────────────────────────────
    rows = []
    for tname in order:
        M = tx[tname]
        for j, f in enumerate(KEEP):
            v = M[:, j]
            rows.append({"transform": tname, "feature": LABELS[f],
                         "skewness": round(float(stats.skew(v)), 3),
                         "excess_kurtosis": round(float(stats.kurtosis(v)), 3),
                         "shapiro_W": round(float(stats.shapiro(v).statistic), 4)})
    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(os.path.join(OUT_DIR, "normality_stats.csv"), index=False)
    print(stats_df.to_string(index=False))

    # ── histograms grid (rows = transforms, cols = features) ──────────────────
    nT, nF = len(order), len(KEEP)
    fig, ax = plt.subplots(nT, nF, figsize=(2.2 * nF, 2.0 * nT))
    for i, tname in enumerate(order):
        for j, f in enumerate(KEEP):
            a = ax[i, j]
            v = tx[tname][:, j]
            a.hist(v, bins=30, color="#4F74C8", alpha=0.85, edgecolor="white", linewidth=0.3)
            sk = stats.skew(v); W = stats.shapiro(v).statistic
            a.set_title(f"{LABELS[f]} | {tname}\nskew={sk:.2f}  W={W:.2f}", fontsize=7)
            a.tick_params(labelsize=6)
            if j == 0:
                a.set_ylabel(tname, fontsize=9)
    fig.suptitle("Per-feature distributions by transform (4 tumour phenotypes; C1+C4 dropped)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(os.path.join(OUT_DIR, "dist_histograms.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  saved dist_histograms.pdf")

    # ── Q-Q grid ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(nT, nF, figsize=(2.2 * nF, 2.0 * nT))
    for i, tname in enumerate(order):
        for j, f in enumerate(KEEP):
            a = ax[i, j]
            stats.probplot(tx[tname][:, j], dist="norm", plot=a)
            a.get_lines()[0].set(marker="o", markersize=2.0, markerfacecolor="#4F74C8",
                                 markeredgecolor="none", alpha=0.7)
            a.get_lines()[1].set(color="#D94F3D", linewidth=1.0)
            a.set_title(f"{LABELS[f]} | {tname}", fontsize=7)
            a.set_xlabel(""); a.set_ylabel(tname if j == 0 else "", fontsize=9)
            a.tick_params(labelsize=6)
    fig.suptitle("Normal Q-Q plots by transform (straight diagonal = normal)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(os.path.join(OUT_DIR, "dist_qqplots.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  saved dist_qqplots.pdf")


if __name__ == "__main__":
    main()
