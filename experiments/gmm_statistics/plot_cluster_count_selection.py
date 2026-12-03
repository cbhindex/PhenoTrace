# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Test-set performance of Pheno-MYCN for each number of phenotypic clusters,
K = 2..9 (the supplementary cluster-count table).

Collects the per-split metrics (accuracy, precision, recall, F1, AUC) of the
K-sweep runs, writes their mean ± SD over the ten hold-out splits, and plots one
panel per metric (no titles or axis labels).

Input ($PHENOTRACE_ROOT):
    intermediate_outputs/training_checkpoints/pheno_mycn_gmm_k{K}/fold{0..9}/result.csv
    (the result.csv that scripts/train.py --stage test writes for each run)
Outputs (results/): panel_a_k_selection_metrics.csv (mean ± SD per metric per K),
    panel_a{1..5}_{accuracy,precision,recall,f1,auc}.pdf

Run:  python plot_cluster_count_selection.py
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import rcParams

# ── paths ─────────────────────────────────────────────────────────────────────
BASE     = os.environ.get("PHENOTRACE_ROOT", "/path/to/project")
CKPT_DIR = os.path.join(BASE, "intermediate_outputs/training_checkpoints")
OUT_DIR  = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT_DIR, exist_ok=True)

K_VALUES = list(range(2, 10))

# (metric key, file slug, marker, colour)
METRICS = [
    ("accuracy",  "panel_a1_accuracy",  "s", "#1f77b4"),
    ("precision", "panel_a2_precision", "^", "#2ca02c"),
    ("recall",    "panel_a3_recall",    "v", "#d62728"),
    ("f1",        "panel_a4_f1",        "D", "#ff7f0e"),
    ("auc",       "panel_a5_auc",       "P", "#9467bd"),
]


def load_metrics():
    rows = []
    for k in K_VALUES:
        for fold in range(10):
            p = os.path.join(CKPT_DIR, f"pheno_mycn_gmm_k{k}", f"fold{fold}", "result.csv")
            if not os.path.isfile(p):
                continue
            df = pd.read_csv(p)
            r = df.iloc[0]
            rows.append({
                "k": k, "fold": fold,
                "accuracy":  float(r["test_accuracy"]),
                "precision": float(r["test_precision"]),
                "recall":    float(r["test_recall"]),
                "f1":        float(r["test_f1_score"]),
                "auc":       float(r["auc"]),
            })
    return pd.DataFrame(rows)


def main():
    rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 11,
        "axes.edgecolor": "black",
        "axes.linewidth": 0.8,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4,
        "ytick.major.size": 4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    df = load_metrics()
    print(f"Loaded {len(df)} rows across K={sorted(df['k'].unique())}")
    # Aggregate metrics only (drop the fold index, which is not a metric).
    summary = df.drop(columns=["fold"]).groupby("k").agg(["mean", "std"])

    # Mean ± SD per metric per K (the supplementary cluster-count table).
    csv_path = os.path.join(OUT_DIR, "panel_a_k_selection_metrics.csv")
    flat = summary.copy()
    flat.columns = [f"{metric}_{stat}" for metric, stat in flat.columns]
    flat.insert(0, "n_folds", df.groupby("k").size())
    flat.reset_index().to_csv(csv_path, index=False)
    print(f"  saved {csv_path}")

    for metric, slug, marker, colour in METRICS:
        means = summary[metric]["mean"].reindex(K_VALUES).values
        stds  = summary[metric]["std"].reindex(K_VALUES).values

        fig, ax = plt.subplots(figsize=(3.2, 2.6))
        ax.errorbar(
            K_VALUES, means, yerr=stds,
            fmt=marker, markersize=7, color=colour, ecolor=colour,
            capsize=4, linestyle="none", elinewidth=1.0, markeredgewidth=0.8,
        )
        # No axis labels; ticks retained
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticks(K_VALUES)
        ax.set_ylim(0.4, 1.0)
        ax.tick_params(axis="both", which="major", labelsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        out = os.path.join(OUT_DIR, f"{slug}.pdf")
        fig.tight_layout()
        fig.savefig(out, format="pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"  saved {out}")


if __name__ == "__main__":
    main()
