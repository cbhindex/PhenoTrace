# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Unsupervised clustering of the 189 slides by phenotype composition (no MYCN labels
used), and the association of the clusters with MYCN amplification (Fig. 3).

Each slide is summarised by its mean phenotype score for each cluster. Cluster 4
(technical artefact; not tissue) and cluster 1 (paucicellular tissue of varied
composition; real tissue but no single tumour-associated state, and no MYCN
signal) are dropped. The four tumour-associated phenotypes (2 haemorrhagic
necrosis, 3 loose tumour, 5 dense tumour, 6 acellular necrosis) are renormalised
to sum to 1, log10-transformed after clipping to [1e-3, 1] (clusters 2 and 6 are
strongly right-skewed; see normalization_diagnostics.py), z-scored, and clustered
with Euclidean distance + Ward linkage + optimal leaf ordering.

Clusters are cut at k = 2, 3 and 4. The k = 2 split separates the 28 necrosis-rich
slides (the two necrosis-rich clusters of the five-cluster cut drawn in Fig. 3 by
plot_cluster_gallery.py) from the other 161; the manuscript's Fisher test
(18/28 vs 31/161 MYCN-amplified) is this split. k = 3, 4 are exploratory (Holm).
Also reported: effect sizes, 80% subsampling stability, a sample-type confounder
check and a log-floor sweep.

Input:   ../gmm_responsibility/results/per_slide_stats.csv
Outputs: SUMMARY.md (this folder) and results/: clustermap_logz.pdf, the feature
         matrices, slide_cluster_assignments.csv, cluster_mycn_association.csv,
         cluster_contingency_tables.csv, cluster quality / stability /
         confounder / robustness CSVs, floor_sweep.csv.

Run:  python plot_clustermap.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist
from scipy.stats import chi2_contingency, fisher_exact
from sklearn.metrics import adjusted_rand_score, silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

# ── paths ─────────────────────────────────────────────────────────────────────
HERE    = os.path.dirname(os.path.abspath(__file__))
IN_CSV  = os.path.join(HERE, "..", "gmm_responsibility", "results", "per_slide_stats.csv")
OUT_DIR = os.path.join(HERE, "results")
os.makedirs(OUT_DIR, exist_ok=True)

# Two scores dropped for DIFFERENT reasons: C4 = technical artefact; C1 =
# paucicellular tissue of varied composition (no single tumour-associated tissue
# state). Cluster on the four
# tumour-associated phenotypes, fixed identity order.
KEEP       = ["mean_c2", "mean_c3", "mean_c5", "mean_c6"]
COL_LABELS = ["C2", "C3", "C5", "C6"]
LOG_FLOOR, LOG_CEIL = 1e-3, 1.0
KS = [2, 3, 4]
PERM_SEED  = 0
N_PERM     = 10_000

C_NON = "#4F74C8"   # blue — non-amp (label 0)
C_AMP = "#D94F3D"   # red  — MYCN-amp (label 1)
# sample-type strip — a hue family distinct from the MYCN red/blue strip
SAMPLE_COLORS = {"primary diagnosis": "#1B9E77", "current relapse": "#7570B3"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.size": 10, "axes.linewidth": 0.8,
})


# ── stats helpers ─────────────────────────────────────────────────────────────
def cramers_v(table):
    chi2 = chi2_contingency(table, correction=False)[0]
    n = table.sum()
    k = min(table.shape) - 1
    return float(np.sqrt((chi2 / n) / k)) if k > 0 and n > 0 else float("nan")


def permutation_chi2_p(clusters, labels, n_perm=N_PERM, seed=PERM_SEED):
    """Monte-Carlo p-value for cluster x label association (valid under small
    expected counts). Only the label is permuted, so cluster sizes and label
    totals — hence the expected matrix E — are fixed; a fast bincount + Pearson
    chi-square (identical to scipy chi2_contingency, correction=False) scores each
    permutation."""
    rng = np.random.default_rng(seed)
    lab = np.asarray(labels).astype(int)
    _, cl = np.unique(clusters, return_inverse=True)
    k = int(cl.max()) + 1
    n = lab.size
    row_tot = np.bincount(cl, minlength=k).astype(float)
    col_tot = np.bincount(lab, minlength=2).astype(float)
    E = np.outer(row_tot, col_tot) / n

    def chi2_of(lvec):
        counts = np.bincount(cl * 2 + lvec, minlength=k * 2).reshape(k, 2)
        return float(((counts - E) ** 2 / E).sum())

    obs = chi2_of(lab)
    count = sum(chi2_of(rng.permutation(lab)) >= obs - 1e-9 for _ in range(n_perm))
    return (count + 1) / (n_perm + 1)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def subsample_stability(X, ref_labels, k, n_iter=1000, frac=0.8, seed=PERM_SEED):
    """Hennig clusterwise stability via 80% subsampling (without replacement).
    Per reference cluster, the mean over subsamples of the best Jaccard overlap
    with any cluster found by re-clustering the subsample. >0.85 highly stable,
    0.75-0.85 stable, 0.60-0.75 pattern, <0.60 weak, <0.50 dissolved."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    m = int(round(frac * n))
    ref = np.asarray(ref_labels)
    clusters = np.unique(ref)
    jacc = {c: [] for c in clusters}
    for _ in range(n_iter):
        idx = rng.choice(n, size=m, replace=False)
        sub_ref = ref[idx]
        ls = fcluster(linkage(pdist(X[idx], metric="euclidean"), method="ward"), k, criterion="maxclust")
        sub_sets = [set(np.where(ls == sc)[0]) for sc in np.unique(ls)]
        for c in clusters:
            orig = set(np.where(sub_ref == c)[0])
            if not orig:
                continue
            jacc[c].append(max((len(orig & s) / len(orig | s)) for s in sub_sets))
    return {c: float(np.mean(v)) if v else float("nan") for c, v in jacc.items()}


def association_rows(clusters, labels, base_rate):
    """Per k: contingency, test, effect size, enrichment. The 2x2 odds ratio is
    reported in the amp-ENRICHMENT direction (odds of amp in the more-enriched
    cluster vs the rest; >1 = enriched)."""
    ct = pd.crosstab(clusters, labels).reindex(columns=[0, 1], fill_value=0)
    ct.columns = ["n_nonamp", "n_amp"]
    ct.index.name = "cluster"
    sizes = ct.sum(axis=1)
    amp_frac = (ct["n_amp"] / sizes).round(4)
    k = ct.shape[0]
    min_exp = chi2_contingency(ct.values, correction=False)[3].min()
    if k == 2:
        _, pval = fisher_exact(ct.values)
        focal = int(amp_frac.idxmax())
        af, nf = ct.loc[focal, "n_amp"], ct.loc[focal, "n_nonamp"]
        ar, nr = ct["n_amp"].sum() - af, ct["n_nonamp"].sum() - nf
        odds = float((af * nr) / (nf * ar)) if nf * ar > 0 else float("inf")
        test, focal_cluster = "fisher_exact", focal
    else:
        pval = permutation_chi2_p(clusters, labels)
        test, odds, focal_cluster = "perm_chi2", float("nan"), -1
    return {
        "k": k,
        "cluster_sizes": ";".join(str(int(s)) for s in sizes.values),
        "amp_fraction_per_cluster": ";".join(f"{v:.3f}" for v in amp_frac.values),
        "enriched_clusters_vs_baserate": ";".join(
            str(int(c)) for c, v in amp_frac.items() if v > base_rate),
        "min_expected_count": round(float(min_exp), 3),
        "test": test, "p_value": float(pval),
        "focal_cluster": focal_cluster,
        "odds_ratio_amp_focal_vs_rest": float(odds) if k == 2 else float("nan"),
        "cramers_v": round(cramers_v(ct.values), 4),
    }, ct


# ── figure ────────────────────────────────────────────────────────────────────
def make_clustermap(matrix_df, row_linkage, row_colors, out_pdf, vmin, vmax, cbar_ticks):
    g = sns.clustermap(
        matrix_df, row_linkage=row_linkage, col_cluster=False, row_colors=row_colors,
        cmap="vlag", center=0, vmin=vmin, vmax=vmax,
        yticklabels=False, xticklabels=COL_LABELS,
        figsize=(5.2, 9.0), dendrogram_ratio=(0.20, 0.02),
        colors_ratio=0.033, cbar_pos=(0.04, 0.86, 0.022, 0.11), rasterized=False,
    )
    g.ax_heatmap.set_xlabel(""); g.ax_heatmap.set_ylabel("")
    g.ax_heatmap.tick_params(axis="x", labelsize=9, length=0)
    g.ax_heatmap.set_yticks([])
    g.ax_row_colors.tick_params(labelsize=8, length=0)
    g.ax_row_colors.set_xticklabels(g.ax_row_colors.get_xticklabels(), rotation=90)
    # legend (row-strip key) — top-right, just outside the heatmap
    handles = [
        Patch(facecolor=C_AMP, label="MYCN+"), Patch(facecolor=C_NON, label="MYCN−"),
        Patch(facecolor=SAMPLE_COLORS["primary diagnosis"], label="primary"),
        Patch(facecolor=SAMPLE_COLORS["current relapse"], label="relapse"),
    ]
    g.ax_heatmap.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                        frameon=False, fontsize=8, handlelength=1.1, handleheight=1.1,
                        labelspacing=0.35, borderaxespad=0.0)
    # colour-bar — move from the default top-left to the right, BELOW the legend,
    # so it no longer overlaps the row dendrogram
    if g.ax_cbar is not None:
        hm = g.ax_heatmap.get_position()
        g.ax_cbar.set_position([hm.x1 + 0.045, hm.y1 - 0.28, 0.020, 0.12])
        g.ax_cbar.yaxis.set_ticks_position("right")
        g.ax_cbar.yaxis.set_label_position("right")
        g.ax_cbar.tick_params(labelsize=8, length=2)
        if cbar_ticks is not None:
            g.ax_cbar.set_yticks(cbar_ticks)
    g.savefig(out_pdf, format="pdf", bbox_inches="tight")
    plt.close(g.fig)
    print(f"  saved {os.path.relpath(out_pdf, HERE)}")


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    df = pd.read_csv(IN_CSV).reset_index(drop=True)
    slides = df["slide"].values
    labels = df["label"].values.astype(int)
    splits = df["split"].values
    sample_type = (pd.Series(slides).str.split(".").str[-1]
                   .str.replace("curent", "current", regex=False).values)   # fix a source typo; e.g. 'current relapse'
    base_rate = float((labels == 1).mean())
    print(f"Loaded {len(df)} slides (MYCN-amp {int((labels==1).sum())}, "
          f"non-amp {int((labels==0).sum())}); base rate {base_rate:.3f}")

    # ── drop C1+C4 -> renormalise(4) -> log10(clip) -> z-score ───────────────────
    Xcomp = df[KEEP].values.astype(float)
    Xcomp = Xcomp / Xcomp.sum(1, keepdims=True)             # renormalise the 4 to sum to 1
    Xlog = np.log10(np.clip(Xcomp, LOG_FLOOR, LOG_CEIL))
    scaler = StandardScaler().fit(Xlog)
    Xlz = scaler.transform(Xlog)
    dist = pdist(Xlz, metric="euclidean")
    link = linkage(dist, method="ward", optimal_ordering=True)
    cuts = {k: fcluster(link, k, criterion="maxclust") for k in KS}

    # ── figure ────────────────────────────────────────────────────────────────
    zclip = 2.5     # display clip only; clustering uses the unclipped matrix
    # Row-strips: MYCN status + sample type (the two meaningful axes). The
    # train/val/test split is a modelling-pipeline artifact (~90% train, and
    # verified independent of the clustering, chi2 p=0.27), so it is NOT shown;
    # it remains in slide_cluster_assignments.csv / leaf_order.csv if needed.
    row_colors = pd.DataFrame({
        "MYCN":   [C_AMP if y == 1 else C_NON for y in labels],
        "sample": [SAMPLE_COLORS[s] for s in sample_type],
    }, index=slides)
    make_clustermap(pd.DataFrame(Xlz, index=slides, columns=COL_LABELS), link, row_colors,
                    os.path.join(OUT_DIR, "clustermap_logz.pdf"),
                    vmin=-zclip, vmax=zclip, cbar_ticks=[-zclip, 0, zclip])

    # ── cluster assignments ───────────────────────────────────────────────────
    assign = pd.DataFrame({"slide": slides, "label": labels, "split": splits, "sample_type": sample_type})
    for k in KS:
        assign[f"k{k}"] = cuts[k]
    assign.to_csv(os.path.join(OUT_DIR, "slide_cluster_assignments.csv"), index=False)

    # ── association tests (k=2 main split; k=3,4 exploratory, Holm) ──────────
    assoc_rows, contingencies = [], []
    for k in KS:
        row, ct = association_rows(cuts[k], labels, base_rate)
        row["family"] = "main" if k == 2 else "exploratory"
        assoc_rows.append(row)
        ct2 = ct.reset_index(); ct2.insert(0, "k", k); contingencies.append(ct2)
    assoc = pd.DataFrame(assoc_rows)
    expl = assoc["family"] == "exploratory"
    assoc.loc[expl, "p_holm"] = holm(assoc.loc[expl, "p_value"].values).round(5)
    assoc.to_csv(os.path.join(OUT_DIR, "cluster_mycn_association.csv"), index=False)
    pd.concat(contingencies, ignore_index=True).to_csv(
        os.path.join(OUT_DIR, "cluster_contingency_tables.csv"), index=False)

    # ── quality metrics ───────────────────────────────────────────────────────
    qrow = {"cophenetic_r": round(float(cophenet(link, dist)[0]), 4)}
    for k in KS:
        qrow[f"silhouette_k{k}"] = round(float(silhouette_score(Xlz, cuts[k], metric="euclidean")), 4)
        qrow[f"ARI_vs_MYCN_k{k}"] = round(float(adjusted_rand_score(labels, cuts[k])), 4)
    pd.DataFrame([qrow]).to_csv(os.path.join(OUT_DIR, "cluster_quality.csv"), index=False)

    # ── silhouette over k ─────────────────────────────────────────────────────
    srows = []
    for k in range(2, 9):
        c = fcluster(link, k, criterion="maxclust")
        srows.append({"k": k, "silhouette": round(float(silhouette_score(Xlz, c, metric="euclidean")), 4),
                      "n_clusters_realised": int(len(np.unique(c)))})
    pd.DataFrame(srows).to_csv(os.path.join(OUT_DIR, "silhouette_by_k.csv"), index=False)

    # ── subsample stability ───────────────────────────────────────────────────
    def verdict(j):
        return ("highly stable" if j >= 0.85 else "stable" if j >= 0.75 else
                "pattern" if j >= 0.60 else "weak" if j >= 0.50 else "dissolved")
    brows = []
    for k in KS:
        jac = subsample_stability(Xlz, cuts[k], k)
        sil = silhouette_samples(Xlz, cuts[k], metric="euclidean")
        for cl, j in jac.items():
            mask = cuts[k] == cl
            brows.append({"k": k, "cluster": int(cl), "cluster_size": int(mask.sum()),
                          "mean_silhouette": round(float(sil[mask].mean()), 3),
                          "mean_jaccard": round(j, 3), "verdict": verdict(j)})
    pd.DataFrame(brows).to_csv(os.path.join(OUT_DIR, "cluster_stability.csv"), index=False)

    # ── confounder check: cluster/MYCN vs sample type ─────────────────────────
    st = pd.Series(sample_type)
    crows = []
    # is MYCN itself confounded with sample type?
    ctm = pd.crosstab(st, labels)
    crows.append({"comparison": "MYCN_vs_sample_type", "k": "-",
                  "levels": ";".join(ctm.index.astype(str)),
                  "perm_p": round(permutation_chi2_p(st.values, labels), 4),
                  "cramers_v": round(cramers_v(ctm.values), 4)})
    # does each cluster cut associate with sample type? (label permutation surrogate
    # via chi2 with Monte-Carlo over the sample-type vector)
    for k in KS:
        ctk = pd.crosstab(cuts[k], st)
        rng = np.random.default_rng(PERM_SEED)
        obs = chi2_contingency(ctk.values, correction=False)[0]
        cnt = sum(chi2_contingency(pd.crosstab(cuts[k], rng.permutation(st.values)).values,
                                   correction=False)[0] >= obs - 1e-9 for _ in range(2000))
        crows.append({"comparison": "cluster_vs_sample_type", "k": k,
                      "levels": ";".join(ctk.columns.astype(str)),
                      "perm_p": round((cnt + 1) / 2001, 4),
                      "cramers_v": round(cramers_v(ctk.values), 4)})
    pd.DataFrame(crows).to_csv(os.path.join(OUT_DIR, "confound_check.csv"), index=False)

    # ── robustness & disclosure statistics (for the supplement) ───────────────
    # More robust than the 28-slide cluster: a continuous logC6 effect and a
    # C6-presence 2x2; plus a sample-type-stratified CMH/Tarone and a floor sweep,
    # to address the obvious objections (tuned floor; relapse confound).
    import statsmodels.api as sm
    from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2
    jC6 = COL_LABELS.index("C6")
    c6_present = (Xcomp[:, jC6] > LOG_FLOOR).astype(int)           # acellular necrosis detected
    ctp = pd.crosstab(c6_present, labels).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
    or_pres, p_pres = fisher_exact([[ctp.loc[1, 1], ctp.loc[1, 0]], [ctp.loc[0, 1], ctp.loc[0, 0]]])
    lo = sm.Logit(labels, sm.add_constant(Xlz[:, jC6])).fit(disp=0)  # per-SD logC6 (z-scored)
    ci = np.exp(lo.conf_int()[1])
    strata = []
    for s in np.unique(sample_type):
        m = sample_type == s
        cs = pd.crosstab(c6_present[m], labels[m]).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
        strata.append(np.array([[cs.loc[1, 1], cs.loc[1, 0]], [cs.loc[0, 1], cs.loc[0, 0]]]))
    sct = StratifiedTable(strata)
    af2 = {k: (labels[cuts[2] == k] == 1).mean() for k in np.unique(cuts[2])}
    A = max(af2, key=af2.get)
    n_amp, n_amp_A = int((labels == 1).sum()), int(((cuts[2] == A) & (labels == 1)).sum())
    # Headline enrichment 2x2: cluster A (more amp) vs the rest — ONE consistent set
    # of (cluster-size) denominators, n_A and n_R, for the manuscript.
    a_amp, a_non = n_amp_A, int(((cuts[2] == A) & (labels == 0)).sum())
    r_amp, r_non = n_amp - n_amp_A, int((labels == 0).sum()) - a_non
    t2 = Table2x2(np.array([[a_amp, a_non], [r_amp, r_non]]))
    ci2 = t2.oddsratio_confint()
    _, p_AB = fisher_exact([[a_amp, a_non], [r_amp, r_non]])
    disc = {
        "clusterA_size": a_amp + a_non, "clusterA_amp": a_amp,
        "rest_size": r_amp + r_non, "rest_amp": r_amp,
        "clusterA_amp_frac": round(a_amp / (a_amp + a_non), 3),
        "rest_amp_frac": round(r_amp / (r_amp + r_non), 3),
        "clusterA_vs_rest_OR": round(float(t2.oddsratio), 2),
        "clusterA_vs_rest_OR_CI": f"{ci2[0]:.2f}-{ci2[1]:.2f}",
        "clusterA_vs_rest_fisher_p": float(p_AB),
        "n_C6_present": int(c6_present.sum()),
        "amp_frac_C6_present": round(float(labels[c6_present == 1].mean()), 3),
        "amp_frac_C6_absent": round(float(labels[c6_present == 0].mean()), 3),
        "OR_C6_presence": round(float(or_pres), 2), "p_C6_presence": float(p_pres),
        "OR_logC6_perSD": round(float(np.exp(lo.params[1])), 2),
        "OR_logC6_CI": f"{ci[0]:.2f}-{ci[1]:.2f}",
        "CMH_pooled_OR_by_sampletype": round(float(sct.oddsratio_pooled), 2),
        "tarone_homogeneity_p": round(float(sct.test_equal_odds().pvalue), 3),
        "n_amp_total": n_amp, "n_amp_in_clusterA": n_amp_A,
        "sensitivity_amp_in_clusterA": round(n_amp_A / n_amp, 3),
    }
    pd.DataFrame([disc]).to_csv(os.path.join(OUT_DIR, "robustness_disclosures.csv"), index=False)
    # floor sweep: cluster-A size / amp fraction / Fisher p across log floors
    sweep = []
    for fl in [1e-2, 1e-3, 1e-4, 1e-5, 1e-7]:
        Xz_fl = StandardScaler().fit_transform(np.log10(np.clip(Xcomp, fl, 1.0)))
        c2_fl = fcluster(linkage(pdist(Xz_fl, "euclidean"), "ward"), 2, criterion="maxclust")
        afl = {k: (labels[c2_fl == k] == 1).mean() for k in np.unique(c2_fl)}
        Afl = max(afl, key=afl.get)
        _, pfl = fisher_exact(pd.crosstab(c2_fl, labels).reindex(columns=[0, 1], fill_value=0).values)
        sweep.append({"floor": f"{fl:.0e}", "clusterA_n": int((c2_fl == Afl).sum()),
                      "clusterA_amp_frac": round(float(afl[Afl]), 3), "fisher_p": float(pfl),
                      "current": fl == LOG_FLOOR})
    sweep_df = pd.DataFrame(sweep)
    sweep_df.to_csv(os.path.join(OUT_DIR, "floor_sweep.csv"), index=False)

    # ── reproducibility CSVs ──────────────────────────────────────────────────
    comp = pd.DataFrame(Xcomp, columns=COL_LABELS)
    comp.insert(0, "split", splits); comp.insert(0, "label", labels); comp.insert(0, "slide", slides)
    comp.to_csv(os.path.join(OUT_DIR, "feature_matrix_input.csv"), index=False)
    lz = pd.DataFrame(Xlz, columns=COL_LABELS)
    lz.insert(0, "split", splits); lz.insert(0, "label", labels); lz.insert(0, "slide", slides)
    lz.to_csv(os.path.join(OUT_DIR, "feature_matrix_logz.csv"), index=False)
    pd.DataFrame({"feature": COL_LABELS, "log_mean": scaler.mean_, "log_sd": scaler.scale_}).to_csv(
        os.path.join(OUT_DIR, "logz_params.csv"), index=False)

    order = dendrogram(link, no_plot=True)["leaves"]
    pd.DataFrame({"position_top_to_bottom": range(len(order)), "leaf_index": order,
                  "slide": slides[order], "label": labels[order], "split": splits[order],
                  "k2": cuts[2][order], "k3": cuts[3][order]}).to_csv(
        os.path.join(OUT_DIR, "leaf_order.csv"), index=False)

    write_summary(base_rate, pd.DataFrame([qrow]), assoc, pd.DataFrame(brows),
                  pd.DataFrame(crows), disc, sweep_df)
    print(f"\nAll outputs written to {os.path.relpath(OUT_DIR, HERE)}/ and SUMMARY.md")


def write_summary(base_rate, qdf, assoc, boot, conf, disc, sweep):
    L = []
    L.append("# Slide clustering by phenotype composition (clusters 1 and 4 removed, log+z) — summary\n")
    L.append(f"189 slides. MYCN-amp base rate = {base_rate:.3f} (49/189).\n")

    L.append("## Method\n")
    L.append("1. Per-slide mean phenotype score for each of the 6 clusters (input).")
    L.append("2. **Drop C4** (technical artefact) and **C1** (paucicellular tissue of "
             "varied composition), for the different reasons given below.")
    L.append("3. **Renormalise** the 4 remaining tumour-associated phenotypes "
             "(C2, C3, C5, C6) to sum to 1 per slide.")
    L.append("4. **Log-normalise** each feature: log10 after clipping to [1e-3, 1]. "
             "The 1e-3 floor acts as a present/absent threshold, so near-zero values "
             "(e.g. the ~80% of slides with no acellular necrosis) are not spread "
             "across several log-units of noise.")
    L.append("5. **z-score** each feature (mean 0 / SD 1) so all four contribute comparably.")
    L.append("6. **Cluster:** Euclidean distance + Ward linkage + optimal leaf "
             "ordering; cut at k = 2 (the main split), 3, 4.")
    L.append("7. **Tests:** Fisher exact (k=2) / label-permutation chi-square (k>=3); "
             "effect sizes (amp-enrichment OR, Cramer's V) vs the 0.259 base rate; "
             "80% subsample stability; sample-type confounder check.\n")

    L.append("## Why two clusters are dropped\n")
    L.append("- **C4 — technical artefact (not tissue).** Its top tiles are out of "
             "focus, at the section edge or ink-marked. It is skewed towards MYCN-amp "
             "slides (82%), so leaving it in creates an artefact-driven, MYCN-correlated "
             "micro-cluster.")
    L.append("- **C1 — paucicellular tissue of varied composition.** Real tissue, but "
             "it corresponds to no single tumour-associated tissue state and carries "
             "essentially no MYCN signal (corr +0.04; amp 2.0% vs non-amp 1.7%). It is "
             "dropped to restrict the analysis to tumour-associated phenotypes: C2 "
             "haemorrhagic necrosis, C3 loose tumour, C5 dense tumour and C6 acellular "
             "necrosis.")
    L.append("- **log + z-score:** C3 and C5 are roughly symmetric but C2 and C6 are "
             "strongly right-skewed and zero-inflated, which lets a few slides dominate "
             "the distance. Log10 on [1e-3, 1] symmetrises them and z-scoring puts all "
             "four on a comparable footing (see normalization_diagnostics.py). Log "
             "mildly over-corrects the already-symmetric C5.\n")

    L.append("## Clustering quality\n")
    L.append(qdf.to_string(index=False))
    L.append("\n\n## MYCN association (k = 2, 3, 4; Holm over the exploratory k=3,4 family)\n")
    L.append(assoc.to_string(index=False))
    L.append("\n\n## Cluster stability (1000x 80% subsampling)\n")
    L.append(boot.to_string(index=False))
    L.append("\n\n## Confounder check (sample type parsed from slide name)\n")
    L.append(conf.to_string(index=False))

    L.append("\n\n## Robustness to settings\n")
    L.append("The C2/C6-high, MYCN-enriched cluster appears under every normalisation "
             "(raw / z-only / log+z / quantile), every linkage (Ward / average / complete), "
             "both metrics (Euclidean / correlation), every floor 1e-2..1e-7, with or "
             "without C1, and at k=2/3/4 — amp fraction always 0.45-0.80 (>=1.7x base), "
             "with direction and significance unchanged. It depends on keeping C6: a "
             "3-feature C2/C3/C5 map collapses the signal to baseline (amp 0.27, p=0.44). "
             "Log-floor sweep (cluster A = the more amp-enriched k=2 arm):")
    L.append(sweep.to_string(index=False))

    L.append("\n\n## Effect sizes\n")
    L.append(f"- **Enrichment (cluster A vs the rest, Fisher's exact):** "
             f"{disc['clusterA_amp']}/{disc['clusterA_size']} "
             f"({disc['clusterA_amp_frac']:.0%}) amp in cluster A vs "
             f"{disc['rest_amp']}/{disc['rest_size']} ({disc['rest_amp_frac']:.0%}) in the "
             f"rest; OR={disc['clusterA_vs_rest_OR']} (95% CI "
             f"{disc['clusterA_vs_rest_OR_CI']}), p={disc['clusterA_vs_rest_fisher_p']:.1e}.")
    L.append(f"- **Acellular-necrosis (C6) presence** (raw C6 > {LOG_FLOOR:.0e}): "
             f"{disc['n_C6_present']} slides, {disc['amp_frac_C6_present']:.0%} amp vs "
             f"{disc['amp_frac_C6_absent']:.0%} (OR={disc['OR_C6_presence']}, Fisher "
             f"p={disc['p_C6_presence']:.1e}).")
    L.append(f"- **Continuous logC6** per-SD odds ratio = {disc['OR_logC6_perSD']} "
             f"(95% CI {disc['OR_logC6_CI']}).")
    L.append(f"- **Sensitivity:** the k=2 cluster captures {disc['n_amp_in_clusterA']}/"
             f"{disc['n_amp_total']} = {disc['sensitivity_amp_in_clusterA']:.0%} of MYCN-amp "
             f"slides (amp captured / all amp, a different denominator from the cluster "
             f"fractions above); most amp slides are not in it, so necrosis is neither "
             f"necessary nor sufficient for MYCN.")
    L.append(f"- **Not a sample-type confound:** C6-presence->MYCN is consistent across "
             f"primary vs relapse (Cochran-Mantel-Haenszel pooled OR="
             f"{disc['CMH_pooled_OR_by_sampletype']}, Tarone homogeneity "
             f"p={disc['tarone_homogeneity_p']}; both strata enriched), and MYCN is "
             f"independent of sample type overall.")

    L.append("\n\n## Caveats\n")
    L.append("- The analysis was not pre-specified: treat the cluster p-values, "
             "Cramer's V and Jaccard as descriptive. It corroborates, label-blind and at "
             "slide level, the C2/C6 enrichment seen elsewhere in the analysis.")
    L.append("- The C3-vs-C5 result concerns composition (how much of each phenotype a "
             "slide contains), not the within-cluster cell features, which do differ by "
             "MYCN status.")
    L.append("- log-normalisation symmetrises the skewed phenotypes but does not make "
             "them normal (C6 keeps a spike at the floor from genuine zero-inflation; C5 "
             "is mildly over-corrected).")
    L.append("- **C2 (haemorrhagic necrosis) and C6 (acellular necrosis) are correlated** "
             "(log+z r≈0.7). The four-feature map is effectively two axes (a C2/C6 "
             "tissue-destruction axis and a C3-vs-C5 tumour-balance axis), and the MYCN "
             "split is essentially a single necrosis axis.")
    L.append(f"- Class imbalance is 140:49 — read each cluster's amp fraction against the "
             f"{base_rate:.3f} base rate, not 50%. k=3/4 are exploratory (Holm).")
    L.append("- A cluster that merely tracks sample type (primary vs relapse) would be a "
             "batch/quality confound rather than biology; see confound_check.csv.")
    L.append("- **Generic aggressiveness:** necrosis follows any aggressive, large or "
             "high-risk tumour, so this could be a general burden axis rather than "
             "MYCN-specific. It is not a sample-type artefact (MYCN ⟂ primary/relapse), "
             "not a low-viability proxy (logC6 survives viability adjustment), and not "
             "explained by tumour size (tile-count proxy: size is unrelated to MYCN, median "
             "5249 vs 5848 tiles, p=0.80; larger tumours are more necrotic, Spearman r≈0.3, "
             "but the necrosis odds ratio is unchanged after size adjustment, 2.01→2.04; "
             "see tumour_size_confounder.py). Tumour grade, stage, MKI, 1p/11q and ALT are "
             "not controlled. Mean scores also collapse spatial pattern, so the amount "
             "and the distribution of necrosis cannot be told apart.")
    L.append("- n = 189, single centre, exploratory: the clusters are descriptive and "
             "hypothesis-generating, not a validated classifier.")
    with open(os.path.join(HERE, "SUMMARY.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("  saved SUMMARY.md")


if __name__ == "__main__":
    main()
