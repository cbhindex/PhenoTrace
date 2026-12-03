# PhenoTrace — Pheno-MYCN survival analysis.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Does the joint phenotype composition carry survival information beyond MYCN?
The result is reported in the manuscript text; no figure panel comes from here.

Composition, as in Fig. 3: the four tumour-associated clusters (2, 3, 5, 6)
renormalised to sum to one per slide, log10 (floored at 1e-3) and z-scored.
Clusters 1 (paucicellular tissue of varied composition) and 4 (technical
artefact) are excluded, as in Fig. 3. Cox models (MYCN only, composition only,
MYCN + composition) are compared by in-sample and 5-fold cross-validated
C-index and likelihood-ratio tests; an out-of-fold composition risk score is
median-split for a Kaplan–Meier plot.

Inputs: data/survival_per_slide.csv; ../gmm_responsibility/results/per_slide_stats.csv
Outputs (results/composition_cox/): cox_composition_summary.txt,
    cox_composition_models.csv, lr_tests.csv, km_by_composition_risk.{pdf,png,csv},
    cindex_bar.{pdf,png}, cindex_comparison.csv
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _style  # noqa: F401
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2
from sklearn.model_selection import KFold
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index

BASE   = os.path.dirname(os.path.abspath(__file__))
COHORT = os.path.join(BASE, "data/survival_per_slide.csv")
GMM    = os.path.join(BASE, "..", "gmm_responsibility/results/per_slide_stats.csv")
OUT    = os.path.join(BASE, "results", "composition_cox")
os.makedirs(OUT, exist_ok=True)

C_NON, C_AMP = "#4F74C8", "#D94F3D"          # house convention: low/non-amp blue, high/amp red
TUMOUR = [2, 3, 5, 6]                         # tumour-associated clusters (à la Fig 3)
KFOLDS, SEED = 5, 42
L = []                                        # summary lines
def log(s=""):
    print(s); L.append(s)

# ── cohort + per-slide GMM scores ────────────────────────────────────────────
surv = pd.read_csv(COHORT).dropna(subset=["OS_time_days", "event"]).copy()
surv["OS_time_days"] = surv["OS_time_days"].astype(float)
surv = surv[surv["OS_time_days"] > 0].copy()
surv["event"]  = surv["event"].astype(int)
surv["months"] = surv["OS_time_days"] / 30.44
g = pd.read_csv(GMM)
m = surv.merge(g, left_on="slide_name", right_on="slide", how="inner").reset_index(drop=True)
log(f"survival cohort merged with GMM scores: {len(m)} slides, "
    f"{int(m.event.sum())} events; MYCN-amp {int(m.mycn_perslide.sum())}")

# ── composition à la Fig 3: mean scores of clusters 2/3/5/6 → renorm → log10 → z ─
def composition_features(df, stat):
    raw = df[[f"{stat}_c{k}" for k in TUMOUR]].to_numpy(float)
    prop = raw / raw.sum(axis=1, keepdims=True)                  # renormalise to sum 1
    logp = np.log10(np.clip(prop, 1e-3, None))                  # log10, floored
    z = (logp - logp.mean(axis=0)) / logp.std(axis=0)           # z-score across slides
    return pd.DataFrame(z, columns=[f"comp_c{k}" for k in TUMOUR], index=df.index)

COMP = [f"comp_c{k}" for k in TUMOUR]
Xc = composition_features(m, "mean")
base = pd.DataFrame({"months": m.months.values, "event": m.event.values,
                     "mycn": m.mycn_perslide.astype(float).values})
D = pd.concat([base, Xc.reset_index(drop=True)], axis=1)

# ── model fitting helpers ────────────────────────────────────────────────────
def fit_cox(frame, covars):
    """Unpenalised Cox; small ridge fallback only if it fails to converge."""
    for pen in (0.0, 0.1):
        try:
            cph = CoxPHFitter(penalizer=pen)
            cph.fit(frame[["months", "event"] + covars], "months", "event")
            return cph, pen
        except Exception as e:                                   # convergence / singular
            last = e
    raise last

def cv_oof_risk(frame, covars, k=KFOLDS, seed=SEED):
    """Pooled out-of-fold log-partial-hazard (higher = worse) for honest CV C-index."""
    oof = np.full(len(frame), np.nan)
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in kf.split(frame):
        cph, _ = fit_cox(frame.iloc[tr], covars)
        oof[te] = cph.predict_log_partial_hazard(frame.iloc[te][covars]).to_numpy().ravel()
    return oof

def rep_cv_cindex(frame, covars, n_seeds=20, k=KFOLDS):
    """Mean +/- SD Harrell C-index over repeated k-fold CV (robust to the fold split)."""
    cs = []
    for s in range(n_seeds):
        oof = np.full(len(frame), np.nan)
        for tr, te in KFold(n_splits=k, shuffle=True, random_state=s).split(frame):
            cph, _ = fit_cox(frame.iloc[tr], covars)
            oof[te] = cph.predict_log_partial_hazard(frame.iloc[te][covars]).to_numpy().ravel()
        cs.append(concordance_index(frame.months, -oof, frame.event))
    return float(np.mean(cs)), float(np.std(cs))

MODELS = {"MYCN": ["mycn"], "Composition": COMP, "MYCN+Composition": ["mycn"] + COMP}

rows, oof_store = [], {}
for name, cov in MODELS.items():
    cph, pen = fit_cox(D, cov)
    c_ins = cph.concordance_index_
    oof_store[name] = cv_oof_risk(D, cov)                        # single-seed OOF risk (for the KM)
    c_cv, c_sd = rep_cv_cindex(D, cov)                           # robust 20-seed repeated CV
    rows.append(dict(model=name, n_covars=len(cov), penalizer=pen,
                     loglik=round(float(cph.log_likelihood_), 3),
                     c_index_insample=round(float(c_ins), 3),
                     c_index_cv_mean=round(c_cv, 3), c_index_cv_sd=round(c_sd, 3)))
    log(f"{name:>17s}: C-index in-sample={c_ins:.3f}  CV={c_cv:.3f} +/- {c_sd:.3f}  "
        f"(loglik={cph.log_likelihood_:.2f}, penalizer={pen})")
models_df = pd.DataFrame(rows)
models_df.to_csv(os.path.join(OUT, "cox_composition_models.csv"), index=False)

# ── likelihood-ratio tests (nested, unpenalised log-likelihoods) ─────────────
def ll(covars):
    return float(fit_cox(D, covars)[0].log_likelihood_)
ll_mycn, ll_comp, ll_both = ll(["mycn"]), ll(COMP), ll(["mycn"] + COMP)
lr_rows = []
for label, ll_full, ll_red, df_ in [
    ("composition on top of MYCN", ll_both, ll_mycn, len(COMP)),
    ("MYCN on top of composition", ll_both, ll_comp, 1)]:
    stat = 2.0 * (ll_full - ll_red)
    p = float(chi2.sf(stat, df_))
    lr_rows.append(dict(test=label, lr_stat=round(stat, 3), df=df_, p=round(p, 4)))
    log(f"LR {label}: chi2={stat:.2f} (df={df_}), p={p:.4g}")
pd.DataFrame(lr_rows).to_csv(os.path.join(OUT, "lr_tests.csv"), index=False)

# ── KM by out-of-fold composition risk (median split) ────────────────────────
risk = oof_store["Composition"]
med = np.median(risk)
grp = np.where(risk > med, "high", "low")
kmdf = pd.DataFrame({"slide": m.slide_name, "months": D.months, "event": D.event,
                     "comp_risk_oof": risk, "group": grp})
kmdf.to_csv(os.path.join(OUT, "km_by_composition_risk.csv"), index=False)
lo, hi = kmdf[kmdf.group == "low"], kmdf[kmdf.group == "high"]
lr = logrank_test(lo.months, hi.months, event_observed_A=lo.event, event_observed_B=hi.event)
kmf = KaplanMeierFitter()
med_lo = kmf.fit(lo.months, lo.event).median_survival_time_
med_hi = kmf.fit(hi.months, hi.event).median_survival_time_
log(f"\nComposition-risk KM (out-of-fold, median split): "
    f"low median OS={med_lo:.1f} (n={len(lo)}), high={med_hi:.1f} (n={len(hi)}); "
    f"log-rank p={lr.p_value:.4g}")

fig, ax = plt.subplots(figsize=(6, 5))
kmf.fit(lo.months, lo.event, label=f"Low composition risk (n={len(lo)})")
kmf.plot_survival_function(ax=ax, ci_show=True, color=C_NON)
kmf.fit(hi.months, hi.event, label=f"High composition risk (n={len(hi)})")
kmf.plot_survival_function(ax=ax, ci_show=True, color=C_AMP)
ax.set_xlabel("Overall survival (months)"); ax.set_ylabel("Survival probability")
ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.25); ax.legend(loc="upper right", framealpha=0.95)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "km_by_composition_risk.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "km_by_composition_risk.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ── cross-validated C-index bar (MYCN / composition / both) ───────────────────
order = ["MYCN", "Composition", "MYCN+Composition"]
mu = [models_df.set_index("model").loc[k, "c_index_cv_mean"] for k in order]
sd = [models_df.set_index("model").loc[k, "c_index_cv_sd"] for k in order]
bar_cols = ["#4F74C8", "#F0A202", "#3A7D44"]                    # MYCN / composition / best
pd.DataFrame({"model": order, "c_index_cv_mean": mu, "c_index_cv_sd": sd}).to_csv(
    os.path.join(OUT, "cindex_comparison.csv"), index=False)
fig, ax = plt.subplots(figsize=(5, 4))
b = ax.bar(order, mu, yerr=sd, color=bar_cols, width=0.65, edgecolor="white",
           capsize=4, error_kw=dict(lw=1.2))
for rect, v, e in zip(b, mu, sd):
    ax.text(rect.get_x() + rect.get_width() / 2, v + e + 0.006, f"{v:.3f}",
            ha="center", va="bottom", fontsize=10)
ax.axhline(0.5, ls="--", color="0.5", lw=1)                     # chance
ax.set_ylabel("Cross-validated C-index"); ax.set_ylim(0.45, max(m + s for m, s in zip(mu, sd)) + 0.06)
ax.set_xticklabels(order, rotation=12, ha="right")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "cindex_bar.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "cindex_bar.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ── robustness: same headline C-indices on the dominant-tile-fraction statistic ─
Xd = composition_features(m, "dom")
Dd = pd.concat([base, Xd.reset_index(drop=True)], axis=1)
log("\n[robustness] dominant-tile-fraction composition:")
for name, cov in MODELS.items():
    oof = cv_oof_risk(Dd, cov)
    log(f"  {name:>17s}: 5-fold CV C-index={concordance_index(Dd.months, -oof, Dd.event):.3f}")

with open(os.path.join(OUT, "cox_composition_summary.txt"), "w") as f:
    f.write("\n".join(L) + "\n")
log(f"\nWrote outputs to {OUT}")
