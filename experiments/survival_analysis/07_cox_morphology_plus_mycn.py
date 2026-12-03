# PhenoTrace — Pheno-MYCN survival analysis.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Fig. 6c and 6d: does the continuous H&E-derived MYCN score add to the binary FISH
call?

On the 79 held-out slides with an out-of-split prediction (as in Fig. 6b), three
Cox models are compared: FISH only, the H&E morphology score only (continuous
predicted P(MYCN-amplified), z-scored), and both. Reported: in-sample and repeated
5-fold cross-validated Harrell C-index (mean ± SD over 20 seeds) and a
likelihood-ratio test of the morphology score on top of FISH. An out-of-fold
combined risk score is median-split for a Kaplan–Meier plot. (06 tests the joint
phenotype composition instead, which adds nothing over MYCN.)

Inputs: data/survival_per_slide.csv; results/oof_mycn_predictions.csv (from 04)
Outputs (results/morphology_plus_mycn/): cindex_bar.{pdf,png} (Fig. 6d),
    km_by_combined_risk.{pdf,png} (Fig. 6c), km_by_combined_risk.csv,
    cindex_comparison.csv, morphology_plus_mycn_summary.txt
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

BASE = os.path.dirname(os.path.abspath(__file__))
COHORT = os.path.join(BASE, "data/survival_per_slide.csv")
OOF    = os.path.join(BASE, "results/oof_mycn_predictions.csv")
OUT    = os.path.join(BASE, "results", "morphology_plus_mycn")
os.makedirs(OUT, exist_ok=True)

C_NON, C_AMP = "#4F74C8", "#D94F3D"
C_FISH, C_MORPH, C_BOTH = "#4F74C8", "#F0A202", "#3A7D44"   # molecular / morphology / best
KFOLDS, SEED, N_SEEDS = 5, 42, 20
L = []
def log(s=""):
    print(s); L.append(s)

# ── cohort ∩ out-of-fold H&E MYCN prediction (79-slide subset, same as Fig 6b) ─
surv = pd.read_csv(COHORT).dropna(subset=["OS_time_days", "event"]).copy()
surv["OS_time_days"] = surv["OS_time_days"].astype(float)
surv = surv[surv["OS_time_days"] > 0].copy()
surv["event"]  = surv["event"].astype(int)
surv["months"] = surv["OS_time_days"] / 30.44
oof = pd.read_csv(OOF).groupby("slide").agg(mycn_prob=("mycn_prob", "mean")).reset_index()
d = surv.merge(oof, left_on="slide_name", right_on="slide", how="inner").reset_index(drop=True)
d["prob_z"] = (d.mycn_prob - d.mycn_prob.mean()) / d.mycn_prob.std()
d["mycn"]   = d.mycn_perslide.astype(float)
D = pd.DataFrame({"months": d.months.values, "event": d.event.values,
                  "mycn": d.mycn.values, "prob_z": d.prob_z.values})
log(f"OOF survival subset: {len(D)} slides, {int(D.event.sum())} events, "
    f"MYCN-amp {int(D.mycn.sum())}")

MODELS = {"FISH": ["mycn"], "Morphology": ["prob_z"], "FISH+Morphology": ["mycn", "prob_z"]}

def rep_cv(frame, covars, n_seeds=N_SEEDS, k=KFOLDS):
    cs = []
    for s in range(n_seeds):
        oofp = np.full(len(frame), np.nan)
        for tr, te in KFold(k, shuffle=True, random_state=s).split(frame):
            cph = CoxPHFitter().fit(frame.iloc[tr][["months", "event"] + covars], "months", "event")
            oofp[te] = cph.predict_log_partial_hazard(frame.iloc[te][covars]).to_numpy().ravel()
        cs.append(concordance_index(frame.months, -oofp, frame.event))
    return float(np.mean(cs)), float(np.std(cs))

rows = []
for name, cov in MODELS.items():
    cph = CoxPHFitter().fit(D[["months", "event"] + cov], "months", "event")
    mu, sd = rep_cv(D, cov)
    rows.append(dict(model=name, c_index_insample=round(cph.concordance_index_, 3),
                     c_index_cv_mean=round(mu, 3), c_index_cv_sd=round(sd, 3),
                     loglik=round(float(cph.log_likelihood_), 3)))
    log(f"{name:>16s}: C-index in-sample={cph.concordance_index_:.3f}  "
        f"CV={mu:.3f} ± {sd:.3f}")
res = pd.DataFrame(rows)
res.to_csv(os.path.join(OUT, "cindex_comparison.csv"), index=False)

# ── LR: morphology score on top of FISH ──────────────────────────────────────
ll_f = CoxPHFitter().fit(D[["months", "event", "mycn"]], "months", "event").log_likelihood_
ll_b = CoxPHFitter().fit(D[["months", "event", "mycn", "prob_z"]], "months", "event").log_likelihood_
stat = 2.0 * (ll_b - ll_f); p_lr = float(chi2.sf(stat, 1))
log(f"LR morphology score on top of FISH: chi2={stat:.2f} (df=1), p={p_lr:.4g}")

# ── Fig. 6d: C-index bar (FISH / morphology / both), CV mean ± SD ────────────
order = ["FISH", "Morphology", "FISH+Morphology"]
mu = [res.set_index("model").loc[k, "c_index_cv_mean"] for k in order]
sd = [res.set_index("model").loc[k, "c_index_cv_sd"] for k in order]
fig, ax = plt.subplots(figsize=(5, 4))   # width:height = 100:80
b = ax.bar(order, mu, yerr=sd, color=[C_FISH, C_MORPH, C_BOTH], width=0.65,
           edgecolor="white", capsize=4, error_kw=dict(lw=1.2))
for rect, v, e in zip(b, mu, sd):
    ax.text(rect.get_x() + rect.get_width() / 2, v + e + 0.006, f"{v:.3f}",
            ha="center", va="bottom", fontsize=10)
ax.axhline(0.5, ls="--", color="0.5", lw=1)
ax.set_ylabel("Cross-validated C-index"); ax.set_ylim(0.45, max(m + s for m, s in zip(mu, sd)) + 0.06)
ax.set_xticklabels(order, rotation=0, ha="center")   # level, centred under each bar
# Axes box fixed to the published layout.
fig.subplots_adjust(left=0.145556, bottom=0.158201, right=0.967, top=0.95875)
fig.savefig(os.path.join(OUT, "cindex_bar.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "cindex_bar.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ── Fig. 6c: KM by out-of-fold combined (FISH+morphology) risk (median split) ─
oofp = np.full(len(D), np.nan)
for tr, te in KFold(KFOLDS, shuffle=True, random_state=SEED).split(D):
    cph = CoxPHFitter().fit(D.iloc[tr][["months", "event", "mycn", "prob_z"]], "months", "event")
    oofp[te] = cph.predict_log_partial_hazard(D.iloc[te][["mycn", "prob_z"]]).to_numpy().ravel()
med = np.median(oofp)
grp = np.where(oofp > med, "high", "low")
kmdf = pd.DataFrame({"slide": d.slide_name, "months": D.months, "event": D.event,
                     "combined_risk_oof": oofp, "group": grp})
kmdf.to_csv(os.path.join(OUT, "km_by_combined_risk.csv"), index=False)
lo, hi = kmdf[kmdf.group == "low"], kmdf[kmdf.group == "high"]
lr = logrank_test(lo.months, hi.months, event_observed_A=lo.event, event_observed_B=hi.event)
kmf = KaplanMeierFitter()
med_lo = kmf.fit(lo.months, lo.event).median_survival_time_
med_hi = kmf.fit(hi.months, hi.event).median_survival_time_
log(f"Combined-risk KM (out-of-fold, median split): "
    f"low median OS={med_lo:.1f} (n={len(lo)}), high={med_hi:.1f} (n={len(hi)}); "
    f"log-rank p={lr.p_value:.4g}")
fig, ax = plt.subplots(figsize=(6, 5))
kmf.fit(lo.months, lo.event, label=f"Low combined risk (n={len(lo)})")
kmf.plot_survival_function(ax=ax, ci_show=True, color=C_NON)
kmf.fit(hi.months, hi.event, label=f"High combined risk (n={len(hi)})")
kmf.plot_survival_function(ax=ax, ci_show=True, color=C_AMP)
ax.set_xlabel("Overall survival (months)"); ax.set_ylabel("Survival probability")
ax.set_ylim(-0.02, 1.02); ax.grid(alpha=0.25); ax.legend(loc="upper right", framealpha=0.95)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "km_by_combined_risk.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(OUT, "km_by_combined_risk.png"), dpi=300, bbox_inches="tight")
plt.close(fig)

with open(os.path.join(OUT, "morphology_plus_mycn_summary.txt"), "w") as f:
    f.write("\n".join(L) + "\n")
log(f"\nWrote outputs to {OUT}")
