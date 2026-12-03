# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Patient- and slide-level demographics of the cohort, overall and by MYCN status
(the supplementary cohort table).

Input:  ../survival_analysis/data/survival_per_slide.csv (from survival_analysis/01)
Outputs (results/): cohort_demographics_patient.csv, cohort_demographics_slide.csv,
    cohort_demographics_table1.{csv,txt,tex} (the MYCN-stratified cohort table),
    cohort_demographics_summary.txt

Run:  python cohort_demographics.py
"""

import os
import numpy as np
import pandas as pd

BASE = os.environ.get("PHENOTRACE_ROOT", "/path/to/project")
SRC  = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    "..", "survival_analysis", "data", "survival_per_slide.csv")
OUT  = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(SRC)
print(f"Loaded {len(df)} slides, {df.patient_id.nunique()} patients from survival_per_slide.csv")


def fmt_med(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return "n/a"
    return f"{x.median():.1f} (IQR {x.quantile(.25):.1f}–{x.quantile(.75):.1f}; range {x.min():.1f}–{x.max():.1f})"


# ── slide-level ────────────────────────────────────────────────────────────────
slide_rows = [
    ("Slides (total)",               len(df)),
    ("  MYCN-amplified",             int((df.mycn_perslide == 1).sum())),
    ("  MYCN non-amplified",         int((df.mycn_perslide == 0).sum())),
    ("  Primary diagnosis",          int((df.timepoint == "primary").sum())),
    ("  Current relapse",            int((df.timepoint == "relapse").sum())),
]
slide_tbl = pd.DataFrame(slide_rows, columns=["characteristic", "value"])
slide_tbl.to_csv(os.path.join(OUT, "cohort_demographics_slide.csv"), index=False)

# ── patient-level (dedup by patient_id) ─────────────────────────────────────────
pat = df.sort_values("timepoint").drop_duplicates("patient_id").copy()
pat["age_years"] = pd.to_numeric(pat.patient_age_at_biopsy_months, errors="coerce") / 12.0
# MYCN per patient: amplified if ANY slide amplified
mycn_pat = df.groupby("patient_id").mycn_perslide.max()
pat = pat.merge(mycn_pat.rename("mycn_any"), left_on="patient_id", right_index=True)

n_pat = len(pat)
gender_counts = pat.gender.fillna("unknown").value_counts().to_dict()
status_counts = pat.current_patient_status.fillna("unknown").value_counts().to_dict()
dx_counts     = pat.disease_category.fillna("unknown").value_counts().to_dict()

pat_rows = [
    ("Patients (total)",                          n_pat),
    ("Age at biopsy, years — median (IQR; range)", fmt_med(pat.age_years)),
    ("  Age < 18 months",                          int((pat.age_years < 1.5).sum())),
    ("  Age 18 months – 5 years",                  int(((pat.age_years >= 1.5) & (pat.age_years < 5)).sum())),
    ("  Age ≥ 5 years",                            int((pat.age_years >= 5).sum())),
    ("  Age unknown",                              int(pat.age_years.isna().sum())),
    ("MYCN-amplified (any timepoint)",             int((pat.mycn_any == 1).sum())),
    ("MYCN non-amplified",                         int((pat.mycn_any == 0).sum())),
]
for k, v in gender_counts.items():
    pat_rows.append((f"Gender: {k}", v))
for k, v in dx_counts.items():
    pat_rows.append((f"Disease category: {k}", v))
for k, v in status_counts.items():
    pat_rows.append((f"Patient status: {k}", v))

pat_tbl = pd.DataFrame(pat_rows, columns=["characteristic", "value"])
pat_tbl.to_csv(os.path.join(OUT, "cohort_demographics_patient.csv"), index=False)

# ── MYCN-stratified cohort table ─────────────────────────────────────────────────
# Columns stratify by PATIENT MYCN status (amplified at ANY timepoint): 58 / 28.
# Patient rows are computed over that patient partition; slide rows count the slides
# CONTRIBUTED by each patient group (130 / 59 = 189). The per-slide MYCN labels are a
# different partition (140 / 49): the 28 amplified patients contributed 49 amplified
# + 10 non-amplified slides, while all 130 slides from non-amplified patients are
# non-amplified (see footnote). Percentages EXCLUDE unknowns from the denominator.
GROUP_LABELS = ["MYCN non-amplified", "MYCN amplified", "Overall"]
groups_pat = [pat[pat.mycn_any == 0], pat[pat.mycn_any == 1], pat]
sl = df.merge(mycn_pat.rename("mycn_any"), left_on="patient_id", right_index=True)
groups_sl = [sl[sl.mycn_any == 0], sl[sl.mycn_any == 1], sl]


def _cell(n, base):
    return f"{n} ({100 * n / base:.1f})" if base else str(int(n))


def cat_block(title, col, order, gs, rename=None):
    """Rows for a categorical variable; % excludes unknowns from the base.

    `order` lists the raw values; `rename` optionally maps a raw value to its
    display label (e.g. {"primary": "Primary"}).
    """
    rename = rename or {}
    bases = [int(g[col].notna().sum()) for g in gs]
    rows = [(title, "", "", "")]
    for val in order:
        rows.append((f"  {rename.get(val, val)}",
                     *[_cell(int((g[col] == val).sum()), b) for g, b in zip(gs, bases)]))
    unk = [int(g[col].isna().sum()) for g in gs]
    if any(unk):
        rows.append(("  unknown", *[str(u) for u in unk]))
    return rows


def fmt_med_short(x):
    x = pd.to_numeric(x, errors="coerce").dropna()
    return "n/a" if x.empty else f"{x.median():.1f} ({x.quantile(.25):.1f}–{x.quantile(.75):.1f})"


t1 = [("Patients, n",                              *[str(len(g)) for g in groups_pat]),
      ("Age at biopsy, y — median (IQR)",          *[fmt_med_short(g.age_years) for g in groups_pat])]
age_bases = [int(g.age_years.notna().sum()) for g in groups_pat]
for lab, lo, hi in [("Age < 18 months", -np.inf, 1.5),
                    ("Age 18 months – 5 years", 1.5, 5),
                    ("Age ≥ 5 years", 5, np.inf)]:
    t1.append((f"  {lab}",
               *[_cell(int(((g.age_years >= lo) & (g.age_years < hi)).sum()), b)
                 for g, b in zip(groups_pat, age_bases)]))
age_unk = [int(g.age_years.isna().sum()) for g in groups_pat]
if any(age_unk):
    t1.append(("  Age unknown", *[str(u) for u in age_unk]))

t1 += cat_block("Sex", "gender", ["Female", "Male"], groups_pat)
t1 += cat_block("Disease category", "disease_category",
                ["Neuroblastic tumours (not CNS)", "Other solid tumours (not brain)",
                 "Other", "Other brain/CNS tumour"], groups_pat)
t1 += cat_block("Patient status", "current_patient_status",
                ["Patient deceased", "Patient alive"], groups_pat)
t1.append(("Slides, n (contributed)",             *[str(len(g)) for g in groups_sl]))
t1 += cat_block("Timepoint", "timepoint", ["primary", "relapse"], groups_sl,
                rename={"primary": "Primary", "relapse": "Relapse"})

t1_tbl = pd.DataFrame(t1, columns=["characteristic", *GROUP_LABELS])
t1_tbl.to_csv(os.path.join(OUT, "cohort_demographics_table1.csv"), index=False)


def fmt_table(rows, headers):
    cols = [headers] + rows
    widths = [max(len(str(r[i])) for r in cols) for i in range(len(headers))]
    def line(r):
        return ("  " + str(r[0]).ljust(widths[0]) + "   "
                + "   ".join(str(r[i]).rjust(widths[i]) for i in range(1, len(r)))).rstrip()
    out = [line(headers), "  " + "-" * (sum(widths) + 3 * (len(widths) - 1))]
    out += [line(r) for r in rows]
    return out


T1_FOOT = [
    "Columns stratify by PATIENT MYCN status (amplified at any timepoint): 58 non-amp / 28 amp.",
    "Slide rows count slides CONTRIBUTED by each patient group (130 / 59 = 189). The per-slide",
    "MYCN labels are a different partition (140 non-amp / 49 amp): the 28 amplified patients",
    "contributed 49 amplified + 10 non-amplified slides; all 130 slides from non-amplified",
    "patients are non-amplified. Cells are n (%); percentages exclude unknowns from the base.",
]
t1_formatted = (["=" * 64, "MYCN-STRATIFIED COHORT TABLE", "=" * 64]
                + fmt_table(t1, ["Characteristic", *GROUP_LABELS]) + [""] + T1_FOOT)
with open(os.path.join(OUT, "cohort_demographics_table1.txt"), "w") as f:
    f.write("\n".join(t1_formatted) + "\n")


# ── LaTeX (booktabs) rendering ───────────────────────────────────────────────────
def _tex(s):
    s = str(s)
    for k, v in [("—", "---"), ("–", "--"), ("≥", r"$\geq$"), ("≤", r"$\leq$"),
                 ("<", r"$<$"), (">", r"$>$"), ("%", r"\%"), ("&", r"\&"), ("_", r"\_")]:
        s = s.replace(k, v)
    return s


ng = [len(g) for g in groups_pat]
tex = [
    r"\begin{table}[htbp]",
    r"\centering",
    r"\caption{Cohort demographics stratified by \textit{MYCN} amplification status. "
    r"Columns group patients by \textit{MYCN} status (amplified at any timepoint); "
    r"slide rows count the slides contributed by each patient group.}",
    r"\label{tab:cohort-demographics}",
    r"\begin{tabular}{@{}lccc@{}}",
    r"\toprule",
    r"& \textit{MYCN} non-amplified & \textit{MYCN} amplified & Overall \\",
    rf"& ($n={ng[0]}$) & ($n={ng[1]}$) & ($n={ng[2]}$) \\",
    r"\midrule",
]
for row in t1:
    label, *cells = row
    if label == "Slides, n (contributed)":
        tex.append(r"\midrule")
        label = "Slides, n"
    indented = label.startswith("  ")
    lab = _tex(label.strip())
    if all(c == "" for c in cells):
        tex += [r"\addlinespace", rf"{lab} & & & \\"]
    else:
        prefix = r"\quad " if indented else ""
        tex.append(prefix + lab + " & " + " & ".join(_tex(c) for c in cells) + r" \\")
tex += [
    r"\bottomrule",
    r"\end{tabular}",
    r"\par\smallskip",
    r"{\footnotesize\raggedright",
    r"Data are n (\%) unless stated; percentages exclude unknowns from the denominator. "
    r"Patient \textit{MYCN} status is positive if any slide is amplified. Slide rows count "
    r"the slides contributed by each patient group ($130/59=189$); by per-slide label the "
    r"split is 140 non-amplified / 49 amplified, because the 28 amplified patients contributed "
    r"49 amplified and 10 non-amplified slides.\par}",
    r"\end{table}",
]
with open(os.path.join(OUT, "cohort_demographics_table1.tex"), "w") as f:
    f.write("\n".join(tex) + "\n")

# ── summary ─────────────────────────────────────────────────────────────────────
lines = ["=" * 64, "COHORT DEMOGRAPHICS", "=" * 64,
         "Source: survival_analysis/data/survival_per_slide.csv", "",
         "SLIDE-LEVEL", "-" * 40]
lines += [f"  {c:<42} {v}" for c, v in slide_rows]
lines += ["", "PATIENT-LEVEL (dedup by patient_id)", "-" * 40]
lines += [f"  {c:<42} {v}" for c, v in pat_rows]
lines += [""] + t1_formatted
lines += ["",
          "NOTE: cohort/trial name, INSS/INRG stage, institution and year range",
          "are not produced here. Demographics computed on all slides in the survival table;",
          "the full MIL cohort is 189 slides / 86 patients (see cohort_flow.txt)."]
summary = "\n".join(lines)
print("\n" + summary)
with open(os.path.join(OUT, "cohort_demographics_summary.txt"), "w") as f:
    f.write(summary + "\n")
print("\nOutputs written to results/")
