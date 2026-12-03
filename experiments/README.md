# Pheno-MYCN analyses

The analyses behind the figures and tables of the paper. They were written by
Dr Binghao Chai, except `shap_analysis/` and `gmm_responsibility/`, which were
written by Dr Olga Fourkioti.

The scripts read patient-derived files (the per-tile outputs of the Pheno-MYCN
split-9 model, cell-feature tables, the hold-out split files and the clinical
registry) that are not distributed, so they do not run from a fresh clone.
They are published so that readers can see exactly how each result was
computed. [`data/README.md`](../data/README.md) describes the file formats.

## Setup

```bash
pip install -e ".[experiments]"          # from the repository root (Python 3.10)
export PHENOTRACE_ROOT=/path/to/project_data
export PHENOTRACE_REGISTRY=/path/to/clinical_registry.csv
export PHENOTRACE_WSI_DIR=/path/to/slides
```

`PHENOTRACE_ROOT` is the folder holding the project data (see
[`_common/paths.py`](_common/paths.py) for the layout),
`PHENOTRACE_REGISTRY` the clinical registry (survival and cohort scripts) and
`PHENOTRACE_WSI_DIR` the whole-slide images (only for the Fig. 3 gallery). Each script writes to its own `results/` (or `data/`) folder, which is
never committed. In the figures, MYCN-amplified is red (`#D94F3D`) and
non-amplified is blue (`#4F74C8`). Clusters are numbered 1–6 as in the paper
(names in the [main README](../README.md#pheno-mycn)).

## Where each result comes from

| Folder | In the paper |
|--------|--------------|
| `gmm_statistics/` | Fig. 2a–c (`plot_phenotype_score_distributions.py`); Supplementary per-tile distribution figure; Supplementary cluster-count table (`plot_cluster_count_selection.py`) |
| `prototype_tsne/` | Fig. 2d |
| `gmm_responsibility/` | Supplementary cluster-statistics table: means, t-tests and dominant-tile fractions (`compute_responsibilities.py`), Kolmogorov–Smirnov tests (`ks_all_clusters.py`, then `quantify_c3_c5_distributions.py`) |
| `gmm_clustermap/` | Fig. 3: slide clustering, gallery and per-cluster survival (`plot_cluster_gallery.py`); MYCN-enrichment statistics (`plot_clustermap.py`). `normalization_diagnostics.py` and `tumour_size_confounder.py` are supporting checks. |
| `latent_space/` | Fig. 4a–g; Supplementary per-slide soft-label figure; Supplementary cluster-5 UMAP figure |
| `cell_level_stats/` | Fig. 5a (`lme_dotplot.py`); Supplementary mixed-effects table (`mixed_effects_stats.py`). `slide_level_stats.py` is a supporting check. |
| `shap_analysis/` | Fig. 5b–c; Supplementary SHAP figure (clusters 2 and 6); Supplementary SHAP table |
| `survival_analysis/` | Fig. 6a (`02`), 6b (`05`), 6c–d (`07`); Supplementary Cox table (`05`); the composition result in the text (`06`) |
| `cohort_demographics/` | Supplementary cohort table |

Table 1 and the supplementary per-split performance table are the mean and
standard deviation of the `result.csv` files that `scripts/train.py --stage test`
writes for each split.

## Run order

- `gmm_responsibility/compute_responsibilities.py` first: it writes
  `results/per_slide_stats.csv`, which `gmm_clustermap/` and survival scripts
  `03`, `05` and `06` read.
- `gmm_responsibility/ks_all_clusters.py` before
  `quantify_c3_c5_distributions.py`, which reads its output.
- `survival_analysis/` in numbered order, `01` to `07`. Script `04` needs the
  ten per-split Pheno-MYCN models, which are not distributed (only split 9 is).
- `gmm_statistics/plot_cluster_count_selection.py` reads the K = 2–9 training
  runs from folders named `pheno_mycn_gmm_k<K>`.

## Notes

- The survival analyses are exploratory. `06_cox_phenotype_composition.py`
  is a negative result: on its own the tissue-pattern composition has a
  cross-validated C-index of 0.51, and it adds nothing to MYCN status (0.59
  combined vs 0.61 for MYCN alone; likelihood-ratio p = 0.49).
  `07_cox_morphology_plus_mycn.py` tests the model's MYCN probability on the 79
  slides that were held out for testing in at least one split: C-index 0.63 for
  FISH, 0.67 for the morphology score and 0.67 combined (likelihood-ratio test
  of the morphology score on top of FISH, nominal p = 0.027).
- `plot_cluster_gallery.py` reads the representative slides and tiles of
  Fig. 3 from a local file, `gmm_clustermap/data/gallery_selection.json`, which
  is not distributed because it names patient slides.
- The UMAP layouts depend on library versions. Fig. 4g reproduces with
  umap-learn 0.5.12 and scipy 1.15, the versions the `experiments` extra
  installs.
