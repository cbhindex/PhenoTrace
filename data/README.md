# Data

**No patient data is distributed in this repository.** The slide images, tile
features, slide lists and clinical tables are patient-derived. They come from
the Stratified Medicine Paediatrics (SMPaeds) programme and are available on
request under a data-use agreement: requests go to The Institute of Cancer
Research and are assessed by the SMPaeds Study Management Group (see the Data
availability statement in the paper).

This page describes the file formats the code expects. [`example/`](example/)
holds a small synthetic split file.

## 1. Tile features (model input)

One file per slide, `<slide_id>.pt`: a tensor of shape `[n_tiles, 1024]`
holding the [UNI](https://github.com/mahmoodlab/UNI) features of the slide's
tiles. How the tiles were made is described in the
[plug-and-play README](../plug_and_play/README.md#input).

```python
import torch
feats = torch.load("SLIDE_0001.pt")   # float tensor, shape [n_tiles, 1024]
```

`data_dir` in the training config is the folder holding these files.

## 2. Hold-out splits

Pheno-MYCN used ten stratified hold-out splits of the 189 slides (171 training,
9 validation and 9 test slides each), one CSV per split: `fold0.csv` …
`fold9.csv`, read with `pandas.read_csv(..., index_col=0)`.

| Column | Meaning |
|--------|---------|
| `train`, `train_label` | a training slide and its label (0 = not amplified, 1 = MYCN-amplified) |
| `val`, `val_label` | a validation slide and its label |
| `test`, `test_label` | a test slide and its label |

The validation and test columns are filled only for as many rows as there are
validation and test slides; the remaining cells are empty. `label_dir` in the
training config is the folder holding these files. See
[`example/cv_splits/fold0.csv`](example/cv_splits/fold0.csv).

## 3. Survival table (analyses only)

The survival analyses read `survival_per_slide.csv`, one row per slide, built
from the clinical registry by
`experiments/survival_analysis/01_build_survival_cohort.py`:

```
slide_name, patient_id, mycn_perslide, timepoint, split,
OS_time_days, event, date_of_death,
date_of_biopsy_resection_or_surgery_from_which_ffpe_taken,
current_patient_status, patient_age_at_biopsy_months, gender,
detailed_diagnosis, disease_category
```

## 4. Per-tile model outputs (analyses and visualization)

Several analyses read four files per slide, saved by the model during
evaluation:

| File | Contents | Shape |
|------|----------|-------|
| `<slide>_gmm.pt` | tissue-pattern scores | `[1, n_tiles, K]` |
| `<slide>_gmm_feats.pt` | the pattern model's projected tile features | `[1, n_tiles, 1024]` |
| `<slide>_att.pt` | attention weights | `[1, n_tiles]` |
| `<slide>_energy.pt` | the slide's GMM free energy | `[1]` |

They are not saved by default. To save them, add these lines to `test_step` in
`phenotrace/models/model_interface.py`, after `results_dict` is computed, with
`EXPORT_DIR` set to one folder for all slides:

```python
from pathlib import Path
EXPORT_DIR = Path("/path/to/pt_outputs")
EXPORT_DIR.mkdir(parents=True, exist_ok=True)

out = EXPORT_DIR / slide_id[0]
torch.save(results_dict['gmm_scores'].cpu(),   f"{out}_gmm.pt")
torch.save(results_dict['feats'].cpu(),        f"{out}_gmm_feats.pt")
torch.save(results_dict['scores'].cpu(),       f"{out}_att.pt")
torch.save(results_dict['anomaly_loss'].cpu(), f"{out}_energy.pt")
```
