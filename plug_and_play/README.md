# The trained Pheno-MYCN model

This folder holds the trained Pheno-MYCN model: PhenoTrace trained on MYCN
amplification in paediatric neuroblastoma. Give it one slide's tile features
and it returns the probability that the tumour is MYCN-amplified and the tissue
pattern of every tile. No training is needed.

> **Not for clinical use.** Pheno-MYCN is a research tool. It is not a medical
> device, has not been validated for clinical decisions, and must not be used
> to guide patient care. MYCN status should be determined with a validated
> molecular test such as FISH.

| File | Description |
|------|-------------|
| `weights/pheno_mycn_k6_fold9.ckpt` | The trained model. **Non-commercial use only**: see [`weights/LICENSE-WEIGHTS.md`](weights/LICENSE-WEIGHTS.md). |
| `weights/fold9_result.csv` | Its results on the held-out test slides of its split. |
| `predict.py` | Runs the model from the command line (same as `phenotrace predict`). |

## Input

One file per slide (`.pt` or `.npy`) holding the slide's
[UNI](https://github.com/mahmoodlab/UNI) tile features: a table of
`n_tiles × 1024` numbers. In the paper, slides were split into non-overlapping
224 × 224-pixel tiles at 40× magnification (tissue regions found with
[CLAM](https://github.com/mahmoodlab/CLAM); tiles with less than 60% tissue
discarded), colour-normalised with the Reinhard method and encoded with UNI.
These steps are not part of this repository, and the colour-normalisation
target used in the paper is not distributed.

## Usage

From a clone of the repository (see the [main README](../README.md)):

```bash
pip install -e .
phenotrace predict --features SLIDE_uni.pt --output SLIDE_phenotypes.csv
```

`python plug_and_play/predict.py --features ...` and
`python -m phenotrace predict ...` do the same. Add `--device cpu` to force the
CPU, or `--checkpoint other.ckpt` to use another PhenoTrace model.

In Python:

```python
import torch
from phenotrace import PhenoTracePredictor

predictor = PhenoTracePredictor.from_pretrained()
out = predictor.predict(torch.load("SLIDE_uni.pt"))
```

## Outputs

| Key (Python) | Meaning |
|--------------|---------|
| `mycn_probability` | Probability that the slide is MYCN-amplified |
| `predicted_label` | 1 = MYCN-amplified, 0 = not amplified (probability above or below 0.5) |
| `hard_components` | Tissue pattern of each tile, 1 to 6 (table below) |
| `responsibilities` | Each tile's score for each of the six patterns (`n_tiles × 6`; the scores of a tile sum to 1) |
| `attention` | How much weight the classifier gave each tile |
| `anomaly_score` | A summary of how well the slide's tiles fit the six patterns (lower is a better fit); not used in the paper |

The CSV written by `--output` has one row per tile: `tile_index`,
`dominant_component` (the tile's pattern), `attention` and
`resp_component_1` … `resp_component_6` (its pattern scores).

| Pattern | Name |
|---------|------|
| 1 | Paucicellular tissue of varied composition |
| 2 | Haemorrhagic necrosis with residual tumour cells |
| 3 | Loose tumour |
| 4 | Technical artefact |
| 5 | Dense tumour |
| 6 | Acellular necrosis |

## About the model file

- Pheno-MYCN was trained on ten different splits of the 189 slides. This file
  is the model from split 9, the one used for all the tissue-pattern analyses
  in the paper. The other nine models are not distributed.
- On the nine held-out test slides of split 9 it scored accuracy 0.778,
  precision, recall and F1 0.750, and AUC 0.722 (`weights/fold9_result.csv`).
  With nine slides these numbers are noisy; the paper reports the mean over all
  ten splits (accuracy 0.889, AUC 0.900).
- It is a PyTorch Lightning checkpoint. The predictor reads it with plain
  PyTorch, so PyTorch Lightning is not needed.
