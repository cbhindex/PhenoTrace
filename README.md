# PhenoTrace

**Mapping the morphological footprint of oncogenic alterations in routine histology**

Genetic changes in a tumour, such as MYCN amplification in neuroblastoma, are
usually measured with molecular tests. PhenoTrace asks what such a change looks
like under the microscope. It reads a routine H&E-stained whole-slide image and
does two things:

1. it predicts whether the tumour carries the genetic change, and
2. it sorts every small region (tile) of the slide into one of a few recurring
   tissue patterns that a pathologist can recognise, so you can see which
   patterns each slide contains and how they differ between tumours with and
   without the change.

It learns from one label per slide (for example "MYCN-amplified" or "not
amplified"). Nobody has to outline regions on the slides.

## Pheno-MYCN

This repository includes **Pheno-MYCN**, PhenoTrace trained to recognise MYCN
amplification in high-risk paediatric neuroblastoma: 189 slides from 86
patients, 49 of them MYCN-amplified. Across ten held-out test sets it predicted
MYCN amplification with a mean AUC of 0.90, comparable to standard methods
(CLAM-SB and TransMIL).

It learned six tissue patterns, which a specialist paediatric pathologist named:

| Cluster | Tissue pattern |
|---------|----------------|
| 1 | Paucicellular tissue of varied composition |
| 2 | Haemorrhagic necrosis with residual tumour cells |
| 3 | Loose tumour |
| 4 | Technical artefact |
| 5 | Dense tumour |
| 6 | Acellular necrosis |

MYCN-amplified tumours had more haemorrhagic and acellular necrosis (clusters 2
and 6). Within the tumour patterns, their cells had lower spatial-network
connectivity and, in loose tumour, lower cell-type diversity. The details are in
the [paper](#citation).

> **Not for clinical use.** PhenoTrace and Pheno-MYCN are research tools. They
> are not medical devices, have not been validated for clinical decisions, and
> must not be used to guide patient care. MYCN status should be determined with
> a validated molecular test such as FISH.

## What is in this repository

| Folder | Contents |
|--------|----------|
| [`plug_and_play/`](plug_and_play/) | The trained Pheno-MYCN model, ready to run |
| [`phenotrace/`](phenotrace/) | The PhenoTrace software (installable Python package) |
| [`scripts/`](scripts/) | Training a new model |
| [`experiments/`](experiments/) | The analyses behind the figures and tables in the paper |
| [`visualization/`](visualization/) | Additional figure scripts |
| [`data/`](data/) | The file formats the code expects, with a small synthetic example |
| [`tests/`](tests/) | Automatic checks of the software and the trained model |

**No patient data is included.** The slides and clinical data come from the
Stratified Medicine Paediatrics programme; access requests go to The Institute
of Cancer Research (see the Data availability statement in the paper).

## How it works

Each slide is cut into small square tiles, and each tile is turned into a list
of 1,024 numbers by [UNI](https://github.com/mahmoodlab/UNI), a published
pathology image model. PhenoTrace works on these numbers, not on the image
itself. It has two parts that read the same tiles:

- a **classifier** that weighs the tiles (attention-based multiple-instance
  learning) and predicts the slide's label, and
- a **pattern model** (a Gaussian mixture model) that groups tiles into a small
  number of recurring tissue patterns and gives every tile a score for each.

The two parts are trained together but share no learned weights. The pattern
model therefore does not explain the classifier's decision; it describes the
tissue in each slide alongside the prediction. Without the pattern model,
PhenoTrace is the CLAM-SB classifier, the first baseline in the paper.

## Running the trained model

This section is for readers comfortable with Python and the command line.

**What you need.** The model takes a slide's UNI tile features, not the slide
image. Turning a slide into these features is a separate step that this
repository does not include. In the paper, slides were split into
non-overlapping 224 × 224-pixel tiles at 40× magnification (tissue regions
found with [CLAM](https://github.com/mahmoodlab/CLAM)), colour-normalised with
the Reinhard method, and encoded with UNI. The model expects one file per slide
(`.pt` or `.npy`) holding a table of `n_tiles × 1024` numbers.

**Install.** Python 3.10 or newer:

```bash
git clone https://github.com/cbhindex/PhenoTrace.git
cd PhenoTrace
pip install -e .
```

**Run.**

```bash
phenotrace predict --features SLIDE_uni.pt --output SLIDE_phenotypes.csv
```

It prints the probability that the slide is MYCN-amplified and how many tiles
fall into each of the six patterns, and the CSV file lists every tile's pattern
and scores. A GPU is used when one is available and working; add
`--device cpu` to force the CPU. The same is available from Python:

```python
import torch
from phenotrace import PhenoTracePredictor

predictor = PhenoTracePredictor.from_pretrained()   # the bundled Pheno-MYCN model
out = predictor.predict(torch.load("SLIDE_uni.pt"))  # n_tiles x 1024 UNI features
print(out["mycn_probability"])                     # probability of MYCN amplification
print(out["hard_components"])                      # tissue pattern (1-6) of each tile
```

[`plug_and_play/README.md`](plug_and_play/README.md) describes every output.

## Training, analyses and the full environment

Training (`scripts/`) and the analyses (`experiments/`) need Python 3.10 and
more packages. The simplest route is the tested conda environment:

```bash
conda env create -f environment.yml
conda activate phenotrace
pip install -e .
```

Or add only what you need to an existing installation:
`pip install -e ".[train]"`, `".[experiments]"` or `".[viz]"`.

To train Pheno-MYCN, set the two data paths in
[`phenotrace/configs/pheno_mycn_k6.yaml`](phenotrace/configs/pheno_mycn_k6.yaml)
and run:

```bash
python scripts/train.py --stage train --fold 0 \
    --config phenotrace/configs/pheno_mycn_k6.yaml --path pheno_mycn_k6
```

`bash scripts/train.sh` trains all ten hold-out splits. The configs for the two
baselines are [`clam_sb_baseline.yaml`](phenotrace/configs/clam_sb_baseline.yaml)
and [`TransMIL.yaml`](phenotrace/configs/TransMIL.yaml). A CUDA GPU is
recommended. The analyses are described in
[`experiments/README.md`](experiments/README.md).

## Licence

The code is released under the GNU General Public License v3.0
([`LICENSE`](LICENSE)). The trained model weights are licensed separately, for
non-commercial academic research only, because they were trained on UNI
features: see
[`plug_and_play/weights/LICENSE-WEIGHTS.md`](plug_and_play/weights/LICENSE-WEIGHTS.md).
Code from other projects (CLAM, TransMIL, timm and others) is credited in
[`NOTICE`](NOTICE).

## Citation

If you use PhenoTrace, Pheno-MYCN or the analyses, please cite:

> Chai, B.\*, Fourkioti, O.\*, Naidoo, R., De Vries, M., Waqar Ahmed, S.,
> Jacques, T., George, S., Chesler, L., Hutchinson, J. C. & Bakal, C. *Mapping
> the morphological footprint of oncogenic alterations in routine histology.*
> bioRxiv (2026). https://doi.org/10.64898/2026.08.20.745848
>
> \*These authors contributed equally.

```bibtex
@article{chai2026phenotrace,
  title   = {Mapping the morphological footprint of oncogenic alterations in
             routine histology},
  author  = {Chai, Binghao and Fourkioti, Olga and Naidoo, Reed and
             De Vries, Matt and Waqar Ahmed, Saira and Jacques, Thomas and
             George, Sally and Chesler, Louis and Hutchinson, John Ciaran and
             Bakal, Chris},
  year    = {2026},
  journal = {bioRxiv},
  note    = {Preprint},
  doi     = {10.64898/2026.08.20.745848},
  url     = {https://doi.org/10.64898/2026.08.20.745848}
}
```

If you use the trained weights, please also cite UNI (Chen *et al.*, *Nature
Medicine* 2024). Citation details are also in [`CITATION.cff`](CITATION.cff).

## Authors and contact

- **Dr Olga Fourkioti** ([github.com/olgarithmics](https://github.com/olgarithmics)):
  the PhenoTrace model, its training and inference code, the visualization
  scripts, and the SHAP and phenotype-score analyses.
- **Dr Binghao Chai** ([bhchai.com](https://bhchai.com/),
  [github.com/cbhindex](https://github.com/cbhindex)): most of the Pheno-MYCN
  analyses, and review and refactoring of the code.

Corresponding authors: Binghao Chai (binghao.chai@icr.ac.uk) and Chris Bakal
(chris.bakal@icr.ac.uk, lead contact), The Institute of Cancer Research,
London. For questions about the code, please open an issue.
