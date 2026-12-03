# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""Where the analyses find their (patient-derived, not distributed) inputs.

Each script reads the environment variables itself; this module documents them.

    PHENOTRACE_ROOT       the project data folder:
        data/cv_splits/neuroblastoma/fold{0..9}.csv          hold-out splits
        data/wsi_embeddings/uni_feats/pt_files/<slide>.pt     UNI tile embeddings
        results/slide_inference/fold_9/pt_outputs/            per-tile model outputs
        results/slide_inference/fold_9/images/prototype_N/features/cell_info_updated.csv
                                                              cell features (prototype_N = cluster N+1)
        intermediate_outputs/training_checkpoints/<run>/fold<N>/result.csv
    PHENOTRACE_REGISTRY   clinical registry CSV (default: $PHENOTRACE_ROOT/clinical_registry.csv)
    PHENOTRACE_WSI_DIR    whole-slide images, for the Fig. 3 gallery
                          (default: $PHENOTRACE_ROOT/source_wsi)

Intermediates made by the scripts themselves go to the git-ignored
experiments/*/data/ and experiments/*/results/ folders.
"""

import os

#: Project data folder (set PHENOTRACE_ROOT).
PROJECT_ROOT = os.environ.get("PHENOTRACE_ROOT", "/path/to/project")


def project_path(*parts):
    """Join ``parts`` onto the project data folder."""
    return os.path.join(PROJECT_ROOT, *parts)
