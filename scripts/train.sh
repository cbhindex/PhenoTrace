#!/usr/bin/env bash
# Train Pheno-MYCN (K = 6) on each of the ten hold-out splits (fold0.csv ... fold9.csv).
# First set the two Data paths in phenotrace/configs/pheno_mycn_k6.yaml.
# Set STAGE=test to evaluate the saved checkpoints instead.
# License: GPL-3.0 (see LICENSE).
set -euo pipefail

STAGE=train
CONFIG=phenotrace/configs/pheno_mycn_k6.yaml
RUN=pheno_mycn_k6
K=6                                 # number of phenotypic clusters

for fold in $(seq 0 9); do
    python scripts/train.py \
        --stage "${STAGE}" \
        --gpus 0 \
        --fold "${fold}" \
        --path "${RUN}" \
        --config "${CONFIG}" \
        --l "${K}"
done
