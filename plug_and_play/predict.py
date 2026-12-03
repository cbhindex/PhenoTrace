"""Run the bundled Pheno-MYCN model on one slide; same as ``phenotrace predict``.

    python plug_and_play/predict.py --features SLIDE_uni.pt [--output SLIDE_phenotypes.csv]

Author: Dr Olga Fourkioti. Refactoring: Dr Binghao Chai. License: GPL-3.0.
"""

import sys

from phenotrace.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["predict"] + sys.argv[1:]))
