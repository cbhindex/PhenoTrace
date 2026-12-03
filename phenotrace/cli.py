"""
Command-line interface for PhenoTrace (``phenotrace``, or ``python -m phenotrace``).

    phenotrace predict --features SLIDE_uni.pt
    phenotrace predict --features SLIDE_uni.npy --output SLIDE_phenotypes.csv --device cpu
    phenotrace predict --features SLIDE_uni.pt --checkpoint path/to/model.ckpt

Author: Dr Olga Fourkioti. Refactoring: Dr Binghao Chai. License: GPL-3.0.
"""

import argparse
import csv
import sys
from pathlib import Path

from phenotrace import __version__


def load_features(path):
    """Load tile embeddings from a ``.pt`` (torch) or ``.npy`` (numpy) file."""
    path = Path(path)
    if path.suffix == ".npy":
        import numpy as np
        return np.load(path)
    import torch
    return torch.load(path, map_location="cpu")


def run_prediction(features, checkpoint=None, device=None, output=None):
    """Run the predictor on one slide, print a summary and optionally write a CSV.

    The CSV has one row per tile: ``tile_index``, ``dominant_component`` (the
    phenotypic cluster, 1..K), ``attention`` and ``resp_component_1..K`` (the
    phenotype scores).
    """
    import numpy as np
    from phenotrace import PhenoTracePredictor

    predictor = PhenoTracePredictor.from_pretrained(ckpt_path=checkpoint, device=device)
    result = predictor.predict(load_features(features))

    label_str = "MYCN-amplified" if result["predicted_label"] == 1 else "non-amplified"
    n_tiles = result["responsibilities"].shape[0]

    print("=" * 60)
    print(f"Slide features:        {features}")
    print(f"Tiles:                 {n_tiles}")
    print(f"P(MYCN-amplified):     {result['mycn_probability']:.4f}")
    print(f"Predicted MYCN status: {label_str}")
    print(f"GMM free-energy:       {result['anomaly_score']:.4f}")
    print("-" * 60)
    comps, counts = np.unique(result["hard_components"], return_counts=True)
    print("Per-tile dominant phenotypic cluster (1..K):")
    for c, n in zip(comps.tolist(), counts.tolist()):
        print(f"  Cluster {c}: {n:5d} tiles ({100.0 * n / n_tiles:5.1f}%)")
    print("=" * 60)

    if output:
        K = result["responsibilities"].shape[1]
        with open(output, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["tile_index", "dominant_component", "attention"]
                + [f"resp_component_{k + 1}" for k in range(K)]
            )
            for i in range(n_tiles):
                row = [i, int(result["hard_components"][i]), float(result["attention"][i])]
                row += [float(x) for x in result["responsibilities"][i]]
                writer.writerow(row)
        print(f"Wrote per-tile output to {output}")

    return result


def build_parser():
    parser = argparse.ArgumentParser(
        prog="phenotrace",
        description="PhenoTrace: slide-level molecular-label prediction and tile-level "
                    "phenotype assignment for H&E WSIs. The bundled model, Pheno-MYCN, "
                    "predicts MYCN amplification in neuroblastoma.",
    )
    parser.add_argument("--version", action="version", version=f"phenotrace {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p_predict = sub.add_parser(
        "predict",
        help="Run the pretrained model on a slide's tile embeddings.",
        description="Run a trained PhenoTrace model (default: Pheno-MYCN) on one "
                    "slide's UNI tile embeddings ([n_tiles, 1024]).",
    )
    p_predict.add_argument(
        "--features", required=True,
        help="Path to the slide's tile embeddings (.pt or .npy), shape [n_tiles, 1024].")
    p_predict.add_argument(
        "--checkpoint", default=None,
        help="Path to a trained .ckpt (default: the bundled Pheno-MYCN weights).")
    p_predict.add_argument(
        "--device", default=None, help="'cuda' or 'cpu' (default: auto-detect).")
    p_predict.add_argument(
        "--output", default=None,
        help="Optional CSV path for the per-tile phenotype scores and attention.")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "predict":
        try:
            run_prediction(args.features, checkpoint=args.checkpoint,
                           device=args.device, output=args.output)
        except (FileNotFoundError, ValueError, TypeError) as err:
            print(f"phenotrace: error: {err}", file=sys.stderr)
            return 2
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
