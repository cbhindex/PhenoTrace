# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Fig. 2d: t-SNE map of representative tiles of the six phenotypic clusters.

Table top_df_proto_N.csv holds the representative tiles of cluster N+1, with 20
hand-crafted image features per tile. Points are coloured by cluster (matching the
Fig. 2f box borders) and drawn in a fixed-seed random order so no cluster is
systematically painted over another.

    python plot_prototype_tsne.py              # re-plot the stored embedding (default)
    python plot_prototype_tsne.py --recompute  # recompute the t-SNE from the tables

The default mode re-plots results/prototype_tsne_coordinates.csv, the embedding in
the manuscript. --recompute stacks the six tables, mean-imputes missing features
and runs t-SNE; the layout depends on the scikit-learn version, so it does not
match the published layout exactly (outputs get a _recomputed suffix).

Caveat: each table has its own 20 features (chosen per cluster); no feature is
shared by all six and about 72% of the stacked matrix is imputed, so the
separation reflects which features each table has, not morphology alone.

Inputs: results/prototype_tsne_coordinates.csv (default mode);
        $PHENOTRACE_ROOT/results/slide_inference/fold_9/images/top_df_proto_{0..5}.csv (--recompute)
Outputs (results/): prototype_tsne_scatter.pdf, or the _recomputed .pdf and .csv
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE


HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("PHENOTRACE_ROOT", "/path/to/project")) / "results/slide_inference/fold_9/images"
OUT_DIR = HERE / "results"
OUT_DIR.mkdir(exist_ok=True)
STORED_EMBEDDING = OUT_DIR / "prototype_tsne_coordinates.csv"

# top_df_proto_N holds the tiles of folder prototype_N, i.e. phenotypic cluster N+1.
CSV_BY_CLUSTER = {
    1: "top_df_proto_0.csv",
    2: "top_df_proto_1.csv",
    3: "top_df_proto_2.csv",
    4: "top_df_proto_3.csv",
    5: "top_df_proto_4.csv",
    6: "top_df_proto_5.csv",
}

# Cluster colours by cluster number: the Fig. 2f box-border colours.
CLUSTER_COLOURS = {
    1: "#64C29A",
    2: "#BDBCBD",
    3: "#F4715B",
    4: "#90D351",
    5: "#D96BBC",
    6: "#D9B283",
}


POINT_SIZE = 10          # marker area in points^2
POINT_ALPHA = 0.65
DRAW_ORDER_SEED = 0      # fixed seed: the shuffled draw order is reproducible


def plot(coordinates: pd.DataFrame, pdf_path: Path) -> None:
    """Scatter ``plot_x``/``plot_y`` coloured by ``cluster``.

    All points are drawn in one call, as edge-less circles, in a random order fixed by
    ``DRAW_ORDER_SEED``; drawing cluster by cluster would paint the last cluster on top
    wherever clusters overlap.
    """
    fig, ax = plt.subplots(figsize=(8.1, 5.6))
    order = np.random.default_rng(DRAW_ORDER_SEED).permutation(len(coordinates))
    shuffled = coordinates.iloc[order]
    ax.scatter(
        shuffled["plot_x"],
        shuffled["plot_y"],
        c=[CLUSTER_COLOURS[int(cluster)] for cluster in shuffled["cluster"]],
        s=POINT_SIZE,
        alpha=POINT_ALPHA,
        edgecolor="none",
        linewidth=0,
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="",
            markerfacecolor=CLUSTER_COLOURS[cluster],
            markeredgecolor="none",
            markeredgewidth=0,
            markersize=7,
            label=f"Cluster {cluster}",
        )
        for cluster in range(1, 7)
    ]

    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_frame_on(False)
    ax.margins(x=0.01, y=0.01)

    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=6,
        frameon=False,
        fontsize=8,
        handletextpad=0.6,
        columnspacing=1.4,
        borderaxespad=0.0,
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.10)
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {pdf_path}")


def recompute() -> pd.DataFrame:
    tables = []
    for cluster, filename in CSV_BY_CLUSTER.items():
        path = DATA_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing source CSV: {path}")
        df = pd.read_csv(path)
        df["cluster"] = cluster
        df["original_prototype"] = int(path.stem.rsplit("_", 1)[1])
        df["source_csv"] = filename
        tables.append(df)
    all_tiles = pd.concat(tables, ignore_index=True)

    feature_columns = all_tiles.select_dtypes(include=[np.number]).columns.tolist()
    feature_columns = [
        col for col in feature_columns if col not in {"cluster", "original_prototype"}
    ]
    x_imputed = SimpleImputer(strategy="mean").fit_transform(all_tiles[feature_columns])
    x_tsne = TSNE(n_components=2, random_state=42).fit_transform(x_imputed)
    x_plot = x_tsne.copy()
    x_plot[:, 1] *= -1          # orientation of the manuscript panel

    coordinates = pd.DataFrame(
        {
            "tsne_1": x_tsne[:, 0],
            "tsne_2": x_tsne[:, 1],
            "plot_x": x_plot[:, 0],
            "plot_y": x_plot[:, 1],
            "original_prototype": all_tiles["original_prototype"].to_numpy(),
            "source_csv": all_tiles["source_csv"].to_numpy(),
            "cluster": all_tiles["cluster"].to_numpy(),
        }
    )
    if "image_path" in all_tiles.columns:
        coordinates["image_path"] = all_tiles["image_path"].to_numpy()
    return coordinates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--recompute", action="store_true",
                        help="recompute the t-SNE from data/ (writes *_recomputed outputs)")
    args = parser.parse_args()

    if args.recompute:
        coordinates = recompute()
        coordinates.to_csv(OUT_DIR / "prototype_tsne_coordinates_recomputed.csv", index=False)
        print(f"Wrote {OUT_DIR / 'prototype_tsne_coordinates_recomputed.csv'}")
        plot(coordinates, OUT_DIR / "prototype_tsne_scatter_recomputed.pdf")
    else:
        coordinates = pd.read_csv(STORED_EMBEDDING)
        assert (coordinates["cluster"] == coordinates["original_prototype"] + 1).all(), \
            "stored embedding: cluster must equal original_prototype + 1"
        plot(coordinates, OUT_DIR / "prototype_tsne_scatter.pdf")


if __name__ == "__main__":
    main()
