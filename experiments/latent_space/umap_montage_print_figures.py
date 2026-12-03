# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
The two published tile-montage UMAPs at print size: cluster 3 (Fig. 4g) and
cluster 5 (the supplementary cluster-5 UMAP figure).

Same data, regression, UMAP (random_state=42), tile selection and panel geometry
as umap_montage_all_clusters.py; only the drawing size changes. The canvas is
8.0 x 6.4 in (the same aspect as the 15 x 12 in original) so text stays legible
after the figure is scaled to the page, markers are sized accordingly, the
scatter is vector and text is TrueType. In-figure annotations are not added by
this script. The layout depends on the UMAP and SciPy versions (it reproduces
with umap-learn 0.5.12 and SciPy 1.15).

Inputs ($PHENOTRACE_ROOT): results/slide_inference/fold_9/images/prototype_{2,4}/
    features/cell_info_updated.csv and patches/<class>/<idx>.png
Outputs (results/): component{3,5}_umap_tilemontage_tier2_printsize.pdf
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
matplotlib.rcParams["pdf.fonttype"] = 42        # keep text editable
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import ConnectionPatch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.cluster import KMeans
import umap

warnings.filterwarnings("ignore")

BASE = os.environ.get("PHENOTRACE_ROOT", "/path/to/project")
OUT  = os.path.join(os.path.dirname(__file__), "results")
os.makedirs(OUT, exist_ok=True)
NAN_THRESH = 0.50
N_PER_SIDE = 10                 # tiles per margin        (unchanged)
LEFT_Q, RIGHT_Q = 0.30, 0.70    # tile-selection rule     (unchanged)

# the two montages the manuscript actually uses; prototype_N is 0-indexed
COMPONENTS = {
    "component3": dict(proto=2, use_nuclei=True),   # C3 loose tumour    -> Fig 4g
    "component5": dict(proto=4, use_nuclei=True),   # C5 dense tumour    -> supplementary cluster-5 UMAP
}

# --- canvas ----------------------------------------------------------------
FIG_W, FIG_H = 8.0, 6.4         # 1.25 aspect, as the original 15 x 12
TILE_IN = 0.507                 # 0.95 in on the 15 in canvas, at the same scale
CX0, CY0, CW, CH = 0.18, 0.06, 0.62, 0.84       # axes rect, unchanged fractions
TILE_X = 0.012                  # tile-column inset, unchanged fraction

# --- type: set on the 8.0 in canvas, printed at x0.625 ---------------------
FS_TICK  = 8.8                  # -> 5.5 pt printed   (was ~2.3 pt)
FS_LABEL = 10.4                 # -> 6.5 pt printed   (was ~3.0 pt)
FS_CBAR  = 9.6                  # -> 6.0 pt printed   (was ~2.6 pt)

# --- mark sizes ------------------------------------------------------------
# The published panels use s=12 on a 15 in canvas placed at 0.525, i.e. a dot
# 1.14 pt across on the page. The equivalent on this 8.0 in canvas is
# s = 12 * 0.525^2 = 3.3. MK_SIZE is a little above that: 2.24 pt on the canvas,
# 1.40 pt printed, 1.23x the original diameter. Larger values (s >= 10) merge
# the dense island into a solid mass.
MK_SIZE  = 5.0                  # scatter marker area, points^2
MK_ALPHA = 0.65
# Rings scaled by the same 1.25x, so the ring-to-dot ratio stays what it is in
# the published panels (2.4x). s=30 -> 5.48 pt canvas, 3.4 pt printed.
RING_S, RING_LW = 30, 0.9       # callout ring on the selected tiles
FRAME_LW = 1.7                  # coloured frame around each margin tile
CONN_LW  = 0.55                 # connector lines


def proto_dir(proto):
    return os.path.join(BASE, f"results/slide_inference/fold_9/images/prototype_{proto}")


def tile_image_path(proto, idx):
    cls, rest = idx.split("|", 1)
    p = os.path.join(proto_dir(proto), "patches", cls, rest + ".png")
    return p if os.path.exists(p) else None


def informativeness(path, use_nuclei):
    """High for in-focus tiles; for tumour clusters also for nucleus-rich tiles."""
    g = mpimg.imread(path)[..., :3].mean(axis=2).astype(float)
    if g.max() > 1.0:
        g /= 255.0
    gy, gx = np.gradient(g)
    sharp = float((gx ** 2 + gy ** 2).mean())
    if use_nuclei:
        dark = float((g < 0.45).mean())
        return sharp * (dark + 0.05)
    return sharp


def embed_cluster(proto):
    """Reproduce the soft-label UMAP (identical to umap_montage_all_clusters)."""
    df = pd.read_csv(os.path.join(proto_dir(proto), "features/cell_info_updated.csv"), index_col=0)
    class_str = pd.Series(df.index).str.split("|", n=1, expand=True)[0].values
    y = (class_str == "class_1").astype(int)
    feat = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    am, nm = y == 1, y == 0
    feat = [c for c in feat
            if df.loc[am, c].isna().mean() <= NAN_THRESH
            and df.loc[nm, c].isna().mean() <= NAN_THRESH
            and df[c].std() > 1e-9]
    X = StandardScaler().fit_transform(
        SimpleImputer(strategy="median").fit_transform(df[feat].values.astype(float)))
    lr = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, solver="lbfgs").fit(X, y)
    soft = lr.predict_proba(X)[:, 1]
    emb = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1,
                    random_state=42, verbose=False).fit_transform(X)
    return df, class_str, soft, emb


def pick(side, emb, df, proto, use_nuclei):
    """The same 20 tiles the published panel shows — rule and seeds unchanged."""
    u1 = emb[:, 0]
    lo, hi = np.quantile(u1, LEFT_Q), np.quantile(u1, RIGHT_Q)
    cand = np.where(u1 <= lo)[0] if side == "L" else np.where(u1 >= hi)[0]
    cand = np.array([p for p in cand if tile_image_path(proto, df.index[p]) is not None])
    k = min(N_PER_SIDE, len(cand))
    km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(emb[cand])
    chosen = []
    for c in range(k):
        members = cand[km.labels_ == c]
        d = np.linalg.norm(emb[members] - km.cluster_centers_[c], axis=1)
        nearest = members[np.argsort(d)[:20]]
        best = max(nearest, key=lambda p: informativeness(tile_image_path(proto, df.index[p]), use_nuclei))
        chosen.append(int(best))
    return chosen


def render(comp, cfg):
    proto, use_nuclei = cfg["proto"], cfg["use_nuclei"]
    df, class_str, soft, emb = embed_cluster(proto)
    u1, u2 = emb[:, 0], emb[:, 1]
    sel = {"L": pick("L", emb, df, proto, use_nuclei),
           "R": pick("R", emb, df, proto, use_nuclei)}
    print(f"{comp} (prototype_{proto}): {len(df)} tiles; "
          f"L={len(sel['L'])}, R={len(sel['R'])} margin tiles")

    twf, thf = TILE_IN / FIG_W, TILE_IN / FIG_H

    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([CX0, CY0, CW, CH])
    sc = ax.scatter(u1, u2, c=soft, cmap="RdBu_r", vmin=0, vmax=1,
                    s=MK_SIZE, alpha=MK_ALPHA, linewidths=0, rasterized=False)
    ax.set_xlabel("UMAP 1", fontsize=FS_LABEL, labelpad=3)
    ax.set_ylabel("UMAP 2", fontsize=FS_LABEL, labelpad=3)
    ax.tick_params(labelsize=FS_TICK, length=2.5, width=0.6, pad=2)
    for sp in ax.spines.values():
        sp.set_linewidth(0.7)

    cax = fig.add_axes([CX0, CY0 + CH + 0.015, CW, 0.018])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.outline.set_linewidth(0.7)
    # the ramp stays raster; savefig at 600 dpi below keeps it smooth
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["0 (non-amp)", "0.5", "1 (MYCN-amp)"], fontsize=FS_CBAR)
    cb.ax.xaxis.set_ticks_position("top")
    cb.ax.xaxis.set_label_position("top")
    cb.ax.tick_params(length=2, width=0.6, pad=1.5)
    cb.set_label("P(MYCN-amp) soft label", fontsize=FS_CBAR, labelpad=3)

    def place(side, x_left):
        pts = sorted(sel[side], key=lambda p: u2[p], reverse=True)      # top -> bottom
        n = len(pts)
        top, bot = CY0 + CH - thf, CY0
        ys = np.linspace(top, bot, n) if n > 1 else [(top + bot) / 2]
        for kk, p in enumerate(pts):
            a = fig.add_axes([x_left, ys[kk], twf, thf])
            a.imshow(mpimg.imread(tile_image_path(proto, df.index[p])))
            a.set_xticks([]); a.set_yticks([])
            col = plt.cm.RdBu_r(float(soft[p]))
            for sp in a.spines.values():
                sp.set_edgecolor(col); sp.set_linewidth(FRAME_LW)
            ax.scatter([u1[p]], [u2[p]], s=RING_S, facecolors="none",
                       edgecolors="black", linewidths=RING_LW, zorder=6)
            anchor = (1.0, 0.5) if side == "L" else (0.0, 0.5)
            con = ConnectionPatch(xyA=anchor, coordsA=a.transAxes,
                                  xyB=(u1[p], u2[p]), coordsB=ax.transData,
                                  color="0.45", lw=CONN_LW, alpha=0.8, zorder=2)
            con.set_clip_on(False)
            fig.add_artist(con)

    place("L", TILE_X)
    place("R", 1 - TILE_X - twf)

    name = f"{comp}_umap_tilemontage_tier2_printsize.pdf"
    fig.savefig(os.path.join(OUT, name), format="pdf", dpi=600)  # dpi hits raster only
    plt.close(fig)
    print(f"  wrote results/{name}")


if __name__ == "__main__":
    for comp, cfg in COMPONENTS.items():
        render(comp, cfg)
    print("Done.")
