# PhenoTrace — Pheno-MYCN analyses.
# Author:  Dr Binghao Chai  (https://bhchai.com/, https://github.com/cbhindex)
# License: GPL-3.0 (see the LICENSE file at the repository root).
#
"""
Fig. 3: slide-level clustering by phenotype composition, with a gallery card for
each of the five slide clusters (representative slide and tiles, composition,
MYCN rate, sample type and per-slide overall survival).

Clustering is the same as in plot_clustermap.py: drop cluster 1 (paucicellular
tissue) and cluster 4 (technical artefact), renormalise the four tumour-associated
phenotypes, log10(clip[1e-3, 1]), z-score, then Euclidean distance + Ward linkage
with optimal leaf ordering, cut into five clusters (a sixth cluster would only
split off a single slide).

The representative slides and tiles were selected by a specialist paediatric
pathologist from the model's highest-scoring tiles. They identify patient
samples, so they are read from a local, git-ignored file,
data/gallery_selection.json (format: see load_gallery_selection below).

Inputs:
    ../gmm_responsibility/results/per_slide_stats.csv
    ../survival_analysis/data/survival_per_slide.csv
    $PHENOTRACE_ROOT/results/slide_inference/fold_9/pt_outputs/   per-tile scores
    $PHENOTRACE_ROOT/data/wsi_embeddings/uni_feats/h5_files/      tile coordinates
    $PHENOTRACE_WSI_DIR/<slide>.svs        whole-slide images (default $PHENOTRACE_ROOT/source_wsi)
Outputs (results/):
    cluster_gallery.pdf, cluster_gallery_preview.png, cluster_gallery_images.csv
    (slide, heatmap row, tile location and phenotype scores of every image shown)

Run:  python plot_cluster_gallery.py
"""
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, set_link_color_palette
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
import seaborn as sns
VLAG = sns.color_palette("vlag", as_cmap=True)
from PIL import PngImagePlugin
PngImagePlugin.MAX_TEXT_CHUNK = 100 * 1024 * 1024

HERE   = os.path.dirname(os.path.abspath(__file__))
ROOT   = os.environ.get("PHENOTRACE_ROOT", "/path/to/project")
IN_CSV = os.path.join(HERE, "..", "gmm_responsibility", "results", "per_slide_stats.csv")
SURV_CSV = os.path.join(HERE, "..", "survival_analysis", "data", "survival_per_slide.csv")
PT_DIR = os.path.join(ROOT, "results/slide_inference/fold_9/pt_outputs")
H5_DIR = os.path.join(ROOT, "data/wsi_embeddings/uni_feats/h5_files")
SVS_DIR = os.environ.get("PHENOTRACE_WSI_DIR", os.path.join(ROOT, "source_wsi"))
SELECTION_JSON = os.path.join(HERE, "data", "gallery_selection.json")
OUT_DIR = os.path.join(HERE, "results")
GAL = os.path.join(OUT_DIR, "cluster_gallery")
os.makedirs(GAL, exist_ok=True)

KEEP = ["mean_c2", "mean_c3", "mean_c5", "mean_c6"]
LOG_FLOOR, K, PS, N_TILES, THUMB_PX = 1e-3, 5, 224, 3, 900
C_NON, C_AMP = "#4F74C8", "#D94F3D"
SAMPLE_COLORS = {"primary diagnosis": "#1B9E77", "current relapse": "#7570B3"}
CL_COLORS = ["#D95F02", "#E6AB02", "#66A61E", "#1B9E9E", "#E7298A"]   # 5 clusters top->bottom (C5 not the relapse purple)
# Colours for the four tumour phenotypes (haemorrhagic necrosis / loose tumour / dense tumour / acellular necrosis).
# Chosen to stay clear of the categorical colours already in use — in particular NOT
# purple (would clash with the relapse strip) and a darker steel-blue for dense (clear
# of the MYCN- blue): eosin rose, sienna, steel-blue, blood maroon.
# Short forms of the Fig. 2e pathology labels (cluster 2 haemorrhagic necrosis with residual
# tumour cells; 3 loose tumour with admixed tissue; 5 dense tumour morphology; 6 acellular necrosis).
PHENO_NAMES = ["haemorrhagic necrosis", "loose tumour", "dense tumour", "acellular necrosis"]
PHENO_LABELS = ["Haemorrhagic necrosis", "Loose tumour", "Dense tumour", "Acellular necrosis"]
PHENO_COLORS = ["#E8A5A0", "#9C6B4F", "#34618E", "#7D1F2B"]

# per cluster: title, interpretation.
# Names/text follow the mean z-scores (relative enrichment), which is what the
# clustering acts on — not absolute composition (all clusters are dense-tumour
# dominant; these labels flag what each is enriched FOR relative to the cohort).
CLUSTER_INFO = {
    1: ("Haemorrhagic & necrotic",
        "Highest relative enrichment for haemorrhage (blood)\n"
        "and necrosis in the cohort. Strongly enriched for\n"
        "MYCN amplification and almost entirely primary diagnosis;\n"
        "the tissue destruction signature of aggressive disease."),
    2: ("Necrotic",
        "Appreciable necrosis, with a little haemorrhage,\n"
        "within otherwise dense tumour. Still enriched for\n"
        "MYCN, extending the link between necrosis and\n"
        "MYCN to a broader group of slides."),
    # Cluster 3-5 texts follow the pathologist's whole-slide review of each cluster.
    3: ("Dense tumour",
        "The most solidly dense, highly cellular\n"
        "tumour parenchyma, with little necrosis or\n"
        "haemorrhage. MYCN sits at baseline,\n"
        "split evenly between primary and relapse."),
    4: ("Mixed tumour",
        "The cohort's most balanced, average-composition group:\n"
        "dense and loose tumour in similar shares, midway between\n"
        "the dense- and loose-tumour groups and sharing features\n"
        "of both; mostly seen in relapse cases. MYCN sits at\n"
        "baseline, so composition here does not track amplification."),
    5: ("Loose tumour, with differentiation",
        "The loosest, least cellular tumour of the baseline groups,\n"
        "set in pale, matrix-rich tissue (fibrous and spindle-cell\n"
        "stroma, bone marrow), with ganglion-like cells and other\n"
        "features of differentiation. Mostly relapse (73%),\n"
        "with MYCN at baseline."),
}

def load_gallery_selection(path=SELECTION_JSON):
    """Read the representative slides, tiles and overview crops for the gallery.

    The file is local and git-ignored because slide names identify patient
    samples. Expected JSON (made-up example; keys are the slide clusters 1-5):

        {"representative_slides": {"1": "SLIDE_A", "2": "SLIDE_B", ...},
         "representative_tiles":  {"1": [[18000, 47000, 6], [20500, 47700, 6], [17200, 47200, 6]], ...},
         "overview_box":          {"4": [59000, 6700, 71900, 16700]}}

    Each tile is [x, y, phenotypic cluster]: the level-0 top-left corner of a
    224-px uni_feats patch on that slide and the cluster (1-6) it illustrates;
    three tiles per slide cluster. overview_box optionally crops a slide
    overview to [x0, y0, x1, y1] (level 0); otherwise it is cropped to tissue.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Create it with the representative slides and tiles "
            f"for each slide cluster; see load_gallery_selection() for the format.")
    with open(path) as fh:
        sel = json.load(fh)
    slides = {int(k): v for k, v in sel["representative_slides"].items()}
    tiles = {int(k): [tuple(t) for t in v] for k, v in sel["representative_tiles"].items()}
    boxes = {int(k): tuple(v) for k, v in sel.get("overview_box", {}).items()}
    return slides, tiles, boxes


REPRESENTATIVE_SLIDES, REPRESENTATIVE_TILES, OVERVIEW_BOX = load_gallery_selection()

GROUPS = [("MYCN enriched", (1, 2)),
          ("MYCN baseline", (3, 5))]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "font.size": 8, "axes.linewidth": 0.6,
})
FIG_W, FIG_H = 8.27, 11.69


# ── clustering ────────────────────────────────────────────────────────────────
def cluster():
    df = pd.read_csv(IN_CSV).reset_index(drop=True)
    slides = df["slide"].values
    y = df["label"].values.astype(int)
    st = (df["slide"].str.split(".").str[-1]
          .str.replace("curent", "current", regex=False).values)
    Xc = df[KEEP].values.astype(float); Xc = Xc / Xc.sum(1, keepdims=True)
    Xlz = StandardScaler().fit_transform(np.log10(np.clip(Xc, LOG_FLOOR, 1)))
    link = linkage(pdist(Xlz, "euclidean"), "ward", optimal_ordering=True)
    order = dendrogram(link, no_plot=True)["leaves"]
    raw = fcluster(link, K, "maxclust")
    remap, nxt = {}, 1
    for i in order:
        if raw[i] not in remap:
            remap[raw[i]] = nxt; nxt += 1
    clab = np.array([remap[c] for c in raw])
    return df, slides, y, st, Xc, Xlz, link, order, clab


def cluster_meta(slides, y, st, Xc, Xlz, order, clab):
    pos = {s: p for p, s in enumerate(order)}
    meta = {}
    for k in range(1, K + 1):
        m = clab == k
        idxs = np.where(m)[0]
        rep_i = int(np.where(slides == REPRESENTATIVE_SLIDES[k])[0][0])
        assert clab[rep_i] == k, f"representative slide of cluster {k} is not in cluster {k}"
        rows = sorted(pos[i] for i in idxs)
        name, text = CLUSTER_INFO[k]
        meta[k] = dict(n=int(m.sum()), rows=(rows[0], rows[-1]),
                       amp=float(y[m].mean()), primary=float((st[m] == "primary diagnosis").mean()),
                       comp=(Xc[m].mean(0) * 100), zmean=Xlz[m].mean(0), rep=slides[rep_i],
                       rep_row=pos[rep_i], name=name, text=text, tiles=REPRESENTATIVE_TILES[k])
    return meta


# ── overall-survival (per slide) attached to each cluster ──────────────────────
def km_step(times, events, tmax):
    """Kaplan-Meier step curve (x days, y survival prob) up to tmax."""
    t = np.asarray(times, float); e = np.asarray(events, float)
    o = np.argsort(t); t, e = t[o], e[o]
    xs, ys, surv = [0.0], [1.0], 1.0
    for et in np.unique(t[e == 1]):                          # step(where="post") handles the risers
        surv *= 1 - ((t == et) & (e == 1)).sum() / (t >= et).sum()
        xs.append(et); ys.append(surv)
    xs.append(tmax); ys.append(surv)
    return np.array(xs), np.array(ys)


def km_median(times, events):
    x, yv = km_step(times, events, np.max(times))
    below = np.where(yv <= 0.5)[0]
    return x[below[0]] if len(below) else np.inf


def attach_survival(meta, slides, clab):
    """Join overall survival to clusters at the slide level, the unit of the clustering
    and of the survival analyses in survival_analysis/ (a patient's slides share one OS
    time, so a multi-slide patient enters once per slide), and store the per-cluster KM
    curve + median OS in meta. Returns (tmax, cohort_x, cohort_y)."""
    surv = pd.read_csv(SURV_CSV)[["slide_name", "patient_id", "OS_time_days", "event"]]
    cl = (pd.DataFrame({"slide": slides, "cluster": clab})
          .merge(surv, left_on="slide", right_on="slide_name", how="left")
          .dropna(subset=["OS_time_days"]))
    tmax = float(cl.OS_time_days.max())
    cohort_x, cohort_y = km_step(cl.OS_time_days, cl.event, tmax)
    for k in range(1, K + 1):
        sk = cl[cl.cluster == k]
        meta[k]["km"] = km_step(sk.OS_time_days, sk.event, tmax)
        med = km_median(sk.OS_time_days, sk.event)
        meta[k]["os_median_mo"] = med / 30.44 if np.isfinite(med) else np.inf
        meta[k]["n_os"] = int(len(sk)); meta[k]["n_evt"] = int(sk.event.sum())
        meta[k]["n_pat"] = int(sk.patient_id.nunique())
    return tmax, cohort_x, cohort_y


# ── gallery extraction ────────────────────────────────────────────────────────
def extract_gallery(meta):
    """Cache each cluster's representative-slide overview and tiles; re-extracted
    whenever REPRESENTATIVE_SLIDES or REPRESENTATIVE_TILES change."""
    import json
    manifest = {str(k): [mt["rep"], [list(t) for t in mt["tiles"]], list(OVERVIEW_BOX.get(k, [])), THUMB_PX]
                for k, mt in meta.items()}
    mpath = os.path.join(GAL, "manifest.json")
    have = os.path.exists(mpath) and json.load(open(mpath)) == manifest and \
        all(os.path.exists(os.path.join(GAL, f"C{k}_thumb.png")) for k in meta) and \
        all(os.path.exists(os.path.join(GAL, f"C{k}_tile{t}.png")) for k in meta for t in range(N_TILES))
    if have:
        print("  gallery cached; skipping extraction"); return
    for k, mt in meta.items():
        assert len(mt["tiles"]) == N_TILES, f"cluster {k}: REPRESENTATIVE_TILES needs {N_TILES} tiles"
    import torch, h5py, openslide, cv2
    from scipy import ndimage

    def tissue_box(th):
        # bounding box of the stained tissue: per-slide Otsu threshold on (median-blurred)
        # saturation, keeping only bright pink/purple components (drops slide-label ink,
        # pen marks and dark debris) that are at least 3% of the largest piece.
        rgb = np.asarray(th); hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        sat = cv2.medianBlur(hsv[..., 1], 7)
        otsu, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        lbl, num = ndimage.label(sat > max(3, otsu))
        if not num:
            return (0, 0) + th.size
        ids = np.arange(1, num + 1)
        size = ndimage.sum(np.ones_like(sat), lbl, ids)
        ok = (ndimage.mean(hsv[..., 2], lbl, ids) >= 170) & \
             (ndimage.median(hsv[..., 0], lbl, ids) >= 110) & (ndimage.median(hsv[..., 0], lbl, ids) <= 180)
        size = np.where(ok, size, 0) if ok.any() else size
        ys, xs = np.where(np.isin(lbl, ids[size > 0.03 * size.max()]))
        p = int(0.03 * max(xs.max() - xs.min(), ys.max() - ys.min())) + 4
        return (max(0, xs.min() - p), max(0, ys.min() - p),
                min(th.size[0], xs.max() + p), min(th.size[1], ys.max() + p))

    for k, mt in meta.items():
        s = mt["rep"]
        svs = openslide.OpenSlide(os.path.join(SVS_DIR, s + ".svs"))
        if k in OVERVIEW_BOX:                       # one section of a multi-section slide
            x0, y0, x1, y1 = OVERVIEW_BOX[k]; p = int(0.05 * max(x1 - x0, y1 - y0))
            x0, y0 = max(0, x0 - p), max(0, y0 - p)
            x1, y1 = min(svs.dimensions[0], x1 + p), min(svs.dimensions[1], y1 + p)
            lv = svs.get_best_level_for_downsample(max(x1 - x0, y1 - y0) / 2200)
            ds = svs.level_downsamples[lv]
            th = svs.read_region((x0, y0), lv, (int((x1 - x0) / ds), int((y1 - y0) / ds))).convert("RGB")
            th.thumbnail((2200, 2200))
        else:
            th = svs.get_thumbnail((2200, 2200)).convert("RGB")
            th = th.crop(tissue_box(th))
        th.thumbnail((THUMB_PX, THUMB_PX))           # ~1000 ppi at its printed size; embedded as is
        th.info.pop("icc_profile", None); th.save(os.path.join(GAL, f"C{k}_thumb.png"))
        resp = torch.load(os.path.join(PT_DIR, s + "_gmm.pt"),
                          map_location="cpu", weights_only=False)[0].numpy()
        with h5py.File(os.path.join(H5_DIR, s + ".h5"), "r") as f:
            co = f["coords"][:]
        assert len(co) == len(resp), f"{s}: coords / model outputs differ in length"
        for t, (x, yy, ph) in enumerate(mt["tiles"]):
            i = np.where((co[:, 0] == x) & (co[:, 1] == yy))[0]
            assert len(i) >= 1, f"C{k} tile {t}: ({x}, {yy}) is not a model patch of {s}"
            im = svs.read_region((int(x), int(yy)), 0, (PS, PS)).convert("RGB")
            im.info.pop("icc_profile", None); im.save(os.path.join(GAL, f"C{k}_tile{t}.png"))
            print(f"  C{k} tile{t}: ({x}, {yy}) GMM{ph} score {resp[i[0], ph - 1]:.3f}, "
                  f"top phenotype GMM{resp[i[0]].argmax() + 1}")
        svs.close()
        print(f"  extracted C{k}: {s[:32]} (thumb + {N_TILES} tiles)")
    json.dump(manifest, open(mpath, "w"), indent=1)


# ── figure ────────────────────────────────────────────────────────────────────
# Three zones, left -> right:  representative WSI + H&E tiles  |  clustermap
# (MYCN/sample strips + heatmap + coloured dendrogram)  |  per-cluster interpretation.
# Each cluster's WSI carries an arrow to its exact row in the heatmap.
def build(df, slides, y, st, Xc, Xlz, link, order, clab, meta, km_ctx):
    tmax, cohort_x, cohort_y = km_ctx
    n = len(order)
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ov = fig.add_axes([0, 0, 1, 1]); ov.axis("off"); ov.set_xlim(0, 1); ov.set_ylim(0, 1)
    B, T = 0.055, 0.918; H = T - B
    card_h = H / K

    def yf(row):
        return T - (row + 0.5) / n * H

    def place_img(path, box, edge=None):
        bx, by, bw, bh = box
        im = plt.imread(path); a = im.shape[1] / im.shape[0]
        boxA = (bw * FIG_W) / (bh * FIG_H)
        fw, fh = (bw, bw * FIG_W / (a * FIG_H)) if a >= boxA else (bh * FIG_H * a / FIG_W, bh)
        ax = fig.add_axes([bx + (bw - fw) / 2, by + (bh - fh) / 2, fw, fh])
        ax.imshow(im, interpolation="none"); ax.set_xticks([]); ax.set_yticks([])   # embed at native resolution
        for sp in ax.spines.values():
            sp.set_visible(edge is not None)
            if edge:
                sp.set_color(edge); sp.set_linewidth(1.1)
        return [bx + (bw - fw) / 2, by + (bh - fh) / 2, fw, fh]

    # ---- zone geometry (figure fractions) ----
    IMG_X0 = 0.016                       # left edge of the tile row
    TS = 0.082                           # tile square side (fig-width frac)
    TH = TS * FIG_W / FIG_H              # square in fig-height frac
    TGAP = 0.006
    WSI_X, WSI_W = 0.300, 0.098          # WSI thumbnail (adjacent to heatmap; carries the arrow)
    STRIP_W = 0.011
    MYCN_X = 0.436                       # arrow lands on the MYCN strip
    SAMP_X = MYCN_X + STRIP_W
    HX0, HW = SAMP_X + STRIP_W + 0.002, 0.100
    DX0, DW = HX0 + HW + 0.004, 0.048    # dendrogram on the right of the heatmap
    BR_X = DX0 + DW + 0.007              # group-bracket line
    TX = 0.640                           # interpretation text zone

    # ---- middle: MYCN + sample strips (thin white line between rows; label on top) ----
    def strip(x, colours, label):
        # one vector rectangle per slide row, so each cell has exactly its slide's colour and
        # lines up with the heatmap row (a 189 x 1 raster gets resampled and smears rows)
        ax = fig.add_axes([x, B, STRIP_W, H])
        for r, c in enumerate(np.array(colours)[order]):
            ax.add_patch(Rectangle((-0.5, r - 0.5), 1.0, 1.0, facecolor=c, edgecolor="none"))
        ax.hlines(np.arange(n - 1) + 0.5, -0.5, 0.5, color="white", lw=0.35)
        ax.set_xlim(-0.5, 0.5); ax.set_ylim(n - 0.5, -0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.xaxis.set_label_position("top")
        ax.set_xlabel(label, fontsize=6.5, rotation=90, labelpad=3, va="bottom")
    mycn_c = np.array([(np.array([0.85, 0.31, 0.24]) if v else np.array([0.31, 0.45, 0.78])) for v in y])
    samp_c = np.array([tuple(int(SAMPLE_COLORS[s][i:i+2], 16)/255 for i in (1, 3, 5)) for s in st])
    strip(MYCN_X, mycn_c, "MYCN")
    strip(SAMP_X, samp_c, "sample")

    # ---- middle: heatmap (column labels on top so they are not clipped) ----
    axh = fig.add_axes([HX0, B, HW, H])
    axh.imshow(Xlz[order], aspect="auto", cmap=VLAG, vmin=-2.5, vmax=2.5, origin="upper",
               interpolation="nearest", extent=[0, 4, n - 0.5, -0.5])
    axh.set_yticks([]); axh.set_xticks(np.arange(4) + 0.5)
    axh.xaxis.set_ticks_position("top")
    axh.set_xticklabels(PHENO_LABELS, fontsize=6.8, rotation=45, va="bottom", ha="left",
                        rotation_mode="anchor")   # one line per label, 45 deg
    axh.tick_params(length=0)
    for sp in axh.spines.values():
        sp.set_linewidth(0.6)

    # ---- middle: dendrogram (right of heatmap), coloured by the 5-cluster cut ----
    t = (link[-(K-1), 2] + link[-K, 2]) / 2
    set_link_color_palette(list(CL_COLORS))
    dd = dendrogram(link, no_plot=True, color_threshold=t, above_threshold_color="#BBBBBB")
    set_link_color_palette(None)
    axd = fig.add_axes([DX0, B, DW, H]); axd.axis("off")
    dmax = max(max(seg) for seg in dd["dcoord"])
    for xs, ys, cc in zip(dd["dcoord"], dd["icoord"], dd["color_list"]):
        axd.plot([d / dmax for d in xs], [(v - 5.0) / 10.0 for v in ys], color=cc, lw=0.7)
    axd.set_xlim(-0.02, 1.05); axd.set_ylim(n - 0.5, -0.5)

    # ---- colourbar + legend (top-left, above the image zone) ----
    axc = fig.add_axes([0.030, 0.948, 0.05, 0.008])
    axc.imshow(np.linspace(-2.5, 2.5, 100)[None, :], aspect="auto", cmap=VLAG)
    axc.set_yticks([]); axc.set_xticks([0, 49.5, 99]); axc.set_xticklabels(["-2.5", "0", "2.5"], fontsize=6)
    axc.tick_params(length=1.5); axc.set_title("z-score", fontsize=6.5, pad=2)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc=C_AMP, label="MYCN+"), Patch(fc=C_NON, label="MYCN−"),
                        Patch(fc=SAMPLE_COLORS["primary diagnosis"], label="primary"),
                        Patch(fc=SAMPLE_COLORS["current relapse"], label="relapse")],
               loc="upper left", bbox_to_anchor=(0.105, 0.968), frameon=False,
               fontsize=6.5, ncol=2, handlelength=1.0, columnspacing=1.0, handleheight=1.0)

    # ---- group brackets (right of dendrogram), spanning the heatmap row ranges ----
    def band_top(row): return T - row / n * H
    for label, (ka, kb) in GROUPS:
        ytop = band_top(meta[ka]["rows"][0])
        ybot = band_top(meta[kb]["rows"][1] + 1)
        ov.plot([BR_X, BR_X], [ybot + 0.002, ytop - 0.002], color="#555", lw=1.0)
        ov.plot([BR_X - 0.005, BR_X], [ytop - 0.002, ytop - 0.002], color="#555", lw=1.0)
        ov.plot([BR_X - 0.005, BR_X], [ybot + 0.002, ybot + 0.002], color="#555", lw=1.0)
        fig.text(BR_X + 0.009, (ytop + ybot) / 2, label, fontsize=6.8, rotation=90,
                 va="center", ha="center", fontweight="bold", color="#333")

    # ---- shared phenotype legend for the composition + enrichment charts ----
    HDR_FS = 8.5                                            # zone headers: bold, same size everywhere
    fig.text(TX + 0.012, 0.968, "Tumour phenotype", fontsize=HDR_FS, fontweight="bold",
             va="center", color="#1a1a1a")
    for j, (nm, cc) in enumerate(zip(PHENO_NAMES, PHENO_COLORS)):   # 2 x 2 grid (long names)
        lx = TX + 0.012 + (j % 2) * 0.160; ly = 0.9555 - (j // 2) * 0.0125
        ov.add_patch(Rectangle((lx, ly - 0.004), 0.010, 0.008, color=cc, clip_on=False))
        fig.text(lx + 0.013, ly, nm, fontsize=6.2, va="center", color="#1a1a1a")

    # ---- column headers for the left image zone (just above the first cluster's images) ----
    fig.text(IMG_X0 + 1.5 * TS + TGAP, 0.897, "Representative tiles", fontsize=HDR_FS,
             fontweight="bold", va="bottom", ha="center", color="#1a1a1a")
    fig.text(WSI_X + WSI_W / 2, 0.897, "Representative slide", fontsize=HDR_FS,
             fontweight="bold", va="bottom", ha="center", color="#1a1a1a")

    # ---- compact per-cluster "schema" glyphs ----
    cohort_amp = float(y.mean())

    def donut(box, fracs):                                    # phenotype composition (part-to-whole)
        ax = fig.add_axes(box); ax.set_aspect("equal")
        ax.pie(fracs, colors=PHENO_COLORS, startangle=90, counterclock=False,
               wedgeprops=dict(width=0.42, edgecolor="white", linewidth=0.5))

    def bullet(box, value, baseline, color):                 # MYCN-amp rate vs cohort baseline
        ax = fig.add_axes(box)
        ax.barh(0, 1.0, height=0.6, color="#ECECEC")
        ax.barh(0, value, height=0.6, color=color)
        ax.plot([baseline, baseline], [-0.5, 0.5], color="#222", lw=1.1)
        ax.set_xlim(0, 1); ax.set_ylim(-0.7, 0.7); ax.axis("off")

    def splitbar(box, primary):                              # primary vs relapse split
        ax = fig.add_axes(box)
        ax.barh(0, primary, height=0.6, color=SAMPLE_COLORS["primary diagnosis"])
        ax.barh(0, 1 - primary, left=primary, height=0.6, color=SAMPLE_COLORS["current relapse"])
        ax.set_xlim(0, 1); ax.set_ylim(-0.7, 0.7); ax.axis("off")

    def zprofile(box, zvals):                                # relative enrichment (the clustering signal)
        ax = fig.add_axes(box)
        yy = np.arange(4)[::-1]
        ax.barh(yy, zvals, height=0.72, color=PHENO_COLORS)
        ax.axvline(0, color="#666", lw=0.5)
        ax.set_xlim(-4, 4); ax.set_ylim(-0.7, 3.7); ax.axis("off")

    def kmcurve(box, km, color):                             # overall survival vs cohort (grey)
        ax = fig.add_axes(box)
        ax.step(cohort_x, cohort_y, where="post", color="#C4C4C4", lw=0.7)
        ax.step(km[0], km[1], where="post", color=color, lw=1.2)
        ax.axhline(0.5, color="#888", lw=0.4, ls=(0, (2, 2)))
        ax.set_xlim(0, tmax); ax.set_ylim(0, 1.03)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([]); ax.set_yticks([])

    # ---- per cluster: LEFT images (+ arrow to row)  and  RIGHT interpretation ----
    for k in range(1, K + 1):
        mt = meta[k]; col = CL_COLORS[k-1]
        top = T - (k - 1) * card_h; bot = top - card_h
        comp = mt["comp"]
        imh = card_h - 0.050; iy = bot + 0.026

        # LEFT: representative H&E tiles (row) + representative WSI (adjacent to heatmap)
        tile_iy = iy + (imh - TH) / 2
        for tt in range(N_TILES):
            p = os.path.join(GAL, f"C{k}_tile{tt}.png")
            if os.path.exists(p):
                place_img(p, [IMG_X0 + tt * (TS + TGAP), tile_iy, TS, TH], edge=col)
        wbox = place_img(os.path.join(GAL, f"C{k}_thumb.png"), [WSI_X, iy, WSI_W, imh])
        # arrow: WSI -> its exact row on the MYCN strip
        arr = FancyArrowPatch((wbox[0] + wbox[2] + 0.002, wbox[1] + wbox[3] / 2),
                              (MYCN_X - 0.001, yf(mt["rep_row"])),
                              arrowstyle="-|>", mutation_scale=7, lw=0.8,
                              color=col, shrinkA=1, shrinkB=1, clip_on=False)
        ov.add_patch(arr)

        # RIGHT: colour chip + descriptive title + stats + interpretation + composition
        ov.add_patch(Rectangle((TX, top - 0.016), 0.007, 0.013, color=col, clip_on=False))
        fig.text(TX + 0.012, top - 0.006, mt["name"], fontsize=9.5, fontweight="bold",
                 color=col, va="top")
        fig.text(TX + 0.012, top - 0.026,
                 f"n = {mt['n']}   {mt['amp']*100:.0f}% MYCN amplified   {mt['primary']*100:.0f}% primary",
                 fontsize=7, va="top", color="#222")
        fig.text(TX + 0.012, top - 0.040, mt["text"], fontsize=6.8, va="top", color="#333",
                 linespacing=1.4)

        # ---- schema row (5 even slots): composition | survival | MYCN | sample | enrichment
        cy = bot + 0.038
        cap = cy + 0.024
        valy = cy - 0.026
        x0 = TX + 0.012; step = 0.068
        cen = [x0 + (i + 0.5) * step for i in range(5)]
        CAPFS, CAPC = 5.6, "#1a1a1a"
        # 1 composition donut
        donut([cen[0] - 0.024, cy - 0.017, 0.048, 0.034], comp)
        fig.text(cen[0], cap, "composition", fontsize=CAPFS, ha="center", color=CAPC)
        # 2 overall survival (coloured = cluster, grey = cohort) + median OS length
        kmcurve([cen[1] - 0.028, cy - 0.018, 0.056, 0.037], mt["km"], col)
        fig.text(cen[1], cap, "survival", fontsize=CAPFS, ha="center", color=CAPC)
        med = mt["os_median_mo"]
        fig.text(cen[1], valy, ("median n.r." if not np.isfinite(med) else f"median {med:.0f} mo"),
                 fontsize=5.4, ha="center", color="#1a1a1a", fontweight="bold")
        # 3 MYCN-amp bullet vs cohort tick
        bullet([cen[2] - 0.030, cy - 0.007, 0.060, 0.015], mt["amp"], cohort_amp, col)
        fig.text(cen[2], cap, "MYCN amp", fontsize=CAPFS, ha="center", color=CAPC)
        # 4 primary : relapse split
        splitbar([cen[3] - 0.028, cy - 0.007, 0.056, 0.015], mt["primary"])
        fig.text(cen[3], cap, "primary : relapse", fontsize=5.2, ha="center", color=CAPC)
        # 5 z-score enrichment profile (phenotype order, matching the legend)
        zprofile([cen[4] - 0.024, cy - 0.018, 0.048, 0.037], mt["zmean"])
        fig.text(cen[4], cap, "enrichment", fontsize=CAPFS, ha="center", color=CAPC)

    fig.savefig(os.path.join(OUT_DIR, "cluster_gallery.pdf"), dpi=600)   # rasters (tiles, thumbnails) at print resolution
    fig.savefig(os.path.join(OUT_DIR, "cluster_gallery_preview.png"), dpi=150)
    plt.close(fig)
    print("  saved cluster_gallery.pdf + cluster_gallery_preview.png")


def write_image_table(meta):
    """results/cluster_gallery_images.csv: where every image in the figure comes from."""
    import torch, h5py
    rows = []
    for k, mt in meta.items():
        s = mt["rep"]
        rows.append(dict(fig3_cluster=k, cluster_name=mt["name"], image="representative slide (overview)",
                         slide_id=s, heatmap_row=mt["rep_row"] + 1))
        resp = torch.load(os.path.join(PT_DIR, s + "_gmm.pt"), map_location="cpu", weights_only=False)[0].numpy()
        with h5py.File(os.path.join(H5_DIR, s + ".h5"), "r") as f:
            co = f["coords"][:]
        for t, (x, yy, ph) in enumerate(mt["tiles"]):
            i = np.where((co[:, 0] == x) & (co[:, 1] == yy))[0][0]
            rows.append(dict(fig3_cluster=k, cluster_name=mt["name"],
                             image=f"representative tile {t + 1} (left to right)", slide_id=s,
                             heatmap_row=mt["rep_row"] + 1, x_level0=x, y_level0=yy, size_level0_px=PS,
                             gmm_phenotype_shown=ph, score_for_that_phenotype=round(float(resp[i, ph - 1]), 3),
                             all_scores=" ".join(f"{v:.3f}" for v in resp[i])))
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "cluster_gallery_images.csv"), index=False)
    print("  saved cluster_gallery_images.csv")


def main():
    df, slides, y, st, Xc, Xlz, link, order, clab = cluster()
    meta = cluster_meta(slides, y, st, Xc, Xlz, order, clab)
    km_ctx = attach_survival(meta, slides, clab)
    for k, mt in meta.items():
        print(f"C{k}: n={mt['n']} amp={mt['amp']:.0%} primary={mt['primary']:.0%} "
              f"OS_median={mt['os_median_mo']:.1f}mo (slides with OS={mt['n_os']}, "
              f"evt={mt['n_evt']}, patients={mt['n_pat']})")
    extract_gallery(meta)
    build(df, slides, y, st, Xc, Xlz, link, order, clab, meta, km_ctx)
    write_image_table(meta)


if __name__ == "__main__":
    main()
