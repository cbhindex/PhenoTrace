# Visualization

Additional figure scripts by Dr Olga Fourkioti. They summarise the per-tile
model outputs and cell features of Pheno-MYCN. None of them makes a figure
panel of the paper (those come from [`experiments/`](../experiments/)), and
none of them draws whole-slide heatmaps.

| Script | What it does |
|--------|--------------|
| `create_map.py` | Histograms and violin plots of the tissue-pattern scores, MYCN-amplified vs non-amplified, for the slides in `--path_file`. Writes two PNG files to `--out_dir` (default `results/`). |
| `prototype_map.py` | t-SNE map of the representative tiles of the six tissue patterns. |
| `prototype_analysis.py` | Within one tissue pattern, which cell features differ between MYCN-amplified and non-amplified tiles (t-tests and a SHAP ranking). Shows the figures on screen. |
| `cell_level_maps.py` | Within one tissue pattern, correlations between the model's tile features and the cell features of the same tiles. |

## Inputs

None of these inputs is distributed; the paths in the scripts and in
`heatmap_config.yaml` are placeholders to replace with your own.

- The per-tile model outputs (`<slide>_gmm.pt`, `_gmm_feats.pt`, `_att.pt`,
  `_energy.pt`): see [`data/README.md`](../data/README.md#4-per-tile-model-outputs-analyses-and-visualization).
  `create_map.py` and `cell_level_maps.py` take the slide list from the `train`
  column of the split CSV given by `--path_file`.
- Per-slide `.h5` files with the tile coordinates (`create_map.py`).
- Cell-feature tables from HoVer-Net nuclei and SI-MIL features
  (`prototype_analysis.py`, `cell_level_maps.py`), and the per-pattern tables
  `top_df_proto_{0..5}.csv` of the representative tiles (`prototype_map.py`;
  `proto_N` is pattern N+1).

## Running

Run the scripts from this folder:

```bash
cd visualization
python create_map.py --path_file ... --path_graph ... --vis_folder ...
```

`wsi_core/`, `vis_utils/`, `clam_utils/` and `clam_datasets/` hold whole-slide
image utilities adapted from [CLAM](https://github.com/mahmoodlab/CLAM)
(GPL-3.0) that the scripts import.

## Dependencies

```bash
conda install -c conda-forge openslide-python   # includes the libopenslide C library
pip install -e ".[viz]"                          # from the repository root
```

or use the full conda environment (`environment.yml`). The pip
`openslide-python` package alone does not include libopenslide.
