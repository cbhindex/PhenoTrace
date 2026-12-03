"""
Phenotype-score distributions by MYCN status, from the saved per-tile outputs.

For the slides listed in ``--path_file`` it reads each slide's
``<slide>_gmm.pt``, ``_gmm_feats.pt``, ``_att.pt`` and ``_energy.pt`` (from
``--vis_folder``; see data/README.md) and its ``.h5`` tile coordinates
(``--path_graph``), then writes to ``--out_dir`` (default ``results/``):
  * ``gmm_plot_train.png``    - per-cluster phenotype-score histograms;
  * ``violin_plot_train.png`` - split violins, MYCN-amplified vs non-amplified.

Settings are read from ``heatmap_config.yaml``. The default paths are
placeholders; ``--path_WSI`` is accepted but not used.

Author: Dr Olga Fourkioti (https://github.com/olgarithmics). License: GPL-3.0.
Adapted from the CLAM heatmap script (Mahmood Lab, GPL-3.0).
"""

from __future__ import print_function
import argparse
import os
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
import matplotlib.colors as mcolors
from vis_utils.heatmap_utils import initialize_wsi, drawCatHeatmap, drawHeatmap
from wsi_core.batch_process_utils import initialize_df
import torch
import torch.nn as nn
import umap
import matplotlib.pyplot as plt
import numpy as np
import h5py
from scipy.spatial.distance import cdist
import seaborn as sns

# Colours used throughout the manuscript figures.
AMP_COLOUR = '#D94F3D'      # MYCN-amplified
NON_AMP_COLOUR = '#4F74C8'  # non-amplified


def hex_to_rgb_mpl_255(hex_color):
    rgb = mcolors.to_rgb(hex_color)
    return tuple([int(x*255) for x in rgb])

def get_default_cmap(n=32):
    colors = [
        '#696969', '#556b2f', '#a0522d', '#483d8b',
        '#008000', '#008b8b', '#000080', '#7f007f',
        '#8fbc8f', '#b03060', '#ff0000', '#ffa500',
        '#00ff00', '#8a2be2', '#00ff7f', '#FFFF54',
        '#00ffff', '#00bfff', '#f4a460', '#adff2f',
        '#da70d6', '#b0c4de', '#ff00ff', '#1e90ff',
        '#f0e68c', '#0000ff', '#dc143c', '#90ee90',
        '#ff1493', '#7b68ee', '#ffefd5', '#ffb6c1'
    ]

    colors = colors[:n]
    label2color_dict = dict(zip(range(n), [hex_to_rgb_mpl_255(x) for x in colors]))
    return label2color_dict


def load_params(df_entry, params):
    for key in params.keys():
        if key in df_entry.index:
            dtype = type(params[key])
            val = df_entry[key]
            val = dtype(val)
            if isinstance(val, str):
                if len(val) > 0:
                    params[key] = val
            elif not np.isnan(val):
                params[key] = val
            else:
                raise ValueError(
                    f"Preset parameter '{key}' is NaN and has no default; "
                    f"check the preset CSV referenced by the config.")

    return params
def parse_config_dict(args, config_dict):
    if args.save_exp_code is not None:
        config_dict['exp_arguments']['save_exp_code'] = args.save_exp_code
    if args.overlap is not None:
        config_dict['patching_arguments']['overlap'] = args.overlap
    return config_dict

def load_params(df_entry, params):
    for key in params.keys():
        if key in df_entry.index:
            dtype = type(params[key])
            val = df_entry[key]
            val = dtype(val)
            if isinstance(val, str):
                if len(val) > 0:
                    params[key] = val
            elif not np.isnan(val):
                params[key] = val
            else:
                raise ValueError(
                    f"Preset parameter '{key}' is NaN and has no default; "
                    f"check the preset CSV referenced by the config.")

    return params
def parse_config_dict(args, config_dict):
    if args.save_exp_code is not None:
        config_dict['exp_arguments']['save_exp_code'] = args.save_exp_code
    if args.overlap is not None:
        config_dict['patching_arguments']['overlap'] = args.overlap
    return config_dict
def hex_to_rgb_mpl_255(hex_color):
    rgb = mcolors.to_rgb(hex_color)
    return tuple([int(x*255) for x in rgb])

def get_default_cmap(n=32):
    colors = [
        '#696969', '#556b2f', '#a0522d', '#483d8b',
        '#008000', '#008b8b', '#000080', '#7f007f',
        '#8fbc8f', '#b03060', '#ff0000', '#ffa500',
        '#00ff00', '#8a2be2', '#00ff7f', '#FFFF54',
        '#00ffff', '#00bfff', '#f4a460', '#adff2f',
        '#da70d6', '#b0c4de', '#ff00ff', '#1e90ff',
        '#f0e68c', '#0000ff', '#dc143c', '#90ee90',
        '#ff1493', '#7b68ee', '#ffefd5', '#ffb6c1'
    ]

    colors = colors[:n]
    label2color_dict = dict(zip(range(n), [hex_to_rgb_mpl_255(x) for x in colors]))
    return label2color_dict


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='HistoTree')
    parser.add_argument('--save_exp_code', type=str, default='CLAM_SB')
    parser.add_argument('--overlap', type=float, default=None)
    parser.add_argument('--path_file', type=str, default='/path/to/results/neuro_myc/fold9.csv', help='')
    parser.add_argument('--path_WSI', type=str, default='/path/to/neuroblastoma_slides/', help='')
    parser.add_argument('--path_graph', type=str,
                        default= '/path/to/data/h5_files/', help='')
    parser.add_argument('--vis_folder', type=str,
                        help= '', default ='results/fold_9/pt_outputs/')
    parser.add_argument('--out_dir', type=str, default='results',
                        help='Folder for the output figures.')
    parser.add_argument('--config_file', type=str,
                        default='heatmap_config.yaml', help='')



    args = parser.parse_args()

    path_graph = args.path_graph
    out_dir = args.out_dir
    vis_folder = args.vis_folder

    filenames = pd.read_csv(args.path_file, sep=',')

    config_path = os.path.join(args.config_file)
    config_dict = yaml.safe_load(open(config_path, 'r'))
    config_dict = parse_config_dict(args, config_dict)

    args = config_dict
    patch_args = argparse.Namespace(**args['patching_arguments'])
    data_args = argparse.Namespace(**args['data_arguments'])
    exp_args = argparse.Namespace(**args['exp_arguments'])
    heatmap_args = argparse.Namespace(**args['heatmap_arguments'])
    sample_args = argparse.Namespace(**args['sample_arguments'])

    patch_size = tuple([patch_args.patch_size for i in range(2)])
    step_size = tuple((np.array(patch_size) * (1 - patch_args.overlap)).astype(int))
    print('patch_size: {} x {}, with {:.2f} overlap, step size is {} x {}'.format(patch_size[0], patch_size[1],
                                                                                  patch_args.overlap,
                                                                                  step_size[0], step_size[1]))
    preset = data_args.preset
    def_seg_params = {'seg_level': -1, 'sthresh': 15, 'mthresh': 11, 'close': 2, 'use_otsu': False,
                      'keep_ids': 'none', 'exclude_ids': 'none'}
    def_filter_params = {'a_t': 50.0, 'a_h': 8.0, 'max_n_holes': 10}
    def_vis_params = {'vis_level': -1, 'line_thickness': 250}
    def_patch_params = {'use_padding': True, 'contour_fn': 'four_pt'}


    if preset is not None:
        preset_df = pd.read_csv(preset)
        for key in def_seg_params.keys():
            def_seg_params[key] = preset_df.loc[0, key]

        for key in def_filter_params.keys():
            def_filter_params[key] = preset_df.loc[0, key]

        for key in def_vis_params.keys():
            def_vis_params[key] = preset_df.loc[0, key]

        for key in def_patch_params.keys():
            def_patch_params[key] = preset_df.loc[0, key]

    slides = sorted(os.listdir(data_args.data_dir))
    slides = [slide for slide in slides if data_args.slide_ext in slide]
    df = initialize_df(slides, def_seg_params, def_filter_params, def_vis_params, def_patch_params,
                       use_heatmap_args=True)

    mask = df['process'] == 1
    process_stack = df[mask].reset_index(drop=True)
    total = len(process_stack)
    print('\nlist of slides to process: ')
    print(process_stack.head(len(process_stack)))

    os.makedirs(exp_args.raw_save_dir, exist_ok=True)


    blocky_wsi_kwargs = {'top_left': None, 'bot_right': None, 'patch_size': patch_size, 'step_size': patch_size,
                         'custom_downsample': patch_args.custom_downsample, 'level': patch_args.patch_level,
                         'use_center_shift': heatmap_args.use_center_shift}
    attentions_scores = []
    energies = []
    slide_labels =[]
    nmyc_feats= []
    myc_feats = []
    myc_labels = []
    nmyc_labels = []
    nmyc_probs = []
    myc_probs = []
    test_names = filenames['train'].dropna().tolist()

    for ind, name in enumerate(test_names):

        slide_name = filenames['train'][ind]

        slide_label = filenames['train_label'][ind]


        if data_args.slide_ext not in slide_name:
            slide_name += data_args.slide_ext
        print('\nprocessing: ', slide_name)

        slide_id = slide_name.replace(data_args.slide_ext, '')

        r_slide_save_dir = os.path.join(exp_args.raw_save_dir, exp_args.save_exp_code)
        os.makedirs(r_slide_save_dir, exist_ok=True)

        if os.path.exists(os.path.join(r_slide_save_dir, '{}_att.tiff'.format(slide_id))):
                        continue

        if isinstance(data_args.data_dir, str):
            slide_path = os.path.join(data_args.data_dir, slide_name)

        mask_file = os.path.join(r_slide_save_dir, slide_id + '_mask.pkl')

        seg_params = def_seg_params.copy()

        filter_params = def_filter_params.copy()
        vis_params = def_vis_params.copy()

        keep_ids = str(seg_params['keep_ids'])
        if len(keep_ids) > 0 and keep_ids != 'none':
            seg_params['keep_ids'] = np.array(keep_ids.split(',')).astype(int)
        else:
            seg_params['keep_ids'] = []

        exclude_ids = str(seg_params['exclude_ids'])
        if len(exclude_ids) > 0 and exclude_ids != 'none':
            seg_params['exclude_ids'] = np.array(exclude_ids.split(',')).astype(int)
        else:
            seg_params['exclude_ids'] = []

        for key, val in seg_params.items():
            print('{}: {}'.format(key, val))

        for key, val in filter_params.items():
            print('{}: {}'.format(key, val))

        for key, val in vis_params.items():
            print('{}: {}'.format(key, val))

        print('Initializing WSI object')

        file_path = os.path.join(path_graph, slide_id + '.h5')

        with h5py.File(file_path, 'r') as h5_file:

                coords_dataset = h5_file['coords']
                coords = np.array(coords_dataset)
                feats_dataset = h5_file['features']
                feats = np.array(feats_dataset)


        feats = torch.load(os.path.join(vis_folder, '{}_gmm_feats.pt'.format(slide_id))).squeeze(0).cpu().detach().numpy()

        att_matrix = torch.load(os.path.join(vis_folder, '{}_att.pt'.format(slide_id)))

        scores = att_matrix.cpu()

        scores = scores.detach().numpy()

        probs = torch.load(os.path.join(vis_folder, '{}_gmm.pt'.format(slide_id))).squeeze(0).numpy()

        labels = np.argmax(probs, axis=1)

        energy = torch.load(os.path.join(vis_folder, '{}_energy.pt'.format(slide_id))).squeeze(0).numpy()
        energies.append(energy)
        slide_labels.append(slide_label)

        unique_labels, counts = np.unique(labels, return_counts=True)

        for label, count in zip(unique_labels.tolist(), counts.tolist()):
            print(f"Label {label}: {count} instances")


        label2color_dict = get_default_cmap(6)

        def get_features(X):

            proto_labels=[]
            feats = []
            f_probs = []
            top_k = 100
            for proto_id in range(probs.shape[1]):
                proto_indices = np.where(labels == proto_id)[0]

                if len(proto_indices) == 0:
                    continue  # Skip empty prototypes

                proto_scores = scores[:, proto_indices]
                proto_scores = proto_scores.squeeze(0)

                num_to_select = min(top_k, len(proto_indices))

                top_indices = proto_indices[np.argsort(proto_scores)[::-1][:num_to_select]]

                feats.extend(X[top_indices])
                f_probs.extend(probs[top_indices])
                proto_labels.extend([proto_id] * len(top_indices))


            if len(feats) > 0:
                feats = np.vstack(feats)
                f_probs = np.vstack(f_probs)
                proto_labels = np.vstack(proto_labels)
            else:
                feats = np.array([])
                f_probs = np.array([])
                proto_labels = np.array([])

            return np.array(feats), np.array(proto_labels), f_probs



        X = feats
        normalized_colors = {k: tuple([v_i / 255.0 for v_i in v] + [0.4]) for k, v in label2color_dict.items()}
        X_f, f_labels, f_probs = get_features(X)

        if slide_label == 0:
            nmyc_labels.append(f_labels)
            nmyc_feats.append(X_f)
            nmyc_probs.append(f_probs)
        else:
            myc_labels.append(f_labels)
            myc_feats.append(X_f)
            myc_probs.append(f_probs)


    import matplotlib.pyplot as plt
    import seaborn as sns

    myc_probs = np.vstack(myc_probs)
    nmyc_probs = np.vstack(nmyc_probs)

    myc_feats = np.vstack(myc_feats)
    nmyc_feats = np.vstack(nmyc_feats)
    num_components = myc_probs.shape[1]
    fig, axes = plt.subplots(1, num_components, figsize=(15, 5), sharey=True)

    for i in range(num_components):
        sns.histplot(nmyc_probs[:, i], kde=True, bins=30, color=NON_AMP_COLOUR, label="Non-amplified", ax=axes[i], log_scale=True,  stat="density")
        sns.histplot(myc_probs[:, i], kde=True, bins=30, color=AMP_COLOUR, label="MYCN-amplified", ax=axes[i], log_scale=True,  stat="density")
        axes[i].set_title(f'Cluster {i+1}')
        axes[i].set_xlabel('Phenotype score')
        axes[i].legend()

    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(os.path.join(out_dir, 'gmm_plot_train.png'), bbox_inches='tight')
    plt.show()


    myc_df = pd.DataFrame(myc_probs, columns=[f'{i+1}' for i in range(num_components)])
    nmyc_df = pd.DataFrame(nmyc_probs, columns=[f'{i+1}' for i in range(num_components)])

    myc_df['Class'] = "MYCN-amplified"
    nmyc_df['Class'] = "Non-amplified"

    # Combine both DataFrames
    responsibility_df = pd.concat([myc_df, nmyc_df])

    # Melt DataFrame for Seaborn
    df_melted = responsibility_df.melt(id_vars=['Class'], var_name='Cluster', value_name='Phenotype score')

    # Violin plot
    plt.figure(figsize=(12, 6))
    # seaborn >= 0.13 renamed `scale` to `density_norm`.
    seaborn_version = tuple(int(v) for v in sns.__version__.split(".")[:2])
    width_kw = {"density_norm": "width"} if seaborn_version >= (0, 13) else {"scale": "width"}
    sns.violinplot(
        x="Cluster",
        y="Phenotype score",
        hue="Class",
        data=df_melted,
        split=True,
        inner="point",  # show individual observations as points
        palette={"MYCN-amplified": AMP_COLOUR, "Non-amplified": NON_AMP_COLOUR},
        **width_kw,
    )
    plt.xlabel("Phenotypic cluster")
    plt.ylabel("Phenotype score")
    plt.legend(title="MYCN status", loc='upper right')
    plt.savefig(os.path.join(out_dir, 'violin_plot_train.png'), bbox_inches='tight', dpi=300)
    plt.show()



