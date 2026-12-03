"""Per-slide dataset: one bag of UNI tile embeddings and its slide label per item.

Slides and labels for the train / val / test sets are read from the split CSV
``<label_dir>/fold<N>.csv`` (format in data/README.md); each slide's embeddings
come from ``<data_dir>/<slide_id>.pt``.

Author: Dr Olga Fourkioti. Refactoring: Dr Binghao Chai. License: GPL-3.0.
Adapted from the TransMIL dataset class (Shao et al., 2021); see NOTICE.
"""

import random
from pathlib import Path

import torch
import pandas as pd
import torch.utils.data as data


class SlideData(data.Dataset):
    def __init__(self, dataset_cfg=None, state=None):
        self.dataset_cfg = dataset_cfg

        # ---- data and label
        self.nfolds = self.dataset_cfg.nfold
        self.fold = self.dataset_cfg.fold
        self.feature_dir = self.dataset_cfg.data_dir
        self.csv_dir = str(Path(self.dataset_cfg.label_dir) / f'fold{self.fold}.csv')
        self.slide_data = pd.read_csv(self.csv_dir, index_col=0)

        # ---- order
        self.shuffle = self.dataset_cfg.data_shuffle

        # ---- split dataset
        if state == 'train':
            self.data = self.slide_data.loc[:, 'train'].dropna()
            self.label = self.slide_data.loc[:, 'train_label'].dropna()
        if state == 'val':
            self.data = self.slide_data.loc[:, 'val'].dropna()
            self.label = self.slide_data.loc[:, 'val_label'].dropna()
        if state == 'test':
            self.data = self.slide_data.loc[:, 'test'].dropna()
            self.label = self.slide_data.loc[:, 'test_label'].dropna()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        slide_id = self.data[idx]
        label = int(self.label[idx])
        full_path = Path(self.feature_dir) / f'{slide_id}.pt'
        features = torch.load(full_path)

        # ---- optional within-bag shuffle
        if self.shuffle is True:
            index = [x for x in range(features.shape[0])]
            random.shuffle(index)
            features = features[index]

        return features, label, slide_id
