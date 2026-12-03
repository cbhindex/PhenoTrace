"""
Train or evaluate a PhenoTrace model (or a baseline) on one hold-out split.

    # train Pheno-MYCN (K = 6) on split 0
    python scripts/train.py --stage train --fold 0 \\
        --config phenotrace/configs/pheno_mycn_k6.yaml --path pheno_mycn_k6

    # evaluate the checkpoint saved for that split (writes result.csv)
    python scripts/train.py --stage test --fold 0 \\
        --config phenotrace/configs/pheno_mycn_k6.yaml --path pheno_mycn_k6

The model is chosen by ``Model.name`` in the config. Use
``clam_sb_baseline.yaml`` or ``TransMIL.yaml`` for the baselines. ``--l`` sets
the number of phenotypic clusters K (default: ``Model.l`` in the config). A CUDA
GPU is used when available and usable; otherwise training runs on the CPU (slowly).

Author: Dr Olga Fourkioti. Refactoring: Dr Binghao Chai. License: GPL-3.0.
Adapted from the TransMIL training script (Shao et al., 2021); see NOTICE.
"""

import argparse

import pytorch_lightning as pl
import torch
from pytorch_lightning import Trainer

from phenotrace.datasets import DataInterface
from phenotrace.models import ModelInterface
from phenotrace.utils.utils import read_yaml, load_loggers, load_callbacks


def make_parse():
    parser = argparse.ArgumentParser(description="Train or evaluate PhenoTrace models and baselines.")
    parser.add_argument('--stage', default='train', type=str, choices=['train', 'test'],
                        help="'train' to fit, 'test' to evaluate the saved checkpoint.")
    parser.add_argument('--config', default='phenotrace/configs/pheno_mycn_k6.yaml', type=str,
                        help="Path to the YAML config.")
    parser.add_argument('--gpus', default=[0], nargs='+', type=int,
                        help="GPU id(s) to use when a GPU is available.")
    parser.add_argument('--fold', default=0, type=int, help="Hold-out split index (foldN.csv).")
    parser.add_argument('--path', default='pheno_mycn_k6', type=str,
                        help="Run name used to build the log/checkpoint directory.")
    parser.add_argument('--l', type=int, default=None,
                        help="Number of phenotypic clusters K (default: Model.l in the config).")
    return parser.parse_args()


def gpu_is_usable():
    """True if CUDA is available and this PyTorch build can run on the GPU."""
    if not torch.cuda.is_available():
        return False
    try:
        (torch.zeros(1, device="cuda") + 1).item()
        return True
    except RuntimeError as err:  # e.g. a GPU newer than this PyTorch build supports
        print(f"[train] The GPU is not usable with this PyTorch build ({err}); training on the CPU.")
        return False


def main(cfg, args):
    pl.seed_everything(cfg.General.seed)

    cfg.load_loggers = load_loggers(cfg, args)
    cfg.callbacks = load_callbacks(cfg)

    dm = DataInterface(
        train_batch_size=cfg.Data.train_dataloader.batch_size,
        train_num_workers=cfg.Data.train_dataloader.num_workers,
        test_batch_size=cfg.Data.test_dataloader.batch_size,
        test_num_workers=cfg.Data.test_dataloader.num_workers,
        dataset_name=cfg.Data.dataset_name,
        dataset_cfg=cfg.Data,
    )

    # The log path is stored as text so checkpoints load on any operating system.
    model = ModelInterface(
        model=cfg.Model, loss=cfg.Loss, optimizer=cfg.Optimizer, data=cfg.Data,
        log=str(cfg.log_path), epochs=cfg.General.epochs, lr=cfg.Optimizer.lr, path=args.path,
    )

    use_gpu = gpu_is_usable()
    trainer = Trainer(
        num_sanity_val_steps=0,
        accelerator="gpu" if use_gpu else "cpu",
        devices=cfg.General.gpus if use_gpu else 1,
        logger=cfg.load_loggers,
        callbacks=cfg.callbacks,
        max_epochs=cfg.General.epochs,
        precision=cfg.General.precision,
        accumulate_grad_batches=cfg.General.grad_acc,
        deterministic=False,
        check_val_every_n_epoch=1,
    )

    if cfg.General.server == 'train':
        trainer.fit(model=model, datamodule=dm)
        return

    # Test: evaluate the best checkpoint(s) saved for this split. The model and
    # output path come from the config given here, not from the checkpoint.
    model_paths = sorted(p for p in cfg.log_path.glob('*.ckpt') if p.name.startswith('epoch'))
    if not model_paths:
        raise SystemExit(f"No checkpoint named 'epoch=...ckpt' found in {cfg.log_path}.")
    for path in model_paths:
        new_model = ModelInterface.load_from_checkpoint(
            checkpoint_path=str(path), model=cfg.Model, log=str(cfg.log_path))
        trainer.test(model=new_model, datamodule=dm)


if __name__ == '__main__':
    args = make_parse()
    cfg = read_yaml(args.config)

    cfg.config = args.config
    cfg.General.gpus = args.gpus
    cfg.General.server = args.stage
    cfg.Data.fold = args.fold
    if args.l is not None:
        cfg.Model.l = args.l

    main(cfg, args)
