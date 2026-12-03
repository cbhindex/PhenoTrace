"""Plug-and-play inference for PhenoTrace models.

``PhenoTracePredictor`` loads a trained PhenoTrace checkpoint (by default the
bundled Pheno-MYCN weights) without PyTorch Lightning and runs it on one slide's
UNI tile embeddings (``[n_tiles, 1024]``).

>>> from phenotrace import PhenoTracePredictor
>>> predictor = PhenoTracePredictor.from_pretrained()
>>> out = predictor.predict(torch.load("SLIDE_uni.pt"))

Author: Dr Olga Fourkioti. Refactoring: Dr Binghao Chai. License: GPL-3.0.
"""

import pathlib
import pickle
import types
from pathlib import Path

import numpy as np
import torch

from phenotrace.models.CLAM_SB import CLAM_SB

# Dimension of the UNI tile embeddings the model was trained on.
FEATURE_DIM = 1024


def default_checkpoint_path():
    """Path of the checkpoint bundled with the repository (it may be absent)."""
    repo_root = Path(__file__).resolve().parents[1]
    return repo_root / "plug_and_play" / "weights" / "pheno_mycn_k6_fold9.ckpt"


class _PortableUnpickler(pickle.Unpickler):
    """Unpickler that reads Lightning checkpoints saved on any operating system.

    Checkpoints store their training hyper-parameters, which include a
    ``pathlib.PosixPath``. That class cannot be created on Windows, so path
    objects are restored as pure paths, which every platform supports.
    """

    def find_class(self, module, name):
        if module == "pathlib" and name == "PosixPath":
            return pathlib.PurePosixPath
        if module == "pathlib" and name == "WindowsPath":
            return pathlib.PureWindowsPath
        return super().find_class(module, name)


_portable_pickle = types.SimpleNamespace(
    __name__="pickle", Unpickler=_PortableUnpickler, load=pickle.load,
    loads=pickle.loads, UnpicklingError=pickle.UnpicklingError)


def _load_checkpoint(ckpt_path):
    try:
        return torch.load(str(ckpt_path), map_location="cpu", weights_only=False,
                          pickle_module=_portable_pickle)
    except TypeError:
        # Older torch without the `weights_only` argument.
        return torch.load(str(ckpt_path), map_location="cpu", pickle_module=_portable_pickle)


def _extract_model_state_dict(checkpoint):
    """Return the network weights from a Lightning checkpoint (``model.`` prefix removed)."""
    state_dict = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model_state = {k[len("model."):]: v for k, v in state_dict.items() if k.startswith("model.")}
    return model_state or dict(state_dict)


def _resolve_device(device):
    """Use the requested device; by default use CUDA only if it actually works."""
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        try:
            (torch.zeros(1, device="cuda") + 1).item()
            return torch.device("cuda")
        except RuntimeError as err:  # e.g. a GPU this PyTorch build has no kernels for
            print(f"[phenotrace] The GPU is not usable with this PyTorch build ({err}); using the CPU.")
    return torch.device("cpu")


class PhenoTracePredictor:
    """Runs a trained PhenoTrace model (attention MIL + GMM phenotype branch) on one slide."""

    def __init__(self, model, device, num_components):
        self.model = model
        self.device = device
        self.num_components = num_components

    @classmethod
    def from_pretrained(cls, ckpt_path=None, device=None, n_classes=2):
        """Build a predictor from a trained PhenoTrace checkpoint.

        Args:
            ckpt_path: path to a ``.ckpt`` file. Defaults to the bundled
                Pheno-MYCN weights.
            device: ``"cuda"`` or ``"cpu"``. Defaults to CUDA when it is usable.
            n_classes: number of output classes (2 for Pheno-MYCN).

        The number of phenotypic clusters K is read from the checkpoint. A
        checkpoint without the GMM phenotype branch (for example a CLAM-SB or
        TransMIL baseline) is rejected, because it cannot assign phenotypes.
        """
        if ckpt_path is None:
            ckpt_path = default_checkpoint_path()
        ckpt_path = Path(ckpt_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(
                f"Checkpoint not found at {ckpt_path}. The bundled weights are only found "
                f"when the package is installed from a clone of the repository "
                f"(pip install -e .); otherwise pass the file explicitly "
                f"(--checkpoint on the command line, ckpt_path in Python).")

        model_state = _extract_model_state_dict(_load_checkpoint(ckpt_path))
        if "ad_layer.mu" not in model_state:
            raise ValueError(
                f"{ckpt_path} has no GMM phenotype branch, so it cannot assign phenotypes. "
                f"Use a PhenoTrace checkpoint trained with the GMM branch on "
                f"(for example the bundled Pheno-MYCN weights).")
        num_components = int(model_state["ad_layer.mu"].shape[0])

        model = CLAM_SB(l=num_components, n_classes=n_classes)
        model.load_state_dict(model_state, strict=True)

        device = _resolve_device(device)
        model.to(device)
        model.eval()
        return cls(model, device, num_components=num_components)

    @staticmethod
    def _to_bag(features):
        """Coerce tile embeddings to a float tensor of shape ``[n_tiles, 1024]``."""
        if isinstance(features, np.ndarray):
            features = torch.from_numpy(features)
        if not torch.is_tensor(features):
            raise TypeError(
                f"Expected the tile embeddings as a tensor or numpy array of shape "
                f"[n_tiles, {FEATURE_DIM}]; got {type(features).__name__}.")
        features = features.float()
        if features.dim() == 3 and features.shape[0] == 1:  # [1, n_tiles, 1024]
            features = features.squeeze(0)
        if features.dim() != 2 or features.shape[1] != FEATURE_DIM or features.shape[0] == 0:
            raise ValueError(
                f"Expected tile embeddings of shape [n_tiles, {FEATURE_DIM}] (UNI features); "
                f"got {tuple(features.shape)}.")
        return features

    @torch.no_grad()
    def predict(self, features):
        """Run the model on one slide's tile embeddings.

        Args:
            features: UNI tile embeddings, ``[n_tiles, 1024]`` (tensor or numpy array).

        Returns:
            dict with ``mycn_probability`` (float), ``predicted_label`` (0 or 1),
            ``responsibilities`` (``[n_tiles, K]`` phenotype scores; column k is
            cluster k+1), ``hard_components`` (``[n_tiles]`` cluster numbers
            1..K), ``attention`` (``[n_tiles]``) and ``anomaly_score`` (the
            slide's GMM free energy).
        """
        bag = self._to_bag(features).to(self.device)
        out = self.model(bag)

        y_prob = out["Y_prob"].squeeze(0)
        responsibilities = out["gmm_scores"].squeeze(0)
        attention = out["scores"].squeeze(0)
        energy = out["anomaly_loss"]
        hard_components = torch.argmax(responsibilities, dim=1) + 1  # clusters are 1-indexed

        return {
            "mycn_probability": float(y_prob[1].item()),
            "predicted_label": int(torch.argmax(y_prob).item()),
            "responsibilities": responsibilities.cpu().numpy(),
            "hard_components": hard_components.cpu().numpy(),
            "attention": attention.cpu().numpy(),
            "anomaly_score": float(energy.item()) if torch.is_tensor(energy) else float(energy),
        }
