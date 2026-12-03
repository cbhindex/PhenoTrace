"""PhenoTrace model and baselines (CLAM-SB, TransMIL).

Names are imported lazily so that the inference path does not need PyTorch
Lightning (only ``ModelInterface`` does).

License: GPL-3.0 (see LICENSE).
"""

import importlib

_EXPORTS = {
    "ModelInterface": "phenotrace.models.model_interface",  # requires pytorch-lightning
    "CLAM_SB": "phenotrace.models.CLAM_SB",
    "TransMIL": "phenotrace.models.TransMIL",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        module = importlib.import_module(_EXPORTS[name])
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
