"""PhenoTrace: relating a slide-level molecular label to tissue phenotypes in H&E slides.

Pheno-MYCN is the PhenoTrace model trained on MYCN amplification in
neuroblastoma; its weights are bundled with the repository::

    from phenotrace import PhenoTracePredictor

``PhenoTracePredictor`` is imported lazily, so it needs only ``torch`` (not
PyTorch Lightning).

License: GPL-3.0 (see LICENSE).
"""

import importlib

__version__ = "1.0.0"

__all__ = ["PhenoTracePredictor", "__version__"]


def __getattr__(name):
    if name == "PhenoTracePredictor":
        return getattr(importlib.import_module("phenotrace.inference"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
