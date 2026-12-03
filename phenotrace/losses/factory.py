"""Loss factory: builds the ``torch.nn`` loss named in the config (``Loss.base_loss``).

The published models use ``CrossEntropyLoss``.

License: GPL-3.0 (see LICENSE).
"""
import torch.nn as nn


def create_loss(args):
    """Instantiate the loss named by ``args.base_loss`` from ``torch.nn``."""
    conf_loss = args.base_loss
    if hasattr(nn, conf_loss):
        return getattr(nn, conf_loss)()
    raise ValueError(
        f"Invalid loss '{conf_loss}'. Expected the name of a torch.nn loss, "
        f"e.g. 'CrossEntropyLoss'."
    )
