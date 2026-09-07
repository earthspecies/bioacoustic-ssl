"""Loading pretrained weights into a classifier's backbone.

A free function rather than a method: this is checkpoint I/O, not model
behaviour, and it needs nothing from a classifier but its ``encoder``.
"""

from __future__ import annotations

from typing import Mapping

import torch

from .classifiers.base import Classifier


def load_pretrained_encoder(
    model: Classifier,
    state: Mapping[str, torch.Tensor],
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load backbone weights out of a *pretraining* checkpoint.

    Only ``encoder.*`` is read; an MAE checkpoint's ``decoder.*`` and any other
    top-level keys are ignored. Because a classifier mounts its backbone at
    ``encoder``, this is a straight filtered load with no key rewriting — the
    prefix surgery both eval scripts used to do by hand is gone.

    Args:
        model: The classifier whose backbone should be filled.
        state: The checkpoint's model state dict, i.e. ``ckpt["model"]``.
        strict: Require every backbone parameter to be present in the
            checkpoint. ``True`` by default, unlike the ``strict=False`` the
            scripts used — there, laxness was needed to tolerate the missing
            head keys, which this function never looks at, so it would only
            hide a genuinely incomplete encoder.

    Returns:
        The ``(missing, unexpected)`` key lists from the underlying load.

    Raises:
        KeyError: If the checkpoint has no ``encoder.*`` keys at all, which
            means it is not a pretraining checkpoint of this shape.
    """
    encoder_state = {
        key[len("encoder."):]: value
        for key, value in state.items()
        if key.startswith("encoder.")
    }
    if not encoder_state:
        raise KeyError(
            "No 'encoder.*' keys in the checkpoint. Pass a pretraining "
            f"checkpoint's ckpt['model']; got keys like {sorted(state)[:3]}."
        )
    result = model.encoder.load_state_dict(encoder_state, strict=strict)
    return list(result.missing_keys), list(result.unexpected_keys)
