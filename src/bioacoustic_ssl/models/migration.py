"""Key remap from the fused classifier classes to the composed arms.

Composition renames parameters, and the names are load-bearing in five places
(``param_groups_lrd``, both eval scripts' checkpoint loads,
``hf_model/conversion.py``, and ``scripts/export_hf_model.py``). This module is
the single statement of what moved, so an existing checkpoint stays loadable
and the equivalence test has something to check against.

Only two things move, and neither touches a head parameter:

===========================================  =========================================
old (``ViTProtoLayerwise`` & friends)        new (``LayerwiseProtoClassifier`` & c.)
===========================================  =========================================
``blocks.0.*``, ``cls_token``, ``norm.*``    ``encoder.`` + same
``layer_weights``                            ``fusion.layer_weights``
``layer_norms.N.*``                          ``fusion.layer_norms.N.*``
``head.*`` (all of it)                       unchanged
===========================================  =========================================

The head keeps every name it had — ``head.weight`` / ``head.bias`` for the
linear arm, ``head.prototype_vectors`` and ``head.linear.*`` or
``head.class_weight`` / ``head.class_bias`` for the prototypical ones. That is
the payoff of making each arm a subclass that mounts the head at ``head``
rather than a container holding an injected one: published head checkpoints
keep their key layout, and ``scripts/export_hf_model.py``'s
``state["head.class_bias"]`` class-count check needs no edit.

The BAT arm needs no remap at all — ``BatProtoFloat`` already nested its
backbone at ``encoder`` and its head at ``head``.
"""

from __future__ import annotations

from typing import Mapping

import torch

#: Old head-side key -> new key, for the entries that actually moved.
LEGACY_HEAD_RENAMES = {
    "layer_weights": "fusion.layer_weights",
}


def is_legacy_state_dict(state: Mapping[str, torch.Tensor]) -> bool:
    """Whether a state dict predates the composed arms.

    The fused classes *were* the encoder, so their parameters sat bare at the
    top level; a composed arm keeps nothing there. Any top-level ``blocks.`` /
    ``patch_embed.`` / ``cls_token`` key therefore means "legacy", and its
    absence means the dict is already in the new layout.

    Args:
        state: A model state dict.

    Returns:
        ``True`` if :func:`remap_legacy_state_dict` should be applied.
    """
    return any(
        key.startswith(("blocks.", "patch_embed.", "norm.", "layer_norms."))
        or key in ("cls_token", "pos_embed", "layer_weights")
        for key in state
    )


def remap_legacy_key(key: str) -> str:
    """Translate one parameter name from the fused layout to the composed one.

    Args:
        key: A key from a ``ViTClassifier`` / ``ViTProtoFloat`` /
            ``ViTProtoLayerwise`` / ``BatProtoFloat`` state dict.

    Returns:
        The corresponding composed-classifier key.
    """
    if key in LEGACY_HEAD_RENAMES:
        return LEGACY_HEAD_RENAMES[key]
    if key.startswith("layer_norms."):
        return f"fusion.{key}"
    if key.startswith(("head.", "encoder.")):
        return key
    # Everything else was a bare encoder parameter at the top level.
    return f"encoder.{key}"


def remap_legacy_state_dict(
    state: Mapping[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Translate a whole fused-classifier state dict to the composed layout.

    Args:
        state: A state dict from one of the four fused classifier classes.

    Returns:
        The same tensors under composed-classifier keys, loadable with
        ``strict=True``. A dict that is already in the new layout is returned
        unchanged, so a caller that may see either — ``scripts/export_hf_model.py``
        reads both old probe checkpoints and new ones — can apply this
        unconditionally.

    Raises:
        ValueError: If two old keys map onto the same new key, which would
            silently drop a tensor.
    """
    if not is_legacy_state_dict(state):
        return dict(state)

    out: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        new_key = remap_legacy_key(key)
        if new_key in out:
            raise ValueError(
                f"Key collision remapping legacy state dict: '{key}' and an "
                f"earlier key both map to '{new_key}'."
            )
        out[new_key] = value
    return out
