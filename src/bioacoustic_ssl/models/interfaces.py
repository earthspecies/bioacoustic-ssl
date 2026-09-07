"""What a backbone hands to a head.

One small container sits on the seam between the two halves of a
classification model. It exists so that a head is written once and works
against every backbone: :class:`ViTBackbone` and :class:`BatBackbone` emit
very different native layouts (a ``(B, N+1, D)`` token sequence against a
``(B, D, T, F)`` grid with a separate pooled vector), and normalising that
here is what let the focal-similarity grid stop being copy-pasted per
backbone.

The *static* half of the seam is not a container: a classifier reads
``embed_dim`` and ``depth`` directly off the backbone it is built against, so
there is nothing that can describe an encoder incorrectly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class BackboneOutput:
    """One batch of backbone features, in the layout every head reads.

    Args:
        cls: Pooled/CLS embedding, shape ``(B, D)``.
        patch: Patch tokens, shape ``(B, N, D)``, row-major over the token
            grid so that ``n = h * W + w``. This is the ordering
            :func:`~bioacoustic_ssl.models.classifiers.focal_similarity_grid`
            relies on to fold the sequence back into ``(B, D, H, W)``.
        grid: The token grid ``(H, W)`` this batch actually produced, with
            ``H * W == N``. Read it from here rather than from the backbone —
            BAT's time axis depends on the input length.
        hidden: Per-block hidden states ``[h_1, ..., h_depth]`` (each
            ``(B, N+1, D)``), present only when the head asked for them via
            ``needs_hidden``. When they are present, ``cls`` and ``patch`` are
            taken from the *last* hidden state and so are **not** passed
            through the encoder's final norm — the layer-fusing head applies
            its own per-layer norms instead. A head that sets
            ``needs_hidden = True`` without fusing would therefore see
            unnormalised features; that combination is not used.
    """

    cls: torch.Tensor
    patch: torch.Tensor
    grid: tuple[int, int]
    hidden: list[torch.Tensor] | None = None


class Backbone(Protocol):
    """What a classifier requires of the backbone it is built on.

    Satisfied by :class:`~bioacoustic_ssl.models.backbones.ViTBackbone` and
    :class:`~bioacoustic_ssl.models.backbones.BatBackbone`. These two
    properties are everything an arm reads at construction; an arm that needs
    something else reads it off the concrete backbone and documents that it
    only works there.

    Both describe the encoder itself rather than a choice made about it, which
    is the line for belonging here: an arm's own hyperparameters — the epsilon
    of a LayerNorm it adds, say — are its own arguments, not something it
    inherits from the backbone.
    """

    @property
    def embed_dim(self) -> int:
        """Token width ``D``."""
        ...

    @property
    def depth(self) -> int:
        """Number of transformer blocks."""
        ...

    def freeze(self, freeze: bool = True) -> None:
        """Freeze (or unfreeze) every backbone parameter."""
        ...

    def __call__(self, x: torch.Tensor, return_hidden: bool = False) -> BackboneOutput:
        """Encode a batch into the shared backbone layout."""
        ...
