"""Our own ViT encoder, presented as a backbone.

A subclass rather than a wrapper: nesting a wrapper under
a classifier's ``encoder`` attribute would give parameter names
``encoder.encoder.blocks.0.*``, and ``get_layer_id_for_vit`` strips exactly one
``encoder.`` prefix. Subclassing keeps the names at ``encoder.blocks.0.*``,
which is both what the layer-decay grouping already understands and the layout
MAE pretraining checkpoints are written in — so loading one needs no key
surgery at all.
"""

from __future__ import annotations

from typing import Any

import torch

from ..architectures.vit.encoder import ViTEncoder
from ..interfaces import BackboneOutput


class ViTBackbone(ViTEncoder):
    """:class:`ViTEncoder` with the backbone interface a head consumes.

    Adds nothing to the parameter set and changes no arithmetic — the forward
    pass is :meth:`ViTEncoder.forward` with its return value repackaged as a
    :class:`BackboneOutput`. The masking path is deliberately not exposed:
    ``mask_ratio`` belongs to MAE pretraining, which uses :class:`ViTEncoder`
    directly.

    Args:
        **encoder_kwargs: Forwarded verbatim to :class:`ViTEncoder`.
    """

    def __init__(self, **encoder_kwargs: Any) -> None:
        super().__init__(**encoder_kwargs)

    # The two properties an arm reads at construction. Derived from the built
    # modules rather than remembered from `encoder_kwargs`, so they cannot
    # describe an encoder this object is not.

    @property
    def embed_dim(self) -> int:
        """Token width ``D``."""
        return self.cls_token.shape[-1]

    @property
    def depth(self) -> int:
        """Number of transformer blocks."""
        return len(self.blocks)

    def freeze(self, freeze: bool = True) -> None:
        """Freeze (or unfreeze) every backbone parameter.

        No name matching: a classifier mounts this object at ``encoder`` and
        keeps its own parameters outside that prefix, so "everything here" is
        exactly the backbone. This is what removes the
        ``not name.startswith("head")`` heuristic — and its layerwise override
        — that the fused classifier classes needed.

        Args:
            freeze: ``True`` (default) to freeze; ``False`` to unfreeze.
        """
        for param in self.parameters():
            param.requires_grad_(not freeze)

    def forward(  # type: ignore[override]
        self, x: torch.Tensor, return_hidden: bool = False
    ) -> BackboneOutput:
        """Forward pass: spectrogram → :class:`BackboneOutput`.

        Args:
            x: Input spectrogram, shape ``(B, C, H, W)``.
            return_hidden: Also return every block's hidden state, for a head
                that fuses across layers. See :attr:`BackboneOutput.hidden`
                for why ``cls`` / ``patch`` are then unnormalised.

        Returns:
            The batch's features in the shared backbone layout.
        """
        grid = tuple(self.patch_embed.grid_size)

        if return_hidden:
            hidden: list[torch.Tensor] = super().forward(x, return_hidden=True)
            tokens = hidden[-1]
        else:
            hidden = None
            tokens = super().forward(x)

        return BackboneOutput(
            cls=tokens[:, 0], patch=tokens[:, 1:], grid=grid, hidden=hidden
        )
