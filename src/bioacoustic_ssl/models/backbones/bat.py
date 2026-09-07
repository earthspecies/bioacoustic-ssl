"""The vendored BAT encoder, presented as a backbone.

Subclasses :class:`BatModel` for the same reason :class:`ViTBackbone`
subclasses :class:`ViTEncoder` — it keeps parameter names one ``encoder.``
deep, which is what ``get_layer_id_for_vit`` expects. It adds no parameters,
so the vendored ``from_pretrained`` (which loads with ``strict=True``, the
correctness gate for this arm) keeps working through ``cls`` unchanged, and
``modeling_bat.py`` stays byte-diffable against the pinned upstream revision.
"""

from __future__ import annotations

import torch

from ..architectures.bat.configuration_bat import BatConfig
from ..architectures.bat.modeling_bat import BatModel
from ..interfaces import BackboneOutput

BAT_REPO_ID = "lrauch/BAT-vit-b16-pretrainedAS2M"
BAT_REVISION = "175109327540c72f4b678b149e7cfaf0ee45d3e9"


class BatBackbone(BatModel):
    """:class:`BatModel` with the backbone interface a head consumes.

    BAT differs from the :class:`ViTBackbone` arms in three ways, all absorbed
    here so that heads see none of them:

    * Its post-norm blocks end in a LayerNorm, so the tokens are already
      normalised and there is no final ``norm`` to apply.
    * It emits patch tokens as a ``(B, D, T, F)`` grid; they are flattened to
      the shared ``(B, N, D)`` sequence, row-major over ``(T, F)``, which is
      the same ordering the grid-folding features assume — so folding them
      back is exact.
    * Its ``pos_embed`` is a *parameter* pinned to a fixed sincos grid when the
      checkpoint says ``pos_trainable: false``, where the ViT arms use a
      buffer. :meth:`freeze` records it so unfreezing the backbone for
      finetuning does not quietly start training it.

    The time axis depends on the input length, so the token grid is only
    knowable per batch; heads read it from :attr:`BackboneOutput.grid`.
    """

    def __init__(self, config: BatConfig) -> None:
        """Build the backbone from a :class:`BatConfig`.

        Prefer :meth:`from_pretrained` — weights arrive from the Hub with
        ``strict=True``, so this arm needs no checkpoint resume. Direct
        construction is for tests, which build a tiny geometry offline.

        Args:
            config: A :class:`BatConfig`.
        """
        super().__init__(config)
        self._always_frozen: tuple[str, ...] = (
            () if config.pos_trainable else ("pos_embed",)
        )

    # The two properties an arm reads at construction, off the config that
    # built this encoder.

    @property
    def embed_dim(self) -> int:
        """Token width ``D``."""
        return self.config.hidden_size

    @property
    def depth(self) -> int:
        """Number of transformer blocks."""
        return self.config.num_hidden_layers

    def freeze(self, freeze: bool = True) -> None:
        """Freeze (or unfreeze) every backbone parameter.

        ``pos_embed`` stays frozen either way when the checkpoint declares it
        untrainable.

        Args:
            freeze: ``True`` (default) to freeze; ``False`` to unfreeze.
        """
        for name, param in self.named_parameters():
            param.requires_grad_(False if name in self._always_frozen else not freeze)

    def forward(  # type: ignore[override]
        self, x: torch.Tensor, return_hidden: bool = False
    ) -> BackboneOutput:
        """Forward pass: log-mel features → :class:`BackboneOutput`.

        Args:
            x: BAT input features, shape ``(B, 1, frames, n_mels)``. The
                encoder's ``_canonicalize_input`` transposes the house
                ``(B, 1, n_mels, frames)`` layout automatically.
            return_hidden: Also return every block's hidden state, for a head
                that fuses across layers. Unlike the :class:`ViTBackbone`
                arms, BAT's are already normalised — its blocks are post-norm,
                so each one ends in a LayerNorm — where the ViT states are raw
                pre-norm block outputs. A layer-fusing head's own per-layer
                norms sit on top either way.

        Returns:
            The batch's features in the shared backbone layout.
        """
        out = super().forward(input_features=x, output_hidden_states=return_hidden)
        grid_tokens = out.patch_tokens                       # (B, D, T, F)
        B, D, T, F = grid_tokens.shape
        # (B, D, T, F) -> (B, N, D), row-major over (T, F): the ordering
        # `focal_similarity_grid` folds back, so the round trip is exact.
        patch = grid_tokens.permute(0, 2, 3, 1).reshape(B, T * F, D)

        # BAT already emits per-layer states as (B, N+1, D) sequences in the
        # shared layout, so no reshaping is needed here.
        hidden = list(out.hidden_states) if return_hidden else None

        return BackboneOutput(
            cls=out.pooler_output, patch=patch, grid=(T, F), hidden=hidden
        )
