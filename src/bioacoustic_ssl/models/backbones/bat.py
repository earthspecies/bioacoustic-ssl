"""BAT, presented as a backbone — and the only place BAT meets the Hub.

The vendored encoder under ``..architectures.bat`` is plain torch: it knows the
architecture and nothing about where weights come from. This module is the
other half — :meth:`BatBackbone.from_pretrained` downloads the published
checkpoint into the repo's ``checkpoints/`` and loads it — so the split is the
same one ``ViTBackbone`` has, where ``ViTEncoder`` never reads a file either.
"""

from __future__ import annotations

import json
from typing import Any

import torch
from safetensors.torch import load_file

from ..architectures.bat.configuration_bat import BatConfig
from ..architectures.bat.modeling_bat import BatModel
from ..checkpoints import fetch_checkpoint
from ..interfaces import BackboneOutput

#: The published BAT ViT-B/16 (AudioSet-2M, ICML 2026) and the exact commit our
#: numbers were measured against. Pinned rather than ``"main"``: the revision is
#: part of the local cache path, so a bump here re-downloads instead of reusing
#: weights that no longer match.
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
        """Build the backbone from a :class:`BatConfig`, with random weights.

        Prefer :meth:`from_pretrained`, which brings both the geometry and the
        weights off the published checkpoint — so this arm needs no
        ``trainer.resume_from_checkpoint``. Direct construction is for tests,
        which build a tiny geometry offline.

        Args:
            config: A :class:`BatConfig`.
        """
        super().__init__(config)
        self._always_frozen: tuple[str, ...] = (
            () if config.pos_trainable else ("pos_embed",)
        )

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str = BAT_REPO_ID,
        revision: str = BAT_REVISION,
        **config_overrides: Any,
    ) -> "BatBackbone":
        """Build the backbone from the published checkpoint.

        Replaces the ``from_pretrained`` the vendored ``BatModel`` carried,
        which went through ``huggingface_hub``. The two files are fetched by
        :func:`~bioacoustic_ssl.models.checkpoints.fetch_checkpoint`, which
        caches them under ``checkpoints/<repo>@<revision>/`` in this clone and
        downloads only on the first call — so a fresh clone needs no manual
        setup step, and a cluster job with a warm ``$CKPT_DIR`` needs no
        network at all.

        The geometry comes from the checkpoint's own ``config.json`` rather
        than from our configs: there is exactly one released BAT, and letting
        a config restate its 12 layers and 768 dims would only create
        something that can disagree with the weights. ``config_overrides`` is
        for the settings that are genuinely ours to choose — ``grad_checkpoint``
        is the one the model configs pass.

        The load stays ``strict=True``, and that is the correctness gate for
        this whole arm: every key except ``pre_norm.*`` and ``attn.gate.*``
        collides name-for-name with our :class:`ViTEncoder`, so a lenient load
        is exactly how BAT's gates would go missing unnoticed. A mismatch
        between the checkpoint and the built module therefore fails loudly out
        of ``load_state_dict``.

        Args:
            repo_id: The HuggingFace repo holding ``config.json`` and
                ``model.safetensors``. Defaults to :data:`BAT_REPO_ID`.
            revision: Commit to pin. Defaults to :data:`BAT_REVISION`.
            **config_overrides: Applied on top of the checkpoint's config.

        Returns:
            The backbone, with every published weight loaded.
        """
        config_file = fetch_checkpoint(repo_id, "config.json", revision)
        weights_file = fetch_checkpoint(repo_id, "model.safetensors", revision)

        config_dict = json.loads(config_file.read_text(encoding="utf-8"))
        config_dict.update(config_overrides)

        model = cls(BatConfig(**config_dict))
        model.load_state_dict(load_file(weights_file), strict=True)
        return model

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
