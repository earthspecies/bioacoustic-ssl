"""The published ViT-B/16 baselines, as backbones.

Bird-MAE-Base and AudioMAE are architecturally identical to our
:class:`ViTEncoder` — verified bit-exact against the reference implementations —
so probing them needs no wrapper model, only their weights under our key names.
This module owns that mapping and the fetch, which makes a published baseline
one ``_target_`` away exactly as BAT is: the checkpoint lands in the repo's
``checkpoints/`` on first use and there is no conversion step to remember.

Nothing about the two published models is restated as a number. The one
transformation either needs, AudioMAE's re-gridded ``pos_embed``, is derived
from the encoder that was actually built (see :func:`_regridded_pos_embed`), so
changing ``img_size`` in a config cannot leave a stale grid behind.

``scripts/convert_external_ckpt.py`` still exists and still writes a
materialised ``.ckpt``; it is now a thin CLI over :func:`load_published_vit`.
"""

from dataclasses import dataclass
from typing import Any, Literal

import torch
from safetensors.torch import load_file

from ..checkpoints import fetch_checkpoint
from ..components import get_2d_sincos_pos_embed
from .vit import ViTBackbone


@dataclass(frozen=True)
class PublishedViT:
    """One released ViT-B/16 whose weights load into our :class:`ViTEncoder`.

    Args:
        repo_id: The HuggingFace repo holding the weights.
        revision: Commit to pin, so a rerun fetches the same tensors and the
            local cache path cannot outlive what it holds.
        regrid_pos_embed: Whether to replace the checkpoint's ``pos_embed``
            with a freshly generated sincos table. ``False`` keeps the
            checkpoint's own tensor, which is what makes the forward pass
            match the published model; see :func:`_regridded_pos_embed` for
            the one case that needs ``True``.
        filename: The weights file within the repo.
    """

    repo_id: str
    revision: str
    regrid_pos_embed: bool
    filename: str = "model.safetensors"


#: The baselines we probe. AudioMAE is taken from the community re-upload of the
#: paper's AS-2M ViT-B rather than from ``dl.fbaipublicfiles.com``: it is the
#: same encoder in ``safetensors`` form, and it is what our reported numbers
#: were measured against. Note that the MAE repo's ``mae_pretrain_vit_base.pth``
#: is the *image* MAE, not this model.
PUBLISHED_VITS: dict[str, PublishedViT] = {
    "birdmae_base": PublishedViT(
        repo_id="DBD-research-group/Bird-MAE-Base",
        revision="6cc416d1a7ae2af29b6b866499b3b047a8f01304",
        regrid_pos_embed=False,
    ),
    "audiomae": PublishedViT(
        repo_id="gaunernst/vit_base_patch16_1024_128.audiomae_as2m",
        revision="86ef4d1348c011e4814bbf51f4acfb3094296532",
        regrid_pos_embed=True,
    ),
}

#: Readout heads that belong to the released models and not to a probe.
#: ``fc_norm`` is Bird-MAE's mean-pooling readout — proto probing uses ``norm``
#: instead — and ``head.*`` is timm's classifier stub on the AudioMAE export.
DROP_PREFIXES = ("fc_norm.", "head.")


def _regridded_pos_embed(backbone: ViTBackbone, embed_dim: int) -> torch.Tensor:
    """Generate the sincos ``pos_embed`` AudioMAE's own recipe uses.

    AudioMAE ships a 1024-frame (513-token) table but probes 5 s clips at 512
    frames, regenerating the grid for that length
    (``main_finetune_esc.py``, "esc size: (8,32)"; Bird-MAE's ``vit.py`` does
    the same). The axes come out transposed relative to ours because both
    models generate positions with the mel axis first while flattening patch
    tokens time-first — a fixed quirk of the original AudioMAE code that the
    weights were trained with, so it has to be reproduced rather than
    corrected.

    Hence the transpose here rather than a literal ``(8, 32)``: the grid is
    read off the encoder that was built, so it follows ``img_size`` instead of
    silently disagreeing with it.

    Args:
        backbone: The freshly built encoder the weights will load into.
        embed_dim: Token width, read off the checkpoint's own tensor.

    Returns:
        The table, shape ``(1, num_patches + 1, embed_dim)``.
    """
    grid_h, grid_w = backbone.patch_embed.grid_size
    return get_2d_sincos_pos_embed(embed_dim, grid_w, grid_h, cls_token=True).unsqueeze(0)


def load_published_vit(model: Literal["birdmae_base", "audiomae"], **encoder_kwargs: Any) -> ViTBackbone:
    """Build a :class:`ViTBackbone` and fill it with a published baseline.

    The counterpart of
    :meth:`~bioacoustic_ssl.models.backbones.BatBackbone.from_pretrained` for
    the two baselines that *do* load into our encoder: the weights are fetched
    into ``checkpoints/`` on first use and loaded at construction, so an arm on
    one of these backbones needs no ``trainer.resume_from_checkpoint`` and no
    prior conversion run.

    Args:
        model: A key of :data:`PUBLISHED_VITS`.
        **encoder_kwargs: The geometry, forwarded to :class:`ViTBackbone`. The
            defaults already describe both baselines — ``(512, 128)`` input,
            patch 16, no QK-norm — so a caller that only wants the weights can
            omit them.

    Returns:
        The backbone, with every published weight loaded.

    Raises:
        KeyError: If ``model`` is not a known baseline.
    """
    if model not in PUBLISHED_VITS:
        raise KeyError(
            f"Unknown published ViT {model!r}. Known: {sorted(PUBLISHED_VITS)}. "
            "BAT is deliberately absent — it does not load into our ViTEncoder; "
            "use BatBackbone.from_pretrained."
        )
    published = PUBLISHED_VITS[model]
    weights_file = fetch_checkpoint(published.repo_id, published.filename, published.revision)

    state = load_file(weights_file)
    encoder_state = {k: v for k, v in state.items() if not k.startswith(DROP_PREFIXES)}

    backbone = ViTBackbone(**encoder_kwargs)
    if published.regrid_pos_embed:
        encoder_state["pos_embed"] = _regridded_pos_embed(
            backbone, encoder_state["pos_embed"].shape[-1]
        )

    # `strict=True` is the gate: it fails loudly if the published weights ever
    # stop matching the geometry the paired config assumes. `pos_embed` is a
    # persistent buffer, so the checkpoint's tensor overwrites the generated one
    # here — which is what makes the forward pass match the published model.
    backbone.load_state_dict(encoder_state, strict=True)
    return backbone
