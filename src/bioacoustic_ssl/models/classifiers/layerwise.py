from dataclasses import replace
from typing import Any

import torch
import torch.nn as nn

from ..interfaces import Backbone, BackboneOutput
from .prototypical import ProtoClassifier


class LayerFusion(nn.Module):
    """Replaces the last feature map with a learned weighting of all of them.

    Motivation:
        In an MAE the final encoder layers specialise for reconstruction, so
        the most linearly-separable / transferable features often live in a
        middle layer rather than the last one. This learns one scalar per
        block, softmax-normalises them, and combines every block's token
        sequence into a single representation. The learned weight vector also
        doubles as a readout of *where* the useful features sit — see
        :meth:`diagnostics`.

    It maps :class:`BackboneOutput` to :class:`BackboneOutput`, so whatever
    arm consumes it runs its own featurization unchanged. That is what makes a
    layerwise run a single-factor change from the corresponding plain run.

    Args:
        encoder: The backbone being fused over. Its ``depth`` and
            ``embed_dim`` are read at construction; no reference is kept.
        layer_norm: If ``True`` (default), apply an independent LayerNorm to
            each block's output before the weighted sum, so layers with
            different activation scales are comparable. Set ``False`` to
            weight the raw block outputs directly.
        fusion_layers: Restrict the fusion to the LAST ``k`` blocks instead of
            all of them. ``None`` (default) fuses every block, the published
            behaviour. Set it when a long run would otherwise let the softmax
            drift onto early blocks: at 100 k steps the full-XC head moved from
            centroid 8.50 to 7.20 and w(blocks 1-4) from 0.198 to 0.351 while
            downstream cmAP stayed flat and top-1 fell 0.014, whereas every
            per-task probe (which stops after 2.5-7.5 k steps) puts 0.55-0.88
            of its mass on blocks 9-12. Restricting the pool removes the early
            attractor instead of steering around it, and blocks 5-7 — dead in
            every head measured — go with it.
        norm_eps: Epsilon for those LayerNorms (default: 1e-6). They belong to
            the fusion, not to the encoder, so this is an argument here rather
            than something read off the backbone — every backbone in this repo
            uses 1e-6, so the default reproduces the published runs.

    Raises:
        ValueError: If ``fusion_layers`` is outside ``[1, encoder.depth]``.
    """

    def __init__(
        self,
        encoder: Backbone,
        layer_norm: bool = True,
        fusion_layers: int | None = None,
    ) -> None:
        super().__init__()
        self.depth = encoder.depth
        if fusion_layers is not None and not 1 <= fusion_layers <= self.depth:
            raise ValueError(
                f"fusion_layers must be in [1, depth={self.depth}], got {fusion_layers}"
            )
        # Number of blocks the fusion ranges over — the last `fusion_layers` of
        # them, or all of them when unset.
        self.num_layers: int = fusion_layers or self.depth
        # One learnable scalar per fused block, softmax-normalised at forward
        # time. Init at zeros → uniform softmax → equal-weight average to start.
        self.layer_weights = nn.Parameter(torch.zeros(self.num_layers))

        if layer_norm:
            self.layer_norms = nn.ModuleList([
                nn.LayerNorm(encoder.embed_dim)
                for _ in range(self.num_layers)
            ])
        else:
            self.layer_norms = None

    @property
    def fusion_blocks(self) -> list[int]:
        """1-based encoder-block index of each entry in ``layer_weights``.

        The identity ``[1..depth]`` unless ``fusion_layers`` restricted the
        fusion, in which case the weights refer to the LAST ``num_layers``
        blocks and every readout of them — logs, centroid, the notebooks — has
        to be offset by this, or a run that fuses blocks 8-12 is reported as one
        that fuses blocks 1-5. :meth:`diagnostics` applies the offset already.
        """
        return list(range(self.depth - self.num_layers + 1, self.depth + 1))

    def diagnostics(self) -> dict[str, float]:
        """The learned weighting, ready to log.

        This is how the fusion "additionally outputs" its weights: off the
        forward path, so every arm keeps a logits-only return and no loss or
        metric call site has to branch on which arm is in use.

        Returns:
            One ``layer_weights/block_NN`` entry per fused block, keyed by true
            encoder-block index, plus ``layer_weights/centroid`` — the
            weight-averaged block index, a single number for how deep the probe
            is reading. Detached and CPU-side; if the weights ever need to reach
            the loss (an entropy penalty on the softmax, say), they have to
            travel through the forward path instead.
        """
        w = torch.softmax(self.layer_weights.detach().float(), dim=0).cpu()
        blocks = self.fusion_blocks
        return {
            **{
                f"layer_weights/block_{b:02d}": float(v)
                for b, v in zip(blocks, w, strict=True)
            },
            "layer_weights/centroid": float(
                sum(b * float(v) for b, v in zip(blocks, w, strict=True))
            ),
        }

    def forward(self, o: BackboneOutput) -> BackboneOutput:
        """Fuse the per-block hidden states into a single feature map.

        Args:
            o: Backbone features for one batch, with
                :attr:`BackboneOutput.hidden` populated.

        Returns:
            The same batch with ``cls`` / ``patch`` replaced by the fused map
            and ``hidden`` cleared, so a downstream arm cannot accidentally
            read the unfused states.

        Raises:
            ValueError: If the backbone returned no hidden states.
        """
        if o.hidden is None:
            raise ValueError(
                "LayerFusion needs per-block hidden states. The classifier "
                "owning it must declare `needs_hidden = True` so the backbone "
                "is asked for them."
            )

        # Keep only the blocks the fusion ranges over. A no-op when
        # `fusion_layers` is unset, since `num_layers` is then the full depth.
        hidden = o.hidden[-self.num_layers:]

        if self.layer_norms is not None:
            hidden = [ln(h) for ln, h in zip(self.layer_norms, hidden, strict=True)]

        w = torch.softmax(self.layer_weights, dim=0)  # (L,)
        # Weighted sum accumulated over the block list, avoiding a materialised
        # (L, B, N+1, D) stack and its broadcast-product temporary. Kept
        # out-of-place so gradients still flow to ``layer_weights``.
        fused = w[0] * hidden[0]
        for i in range(1, len(hidden)):
            fused = fused + w[i] * hidden[i]  # (B, N+1, D)

        return replace(o, cls=fused[:, 0], patch=fused[:, 1:], hidden=None)


class LayerwiseProtoClassifier(ProtoClassifier):
    """Prototypical arm over a learned weighting of every block's feature map.

    An alternative to :class:`ProtoClassifier`, selected in its place. The only
    difference is which feature map reaches the prototypes: this one
    classifies the :class:`LayerFusion` output instead of the encoder's last
    layer, and reports the weighting it learned through :meth:`diagnostics`.
    Everything downstream of the fusion — the focal-similarity grid, the
    cosine prototypes, the mixer — is inherited untouched, which is what makes
    a layerwise run differ from a plain proto run in exactly one factor.

    The encoder stays frozen during probing; only the per-layer weights, the
    optional per-layer norms, and the prototype head are trained. Freezing
    needs no exception list for them: they are not under ``encoder.``, so
    :meth:`~bioacoustic_ssl.models.classifiers.Classifier.freeze_backbone`
    leaves them alone by construction.

    Args:
        encoder: The backbone this arm sits on. Its ``embed_dim`` and
            ``depth`` are read at construction.
        num_classes: Number of output classes (logits dimension).
        num_prototypes: Prototypes per class (default: 20).
        head_drop: Dropout applied to the feature grid before the head
            (default: 0.0).
        layer_norm: Per-block LayerNorm before the weighted sum. See
            :class:`LayerFusion`.
        fusion_layers: Restrict the fusion to the last ``k`` blocks. See
            :class:`LayerFusion`.
        norm_eps: Epsilon for the fusion's per-layer LayerNorms. See
            :class:`LayerFusion`.
        **proto_kwargs: Forwarded to :class:`PrototypicalFloat` — ``topk_k``,
            ``mixer``, ``proto_chunk``, ``non_negative_class_weight``.
    """

    #: The fusion reads every block, so the backbone must return them.
    needs_hidden: bool = True

    def __init__(
        self,
        encoder: Backbone,
        num_classes: int,
        num_prototypes: int = 20,
        head_drop: float = 0.0,
        layer_norm: bool = True,
        fusion_layers: int | None = None,
        **proto_kwargs: Any,
    ) -> None:
        super().__init__(
            encoder,
            num_classes=num_classes,
            num_prototypes=num_prototypes,
            head_drop=head_drop,
            **proto_kwargs,
        )
        self.fusion = LayerFusion(
            encoder,
            layer_norm=layer_norm,
            fusion_layers=fusion_layers
        )

    @property
    def fusion_blocks(self) -> list[int]:
        """1-based encoder-block index of each fusion weight.

        Delegates to :attr:`LayerFusion.fusion_blocks`.
        """
        return self.fusion.fusion_blocks

    def diagnostics(self) -> dict[str, float]:
        """The learned layer weighting, merged with the base arm's readouts.

        Returns:
            :meth:`LayerFusion.diagnostics` on top of whatever
            :class:`ProtoClassifier` reports (currently nothing), so an arm
            that later gains its own diagnostics keeps them.
        """
        return {**super().diagnostics(), **self.fusion.diagnostics()}

    def logits(self, o: BackboneOutput) -> torch.Tensor:
        """Fuse the per-block features, then classify them.

        Args:
            o: Backbone features for one batch, with
                :attr:`BackboneOutput.hidden` populated.

        Returns:
            Class logits, shape ``(B, num_classes)``.
        """
        return super().logits(self.fusion(o))
