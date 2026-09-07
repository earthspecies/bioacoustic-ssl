from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..interfaces import Backbone, BackboneOutput
from .base import Classifier
from .features import focal_similarity_grid


class PrototypicalFloat(nn.Module):  # protofloat
    """Cosine-prototype head: per-class prototypes, top-k spatial pooling, mixer.

    ``mixer`` selects how pooled prototype activations become class logits:

    ``"dense"`` (default)
        One ``nn.Linear(num_prototypes * num_classes, num_classes)`` — every
        class's logit is a learned combination of *every* prototype. This is
        what all published probes in this repo used and it is kept as the
        default so their results stay reproducible.

    ``"block_diagonal"``
        Each class's logit reads only its own ``num_prototypes`` prototypes
        (the standard PPNet formulation), so the mixer is
        ``num_prototypes * num_classes + num_classes`` parameters instead of
        ``num_prototypes * num_classes**2``. Required above a few hundred
        classes: at Xeno-Canto's 11 737 species with 20 prototypes the dense
        mixer is 2.755 **billion** parameters, against 0.25 M here. Prototypes
        are laid out class-major, i.e. prototype ``c * num_prototypes + p``
        belongs to class ``c``.

    ``non_negative_class_weight`` (only meaningful with ``mixer="block_diagonal"``)
        Mirrors ``NonNegativeLinear`` in AudioProtoPNet: ``class_weight`` is
        passed through ``F.relu`` at forward time, so a prototype can only add
        positive evidence toward its own class, never count against it. The
        ReLU is applied in ``forward`` rather than clamped onto the stored
        parameter so gradients stay well-defined and optimizer state (e.g.
        Adam moments) isn't fought after every step. Off by default so
        existing block_diagonal runs are unaffected; when enabled,
        ``class_weight`` is initialised into ``[0, bound)`` instead of
        ``(-bound, bound)`` so no entries start dead at zero gradient.
        ``class_bias`` is left unconstrained either way, matching
        ``NonNegativeLinear`` (bias is never ReLU'd there).

    ``proto_chunk`` bounds peak activation memory. The cosine similarities are a
    ``(B, num_prototypes * num_classes, H, W)`` tensor — 0.3 GB in bf16 at
    PER's 132 classes and batch 256, but **30.8 GB** at Xeno-Canto's 11 737,
    which no GPU has room for. Since top-k pooling is independent per prototype,
    computing the similarities in chunks along the prototype axis is exact, not
    an approximation: ``proto_chunk=4096`` caps that tensor at 0.54 GB. Leave it
    ``None`` (default) to compute in one shot, which is what every published
    probe did.
    """

    def __init__(
        self,
        dim: int,
        num_prototypes: int,
        num_classes: int,
        topk_k: int = 1,
        mixer: str = "dense",
        proto_chunk: int | None = None,
        non_negative_class_weight: bool = False,
    ) -> None:
        super().__init__()
        if mixer not in ("dense", "block_diagonal"):
            raise ValueError(f"mixer must be 'dense' or 'block_diagonal', got {mixer!r}")
        if non_negative_class_weight and mixer != "block_diagonal":
            raise ValueError(
                "non_negative_class_weight is only meaningful with "
                "mixer='block_diagonal' (the dense mixer has no per-class "
                "weight to constrain)."
            )
        self.num_classes = num_classes
        self.num_prototypes_per_class = num_prototypes
        self.num_prototypes_total = num_prototypes * num_classes
        self.topk_k = topk_k
        self.mixer = mixer
        self.proto_chunk = proto_chunk
        self.non_negative_class_weight = non_negative_class_weight

        # 1x1 convolutional kernels
        self.prototype_vectors = nn.Parameter(torch.randn(
            self.num_prototypes_total, dim, 1, 1) * 0.02)

        if mixer == "dense":
            self.linear = nn.Linear(self.num_prototypes_total, num_classes)
        else:
            # Same fan-in as one row of the dense mixer would see for its own
            # class, so the initial logit scale matches nn.Linear's default.
            bound = num_prototypes ** -0.5
            if non_negative_class_weight:
                # [0, bound) rather than (-bound, bound): forward() ReLUs this
                # weight, so a symmetric init would start ~half the entries at
                # exactly 0 with exactly 0 gradient (dead on arrival).
                class_weight_init = torch.empty(num_classes, num_prototypes).uniform_(0, bound)
            else:
                class_weight_init = torch.empty(num_classes, num_prototypes).uniform_(-bound, bound)
            self.class_weight = nn.Parameter(class_weight_init)
            self.class_bias = nn.Parameter(
                torch.empty(num_classes).uniform_(-bound, bound))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2: #for cls-input
            x = x[:, :, None, None]

        # standard cosine similarity (activation) - NO BINARIZATION
        x_norm = F.normalize(x, dim=1)
        B = x_norm.shape[0]
        k = self.topk_k if self.training else 1

        chunk = self.proto_chunk
        if chunk is None or chunk >= self.num_prototypes_total:
            p_norm = F.normalize(self.prototype_vectors, dim=1)  # directly normalize, no _binarise()
            act = F.conv2d(x_norm, p_norm)              # (B, P, H, W)

            # pooling & classification as before
            P = act.shape[1]
            act = act.view(B, P, -1)

            # top-k pooling: taking the mean of the k strongest hits
            pooled = act.topk(k, dim=-1).values.mean(-1)
        else:
            # Same computation, one slice of the prototype axis at a time, so the
            # (B, P, H, W) similarity tensor is never materialised in full. Exact:
            # both the cosine similarity and the top-k-over-space pooling are
            # independent per prototype.
            pooled = torch.cat([
                F.conv2d(x_norm, F.normalize(self.prototype_vectors[start:start + chunk], dim=1))
                 .view(B, -1, x_norm.shape[-2] * x_norm.shape[-1])
                 .topk(k, dim=-1).values.mean(-1)
                for start in range(0, self.num_prototypes_total, chunk)
            ], dim=1)

        if self.mixer == "dense":
            return self.linear(pooled)
        # (B, C, P) * (C, P) summed over P — each class sees only its own block.
        pooled = pooled.view(B, self.num_classes, self.num_prototypes_per_class)
        class_weight = F.relu(self.class_weight) if self.non_negative_class_weight else self.class_weight
        return (pooled * class_weight).sum(-1) + self.class_bias


class ProtoClassifier(Classifier):
    """Backbone + :class:`PrototypicalFloat` over the focal-similarity grid.

    The composed replacement for
    ``ViTProtoFloat`` and ``BatProtoFloat`` (now frozen in
    ``tests/utils/legacy_models.py``), which
    were the same head hand-copied onto two backbones. Here the head and the
    featurization are written once and the backbone is a constructor argument,
    so ``ProtoClassifier(ViTBackbone(...))`` and
    ``ProtoClassifier(BatBackbone(...))`` are provably the same probe.

    The head is mounted at ``head``, so its parameters keep the names the
    fused classes gave them — ``head.prototype_vectors``, ``head.linear.*``
    or ``head.class_weight`` / ``head.class_bias`` depending on the mixer.

    Args:
        encoder: The backbone this arm sits on. Only its ``embed_dim`` is read
            at construction.
        num_classes: Number of output classes (logits dimension).
        num_prototypes: Prototypes per class (default: 20).
        head_drop: Dropout applied to the feature grid before the head
            (default: 0.0).
        **proto_kwargs: Forwarded to :class:`PrototypicalFloat` — ``topk_k``,
            ``mixer``, ``proto_chunk``, ``non_negative_class_weight``.
    """

    def __init__(
        self,
        encoder: Backbone,
        num_classes: int,
        num_prototypes: int = 20,
        head_drop: float = 0.0,
        **proto_kwargs: Any,
    ) -> None:
        super().__init__(encoder)
        self.head_drop = nn.Dropout(head_drop)
        self.head = PrototypicalFloat(
            encoder.embed_dim, num_prototypes, num_classes, **proto_kwargs
        )

    def logits(self, o: BackboneOutput) -> torch.Tensor:
        """Map backbone features to class logits.

        Args:
            o: Backbone features for one batch.

        Returns:
            Class logits, shape ``(B, num_classes)``.
        """
        return self.head(self.head_drop(focal_similarity_grid(o)))
