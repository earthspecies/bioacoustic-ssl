import torch
import torch.nn as nn

from ..interfaces import Backbone, BackboneOutput
from .base import Classifier
from .features import cls_gap_pool, cls_pool, gap_pool


class LinearClassifier(Classifier):
    """Backbone + a single linear layer over a pooled token representation.

    The composed replacement for
    ``ViTClassifier`` (now frozen in ``tests/utils/legacy_models.py``). The
    pooling choice and the input-dimension arithmetic it implies live together
    here, so the layer cannot disagree with the dimension it was built at —
    the failure the old ``embed_dim * (2 if pool == "cls_gap" else 1)`` line
    invited by sitting in a different class from the pooling itself.

    The layer is mounted at ``head``, keeping the ``head.weight`` /
    ``head.bias`` names the fused class gave it.

    Args:
        encoder: The backbone this arm sits on. Only its ``embed_dim`` is read
            at construction.
        num_classes: Number of output classes (logits dimension).
        pool: Token pooling strategy.
              ``"cls"`` — CLS token (default, standard ViT).
              ``"gap"`` — global average of patch tokens.
              ``"cls_gap"`` — concatenation of both (doubles the input dim).
        head_drop: Dropout applied before the linear layer (default: 0.0).

    Raises:
        ValueError: If ``pool`` is not one of the three known strategies.
    """

    _POOLS = {"cls": cls_pool, "gap": gap_pool, "cls_gap": cls_gap_pool}

    def __init__(
        self,
        encoder: Backbone,
        num_classes: int,
        pool: str = "cls",
        head_drop: float = 0.0,
    ) -> None:
        super().__init__(encoder)
        if pool not in self._POOLS:
            raise ValueError(
                f"Unknown pool strategy '{pool}'. "
                f"Choose from: {', '.join(map(repr, self._POOLS))}."
            )
        self.pool = pool
        self.head_drop = nn.Dropout(head_drop)
        self.head = nn.Linear(self.in_dim(encoder.embed_dim, pool), num_classes)

        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    @staticmethod
    def in_dim(embed_dim: int, pool: str) -> int:
        """Input width the linear layer needs for a given pooling strategy.

        Args:
            embed_dim: The backbone's token width.
            pool: One of the strategies in :attr:`_POOLS`.

        Returns:
            ``embed_dim``, doubled for ``"cls_gap"``.
        """
        return embed_dim * (2 if pool == "cls_gap" else 1)

    def logits(self, o: BackboneOutput) -> torch.Tensor:
        """Map backbone features to class logits.

        Args:
            o: Backbone features for one batch.

        Returns:
            Class logits, shape ``(B, num_classes)``.
        """
        return self.head(self.head_drop(self._POOLS[self.pool](o)))
