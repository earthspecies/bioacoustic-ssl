import torch

from ..interfaces import BackboneOutput


def cls_pool(o: BackboneOutput) -> torch.Tensor:
    """The CLS embedding — standard ViT pooling.

    Args:
        o: Backbone features for one batch.

    Returns:
        Shape ``(B, D)``.
    """
    return o.cls


def gap_pool(o: BackboneOutput) -> torch.Tensor:
    """Global average of the patch tokens.

    Args:
        o: Backbone features for one batch.

    Returns:
        Shape ``(B, D)``.
    """
    return o.patch.mean(dim=1)


def cls_gap_pool(o: BackboneOutput) -> torch.Tensor:
    """CLS embedding concatenated with the patch-token average.

    Args:
        o: Backbone features for one batch.

    Returns:
        Shape ``(B, 2D)`` — a head pooling this way must double its input
        dimension accordingly.
    """
    return torch.cat([o.cls, o.patch.mean(dim=1)], dim=-1)


def focal_similarity_grid(o: BackboneOutput) -> torch.Tensor:
    """Patch tokens minus the CLS embedding, folded back into a token grid.

    The "focal similarity" input the prototypical head scores against: the
    CLS embedding stands in for the clip-level context, so subtracting it
    leaves what is locally distinctive about each patch.

    Folding relies on :attr:`BackboneOutput.patch` being row-major over the
    grid, which both backbones guarantee. The subtraction is elementwise, so
    doing it before the fold rather than after is bit-identical — which is what
    lets this one function replace the per-backbone copies that operated on
    each backbone's native layout.

    Args:
        o: Backbone features for one batch.

    Returns:
        Shape ``(B, D, H, W)``.
    """
    z = o.patch - o.cls.unsqueeze(1)                      # (B, N, D)
    return z.permute(0, 2, 1).reshape(z.shape[0], -1, *o.grid)
