import torch
import torch.nn as nn

from ..interfaces import Backbone, BackboneOutput


class Classifier(nn.Module):
    """A backbone under a classification head.

    Subclasses implement :meth:`logits` and set :attr:`needs_hidden` if they
    read per-block hidden states. They are free to name their own submodules;
    the only reserved name is ``encoder``.

    Args:
        encoder: The backbone, already constructed. Mounted at ``encoder``, so
            every parameter that is *not* under that prefix is head-side by
            definition.
    """

    #: Whether this arm reads per-block hidden states. Subclasses that fuse
    #: across layers override it; the backbone is asked for them only then.
    needs_hidden: bool = False

    def __init__(self, encoder: Backbone) -> None:
        super().__init__()
        self.encoder = encoder

    def logits(self, o: BackboneOutput) -> torch.Tensor:
        """Map backbone features to class logits. Implemented by subclasses.

        This is the half that differs between arms. Call :meth:`forward`
        instead unless you are composing arms — a subclass that transforms the
        features before classifying them (see
        :class:`~bioacoustic_ssl.models.classifiers.LayerwiseProtoClassifier`)
        does so by overriding this and delegating up.

        Args:
            o: Backbone features for one batch.

        Returns:
            Class logits, shape ``(B, num_classes)``.

        Raises:
            NotImplementedError: Always, on the base class.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement logits(BackboneOutput)."
        )

    def freeze_backbone(self, freeze: bool = True) -> None:
        """Freeze (or unfreeze) the backbone, leaving the head side trainable.

        Useful for linear probing: call once after loading pretrained weights
        and before constructing the optimizer so that only head-side
        parameters appear in the parameter groups.

        There is no exception list, and adding a head-side parameter never
        needs one — "backbone" is exactly ``self.encoder``.

        Args:
            freeze: ``True`` (default) to freeze the backbone; ``False`` to
                    unfreeze it (e.g., to switch from linear probing to full
                    fine-tuning).
        """
        self.encoder.freeze(freeze)

    def diagnostics(self) -> dict[str, float]:
        """Scalars worth logging each validation pass.

        Overridden by arms with something to report — see
        :meth:`~bioacoustic_ssl.models.classifiers.LayerFusion.diagnostics`.
        Keeping this off :meth:`forward` is what lets every arm return logits
        only, so no loss or metric call site branches on which arm is in use.

        Returns:
            An empty mapping on the base class.
        """
        return {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass: input features → class logits.

        Args:
            x: Input batch in whatever layout the backbone expects — a
                ``(B, C, H, W)`` spectrogram for the ViT arms.

        Returns:
            Class logits, shape ``(B, num_classes)``.
        """
        return self.logits(self.encoder(x, return_hidden=self.needs_hidden))
