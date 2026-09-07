"""Equivalence tests for the composed classifier arms.

The four fused classifier classes (``ViTClassifier``, ``ViTProtoFloat``,
``ViTProtoLayerwise``, ``BatProtoFloat``) have been replaced by
:class:`Classifier` subclasses that take a backbone as an argument. Every
published number in this repo was measured with the fused classes, so the
replacement is only trustworthy if it is not a re-implementation that happens
to agree — it has to be the *same* arithmetic on the *same* weights.

The fused classes therefore still exist, frozen, in
:mod:`tests.utils.legacy_models` — out of the shipped package, but here so this
comparison keeps running rather than becoming a claim nobody rechecks.

That is what these tests pin, in the order the properties matter:

1. :func:`remap_legacy_state_dict` is a total, collision-free renaming of a
   fused model's state dict onto the composed arm's keys, loadable with
   ``strict=True``. Strictness is the point: a lenient load would let a
   silently dropped tensor pass as agreement.
2. Loaded that way, the composed arm reproduces the fused one **bit-exactly**
   on the same input, for all four arms.
3. The behaviour that motivated the refactor actually holds — freezing needs no
   name-prefix exception list, the layerwise arm reports its weights off the
   forward path, and an arm declaring ``needs_hidden`` is what makes the
   backbone compute hidden states.

Run with::

    uv run pytest tests/unittests/test_classifier_composition.py
"""

from __future__ import annotations

import re

import pytest
import torch

from bioacoustic_ssl.models import (
    BatBackbone,
    BatConfig,
    BatModel,
    LayerFusion,
    LayerwiseProtoClassifier,
    LinearClassifier,
    ProtoClassifier,
    ViTBackbone,
    load_pretrained_encoder,
)
from bioacoustic_ssl.models.migration import (
    is_legacy_state_dict,
    remap_legacy_state_dict,
)
from bioacoustic_ssl.models.utils.lr_decay import param_groups_lrd
from tests.utils.legacy_models import (
    BatProtoFloat,
    ViTClassifier,
    ViTProtoFloat,
    ViTProtoLayerwise,
)

# Tiny stand-in for the real ViT-B/16 geometry: a (2, 4) token grid instead of
# (8, 32) and 2 blocks instead of 12, so a test is milliseconds rather than
# seconds. `drop_path_rate` is left at 0 and every model is put in eval mode —
# stochastic depth and dropout would otherwise make "bit-exact" meaningless.
ENCODER_KWARGS = dict(
    img_size=(32, 64),
    patch_size=16,
    in_chans=1,
    embed_dim=32,
    depth=2,
    num_heads=4,
    mlp_ratio=2.0,
    drop_path_rate=0.0,
    norm_eps=1e-6,
    pos_embed_type="sinusoidal_2d",
    qkv_norm=True,
)
NUM_CLASSES = 5
NUM_PROTOTYPES = 3
BATCH = 2


def _vit_input() -> torch.Tensor:
    """A fixed random spectrogram batch matching :data:`ENCODER_KWARGS`.

    Returns:
        Shape ``(BATCH, 1, 32, 64)``.
    """
    torch.manual_seed(1234)
    return torch.randn(BATCH, 1, *ENCODER_KWARGS["img_size"])


def _vit(arm: type, **kwargs) -> object:
    """Build a classifier arm over a fresh tiny ViT backbone.

    Args:
        arm: A :class:`Classifier` subclass.
        **kwargs: Its arguments, minus ``encoder``.

    Returns:
        The arm, in eval mode.
    """
    return arm(ViTBackbone(**ENCODER_KWARGS), **kwargs).eval()


# Each arm as (build fused, build composed). Weights are never compared between
# the two — the fused model's are copied into the composed one via the remap,
# which is the property under test.
VIT_ARMS = [
    pytest.param(
        lambda: ViTClassifier(num_classes=NUM_CLASSES, pool="cls", **ENCODER_KWARGS),
        lambda: _vit(LinearClassifier, num_classes=NUM_CLASSES, pool="cls"),
        id="linear-cls",
    ),
    pytest.param(
        lambda: ViTClassifier(num_classes=NUM_CLASSES, pool="cls_gap", **ENCODER_KWARGS),
        lambda: _vit(LinearClassifier, num_classes=NUM_CLASSES, pool="cls_gap"),
        id="linear-cls_gap",
    ),
    pytest.param(
        lambda: ViTProtoFloat(
            num_classes=NUM_CLASSES, num_prototypes=NUM_PROTOTYPES, **ENCODER_KWARGS
        ),
        lambda: _vit(
            ProtoClassifier, num_classes=NUM_CLASSES, num_prototypes=NUM_PROTOTYPES
        ),
        id="proto-dense",
    ),
    pytest.param(
        lambda: ViTProtoFloat(
            num_classes=NUM_CLASSES,
            num_prototypes=NUM_PROTOTYPES,
            mixer="block_diagonal",
            non_negative_class_weight=True,
            **ENCODER_KWARGS,
        ),
        lambda: _vit(
            ProtoClassifier,
            num_classes=NUM_CLASSES,
            num_prototypes=NUM_PROTOTYPES,
            mixer="block_diagonal",
            non_negative_class_weight=True,
        ),
        id="proto-blockdiag",
    ),
    pytest.param(
        lambda: ViTProtoLayerwise(
            num_classes=NUM_CLASSES,
            num_prototypes=NUM_PROTOTYPES,
            layer_norm=True,
            **ENCODER_KWARGS,
        ),
        lambda: _vit(
            LayerwiseProtoClassifier,
            num_classes=NUM_CLASSES,
            num_prototypes=NUM_PROTOTYPES,
            layer_norm=True,
        ),
        id="layerwise",
    ),
    pytest.param(
        lambda: ViTProtoLayerwise(
            num_classes=NUM_CLASSES,
            num_prototypes=NUM_PROTOTYPES,
            layer_norm=False,
            fusion_layers=1,
            **ENCODER_KWARGS,
        ),
        lambda: _vit(
            LayerwiseProtoClassifier,
            num_classes=NUM_CLASSES,
            num_prototypes=NUM_PROTOTYPES,
            layer_norm=False,
            fusion_layers=1,
        ),
        id="layerwise-restricted-nonorm",
    ),
]


@pytest.mark.parametrize("build_fused, build_composed", VIT_ARMS)
def test_remap_is_a_total_renaming(build_fused, build_composed) -> None:
    """Every fused key maps onto exactly the composed model's key set.

    Set equality both ways, so neither a dropped tensor nor an
    unaccounted-for new parameter can hide.
    """
    fused, composed = build_fused().eval(), build_composed()

    remapped = remap_legacy_state_dict(fused.state_dict())

    assert set(remapped) == set(composed.state_dict()), (
        "remap does not cover the composed model's parameters exactly; "
        f"only in remap: {sorted(set(remapped) - set(composed.state_dict()))}, "
        f"only in model: {sorted(set(composed.state_dict()) - set(remapped))}"
    )


@pytest.mark.parametrize("build_fused, build_composed", VIT_ARMS)
def test_composed_matches_fused_bit_exactly(build_fused, build_composed) -> None:
    """Same weights, same input, bit-identical logits.

    ``strict=True`` on the load is half the assertion: it proves the remap is
    complete before the numbers are compared at all.
    """
    fused, composed = build_fused().eval(), build_composed()
    composed.load_state_dict(remap_legacy_state_dict(fused.state_dict()), strict=True)

    x = _vit_input()
    with torch.no_grad():
        expected, actual = fused(x), composed(x)

    assert actual.shape == (BATCH, NUM_CLASSES)
    assert torch.equal(actual, expected), (
        "composed model diverges from the fused class; max abs diff "
        f"{(actual - expected).abs().max().item():.3e}"
    )


def test_encoder_keys_match_pretraining_checkpoint_layout() -> None:
    """A composed model's backbone keys are exactly an MAE checkpoint's.

    This is what makes :func:`load_pretrained_encoder` a filtered load with no
    key rewriting, where the fused classes needed the ``encoder.``-stripping
    snippet both eval scripts carried by hand.
    """
    from bioacoustic_ssl.models import MAE

    composed = _vit(ProtoClassifier, num_classes=NUM_CLASSES)
    mae = MAE(
        img_size=ENCODER_KWARGS["img_size"],
        patch_size=ENCODER_KWARGS["patch_size"],
        in_chans=ENCODER_KWARGS["in_chans"],
        encoder_embed_dim=ENCODER_KWARGS["embed_dim"],
        encoder_depth=ENCODER_KWARGS["depth"],
        encoder_num_heads=ENCODER_KWARGS["num_heads"],
        mlp_ratio=ENCODER_KWARGS["mlp_ratio"],
        norm_eps=ENCODER_KWARGS["norm_eps"],
        pos_embed_type=ENCODER_KWARGS["pos_embed_type"],
        qkv_norm=ENCODER_KWARGS["qkv_norm"],
    )

    checkpoint_encoder_keys = {
        k for k in mae.state_dict() if k.startswith("encoder.")
    }
    model_encoder_keys = {
        k for k in composed.state_dict() if k.startswith("encoder.")
    }

    assert model_encoder_keys == checkpoint_encoder_keys

    missing, unexpected = load_pretrained_encoder(composed, mae.state_dict())
    assert (missing, unexpected) == ([], [])


def test_load_pretrained_encoder_rejects_a_non_pretraining_state() -> None:
    """A state dict with no ``encoder.*`` keys is an error, not a silent no-op."""
    composed = _vit(ProtoClassifier, num_classes=NUM_CLASSES)
    with pytest.raises(KeyError, match="No 'encoder.[*]' keys"):
        load_pretrained_encoder(composed, {"blocks.0.norm1.weight": torch.zeros(1)})


# --------------------------------------------------------------------------
# The properties the refactor was for.
# --------------------------------------------------------------------------


def test_freezing_needs_no_exception_list() -> None:
    """``freeze_backbone`` leaves the whole head trainable, fusion included.

    The fused layerwise class needed ``freeze_backbone`` overridden with an
    explicit ``("head", "layer_weights", "layer_norms")`` allowlist, because
    its fusion parameters sat outside ``head.*``. Here the rule is the
    complement — head-side is whatever is not under ``encoder.`` — so no
    allowlist can fall behind the parameters an arm adds.
    """
    composed = _vit(
        LayerwiseProtoClassifier,
        num_classes=NUM_CLASSES,
        num_prototypes=NUM_PROTOTYPES,
    )
    composed.freeze_backbone()

    trainable = {n for n, p in composed.named_parameters() if p.requires_grad}
    assert trainable == {
        n for n in dict(composed.named_parameters()) if not n.startswith("encoder.")
    }
    # Specifically the parameters the old allowlist had to name.
    assert "fusion.layer_weights" in trainable
    assert any(n.startswith("fusion.layer_norms.") for n in trainable)
    assert not any(n.startswith("encoder.") for n in trainable)

    composed.freeze_backbone(False)
    assert all(p.requires_grad for p in composed.parameters())


def test_layerwise_reports_its_weights_off_forward() -> None:
    """The learned weighting is readable without changing the forward signature.

    ``diagnostics`` also has to apply the ``fusion_layers`` offset, or a run
    fusing the last block would be logged as one fusing the first.
    """
    composed = _vit(
        LayerwiseProtoClassifier,
        num_classes=NUM_CLASSES,
        num_prototypes=NUM_PROTOTYPES,
        fusion_layers=1,
    )

    # forward still returns logits only, so no loss call site branches.
    with torch.no_grad():
        assert composed(_vit_input()).shape == (BATCH, NUM_CLASSES)

    diag = composed.diagnostics()
    depth = ENCODER_KWARGS["depth"]
    # Restricted to the last block, so the key is that block's true index.
    assert set(diag) == {f"layer_weights/block_{depth:02d}", "layer_weights/centroid"}
    assert diag[f"layer_weights/block_{depth:02d}"] == pytest.approx(1.0)
    assert diag["layer_weights/centroid"] == pytest.approx(float(depth))

    # A head with nothing to report says so, rather than the caller having to
    # getattr its way around the model.
    plain = _vit(ProtoClassifier, num_classes=NUM_CLASSES)
    assert plain.diagnostics() == {}


def test_needs_hidden_drives_the_backbone() -> None:
    """Hidden states are computed because the arm asked, not by class identity."""
    encoder = ViTBackbone(**ENCODER_KWARGS).eval()
    x = _vit_input()

    with torch.no_grad():
        assert encoder(x, return_hidden=False).hidden is None
        hidden = encoder(x, return_hidden=True).hidden

    assert hidden is not None and len(hidden) == ENCODER_KWARGS["depth"]

    assert ProtoClassifier.needs_hidden is False
    assert LinearClassifier.needs_hidden is False
    assert LayerwiseProtoClassifier.needs_hidden is True


def test_fusion_without_hidden_states_is_an_error() -> None:
    """A misdeclared arm fails loudly instead of fusing the wrong thing."""
    from bioacoustic_ssl.models.interfaces import BackboneOutput

    encoder = ViTBackbone(**ENCODER_KWARGS).eval()
    fusion = LayerFusion(encoder)
    with torch.no_grad():
        out: BackboneOutput = encoder(_vit_input(), return_hidden=False)

    with pytest.raises(ValueError, match="needs per-block hidden states"):
        fusion(out)


def test_fusion_layers_out_of_range_is_rejected() -> None:
    """``fusion_layers`` is validated against the encoder's real depth."""
    encoder = ViTBackbone(**ENCODER_KWARGS)
    with pytest.raises(ValueError, match=r"fusion_layers must be in \[1, depth=2\]"):
        LayerFusion(encoder, fusion_layers=ENCODER_KWARGS["depth"] + 1)


def test_unknown_pool_is_rejected() -> None:
    """The pooling name and the dimension it implies are checked in one place."""
    encoder = ViTBackbone(**ENCODER_KWARGS)
    with pytest.raises(ValueError, match="Unknown pool strategy"):
        LinearClassifier(encoder, num_classes=NUM_CLASSES, pool="mean")


# --------------------------------------------------------------------------
# BAT. Same properties, but the fused class loads from the Hub in __init__, so
# the network call is replaced with a tiny locally-built encoder.
# --------------------------------------------------------------------------

BAT_CONFIG_KWARGS = dict(
    input_shape=(64, 32),
    patch_size=(16, 16),
    hidden_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    mlp_ratio=2,
    drop_path_rate=0.0,
    chunk_time_patches=64,
    pos_trainable=False,
)


@pytest.fixture
def local_bat(monkeypatch: pytest.MonkeyPatch) -> BatConfig:
    """Make ``from_pretrained`` build a tiny local encoder instead of a Hub one.

    Args:
        monkeypatch: pytest's patching fixture.

    Returns:
        The config the stubbed loader builds against.
    """
    config = BatConfig(**BAT_CONFIG_KWARGS)

    def _local(cls, repo_id, revision=None, **overrides):
        torch.manual_seed(7)
        return cls(BatConfig(**BAT_CONFIG_KWARGS))

    monkeypatch.setattr(BatModel, "from_pretrained", classmethod(_local))
    return config


def _bat_input() -> torch.Tensor:
    """A fixed random log-mel batch matching :data:`BAT_CONFIG_KWARGS`.

    Returns:
        Shape ``(BATCH, 1, 64, 32)``.
    """
    torch.manual_seed(99)
    return torch.randn(BATCH, 1, *BAT_CONFIG_KWARGS["input_shape"])


def test_bat_composed_matches_fused_bit_exactly(local_bat: BatConfig) -> None:
    """The BAT arm agrees too, which is the copy-paste this refactor removes.

    ``BatProtoFloat`` re-implemented the focal-similarity grid against BAT's
    native ``(B, D, T, F)`` layout; the composed arm runs the shared
    :func:`focal_similarity_grid` over the normalised ``(B, N, D)`` sequence.
    Same numbers, one implementation.
    """
    fused = BatProtoFloat(
        num_classes=NUM_CLASSES, num_prototypes=NUM_PROTOTYPES
    ).eval()
    composed = ProtoClassifier(
        BatBackbone(BatConfig(**BAT_CONFIG_KWARGS)),
        num_classes=NUM_CLASSES,
        num_prototypes=NUM_PROTOTYPES,
    ).eval()

    # BAT's fused class already nested its backbone at `encoder` and its head
    # at `head`, so this arm needs no remap at all.
    composed.load_state_dict(fused.state_dict(), strict=True)

    x = _bat_input()
    with torch.no_grad():
        expected, actual = fused(x), composed(x)

    assert actual.shape == (BATCH, NUM_CLASSES)
    assert torch.equal(actual, expected), (
        "composed BAT model diverges from BatProtoFloat; max abs diff "
        f"{(actual - expected).abs().max().item():.3e}"
    )


def test_bat_pos_embed_stays_frozen_when_unfreezing(local_bat: BatConfig) -> None:
    """Unfreezing for finetuning must not start training a fixed sincos grid."""
    composed = ProtoClassifier(
        BatBackbone(BatConfig(**BAT_CONFIG_KWARGS)), num_classes=NUM_CLASSES
    )

    composed.freeze_backbone(False)
    frozen = {n for n, p in composed.named_parameters() if not p.requires_grad}
    assert frozen == {"encoder.pos_embed"}


def test_bat_can_serve_a_layerwise_head(local_bat: BatConfig) -> None:
    """Fusion over BAT works without touching the vendored file.

    ``BatModel`` computes per-layer states behind ``output_hidden_states``, so
    the backbone adapter can serve them — a combination the fused classes had
    no expression for, since ``ViTProtoLayerwise`` was a ``ViTEncoder``
    subclass.
    """
    composed = LayerwiseProtoClassifier(
        BatBackbone(BatConfig(**BAT_CONFIG_KWARGS)),
        num_classes=NUM_CLASSES,
        num_prototypes=NUM_PROTOTYPES,
    ).eval()

    with torch.no_grad():
        logits = composed(_bat_input())

    assert logits.shape == (BATCH, NUM_CLASSES)
    diag = composed.diagnostics()
    assert len(diag) == BAT_CONFIG_KWARGS["num_hidden_layers"] + 1


def test_backbone_scalars_are_derived_from_the_built_encoder() -> None:
    """``embed_dim`` / ``depth`` describe the real modules.

    They are read off the constructed encoder rather than remembered from the
    constructor kwargs, so there is no second description of the geometry that
    could drift from it — which is what removing ``EncoderSpec`` bought.

    These two are the whole backbone surface an arm reads. Anything an arm
    chooses for itself is its own argument: see
    :func:`test_fusion_owns_its_norm_eps`.
    """
    encoder = ViTBackbone(**ENCODER_KWARGS)

    assert encoder.embed_dim == ENCODER_KWARGS["embed_dim"] == encoder.norm.normalized_shape[0]
    assert encoder.depth == ENCODER_KWARGS["depth"] == len(encoder.blocks)
    assert not hasattr(encoder, "norm_eps")


def test_fusion_owns_its_norm_eps() -> None:
    """The fusion's LayerNorm epsilon is its own argument, not the encoder's.

    It was only ever read off the backbone because the fused
    ``ViTProtoLayerwise`` took it from ``encoder_kwargs``. The norms belong to
    the fusion, so the default has to reproduce the published runs (every
    backbone config in this repo sets 1e-6) while remaining independently
    settable.
    """
    encoder = ViTBackbone(**ENCODER_KWARGS)

    default = LayerFusion(encoder)
    assert all(ln.eps == 1e-6 for ln in default.layer_norms)

    custom = LayerFusion(encoder, norm_eps=1e-5)
    assert all(ln.eps == 1e-5 for ln in custom.layer_norms)

    # And it reaches the fusion through the arm that owns it.
    arm = _vit(
        LayerwiseProtoClassifier,
        num_classes=NUM_CLASSES,
        num_prototypes=NUM_PROTOTYPES,
        norm_eps=1e-5,
    )
    assert all(ln.eps == 1e-5 for ln in arm.fusion.layer_norms)


def test_backbone_appears_exactly_once_under_encoder() -> None:
    """The arm mounts the backbone at ``encoder`` and nowhere else.

    ``LayerFusion`` reads the encoder at construction but must keep no
    reference: if it did, the encoder's parameters would appear twice in
    ``state_dict`` — once under ``encoder.``, once under ``fusion.`` — and
    every ``strict=True`` load in this file would be checking a duplicate.
    """
    encoder = ViTBackbone(**ENCODER_KWARGS)
    arm = LayerwiseProtoClassifier(
        encoder, num_classes=NUM_CLASSES, num_prototypes=NUM_PROTOTYPES
    )

    assert sum(m is encoder for m in arm.modules()) == 1
    assert not any(m is encoder for m in arm.fusion.modules())
    backbone_keys = [k for k in arm.state_dict() if "blocks." in k or "patch_embed" in k]
    assert backbone_keys and all(k.startswith("encoder.") for k in backbone_keys)


def test_remap_leaves_a_migrated_state_dict_alone() -> None:
    """The remap is safe to apply to a dict that has already been migrated.

    ``scripts/export_hf_model.py`` reads probe checkpoints written both before
    and after this migration, so it applies the remap unconditionally. Without
    the guard, a new-layout ``fusion.layer_weights`` would fall through to the
    "bare encoder parameter" branch and come back as
    ``encoder.fusion.layer_weights``.
    """
    legacy = ViTProtoLayerwise(
        num_classes=NUM_CLASSES, num_prototypes=NUM_PROTOTYPES, **ENCODER_KWARGS
    ).state_dict()
    migrated = remap_legacy_state_dict(legacy)

    assert is_legacy_state_dict(legacy)
    assert not is_legacy_state_dict(migrated)
    assert remap_legacy_state_dict(migrated).keys() == migrated.keys()

    # And it still loads, which is the property the guard protects.
    arm = _vit(
        LayerwiseProtoClassifier,
        num_classes=NUM_CLASSES,
        num_prototypes=NUM_PROTOTYPES,
    )
    arm.load_state_dict(remap_legacy_state_dict(migrated), strict=True)


def test_legacy_reference_is_no_longer_importable_from_the_package() -> None:
    """The fused classes are gone from the shipped package.

    They live in :mod:`tests.utils.legacy_models` instead. If one reappears
    under ``bioacoustic_ssl.models``, the migration has been half-reverted.
    """
    import bioacoustic_ssl.models as models

    for name in ("ViTClassifier", "ViTProtoFloat", "ViTProtoLayerwise", "BatProtoFloat"):
        assert not hasattr(models, name), f"{name} is still exported"


# --------------------------------------------------------------------------
# Layer-decay parameter groups. `param_groups_lrd` used to classify head-side
# parameters with a positive list of names ("prototype_vectors", "head.linear",
# "head.class_weight", "head.class_bias", "layer_weights", "layer_norms"); it
# now asks whether a name is under `encoder.`. These pin the consequences.
# --------------------------------------------------------------------------

_LAYER_DECAY_GROUP = re.compile(r"^layer_\d+_")


def _split_groups(model, **kwargs) -> tuple[dict, set[str], set[str]]:
    """Group a model's parameters and separate layer-decay from fixed-lr groups.

    Args:
        model: The classifier arm.
        **kwargs: Forwarded to :func:`param_groups_lrd`.

    Returns:
        ``(group_specs, layer_decay_names, other_names)``. The ``layer_weights``
        group is *not* a layer-decay group despite its name, hence the regex.
    """
    _, names = param_groups_lrd(model, layer_decay=0.75, **kwargs)
    decay = {n for g, spec in names.items() if _LAYER_DECAY_GROUP.match(g) for n in spec["params"]}
    other = {n for g, spec in names.items() if not _LAYER_DECAY_GROUP.match(g) for n in spec["params"]}
    return names, decay, other


@pytest.mark.parametrize(
    "arm, kwargs",
    [
        pytest.param(ProtoClassifier, dict(num_prototypes=NUM_PROTOTYPES), id="proto-dense"),
        pytest.param(
            ProtoClassifier,
            dict(num_prototypes=NUM_PROTOTYPES, mixer="block_diagonal"),
            id="proto-blockdiag",
        ),
        pytest.param(
            LayerwiseProtoClassifier, dict(num_prototypes=NUM_PROTOTYPES), id="layerwise"
        ),
    ],
)
def test_layer_decay_splits_encoder_from_head(arm, kwargs) -> None:
    """With ``prototype_lr`` set, layer-decay groups hold backbone params only.

    Both directions matter. A head parameter landing in a layer-decay group
    would silently train at a decayed backbone rate; a backbone parameter
    landing in the head group would train at the flat prototype rate. The old
    positive name list could do the former for any parameter it did not
    enumerate — which is every parameter a new arm introduces.
    """
    model = _vit(arm, num_classes=NUM_CLASSES, **kwargs)
    names, decay, other = _split_groups(
        model,
        no_weight_decay_list=["cls_token", "pos_embed"],
        prototype_lr=0.05,
        layer_weights_lr=0.001,
    )

    assert decay, "no layer-decay groups at all"
    assert other, "no head-side groups at all"
    assert all(n.startswith("encoder.") for n in decay), (
        f"head params in layer-decay groups: "
        f"{sorted(n for n in decay if not n.startswith('encoder.'))}"
    )
    assert not any(n.startswith("encoder.") for n in other), (
        f"backbone params in head groups: "
        f"{sorted(n for n in other if n.startswith('encoder.'))}"
    )
    # Nothing dropped: every trainable parameter is in exactly one group.
    assert decay | other == {n for n, _ in model.named_parameters()}
    assert not decay & other


def test_layer_weights_get_their_own_group() -> None:
    """``layer_weights_lr`` splits the fusion softmax out of the head group.

    It is addressed by its composed name now (``fusion.layer_weights``), where
    the old rule was a ``startswith("layer_weights")`` on a top-level name.
    """
    model = _vit(
        LayerwiseProtoClassifier, num_classes=NUM_CLASSES, num_prototypes=NUM_PROTOTYPES
    )
    names, _, _ = _split_groups(model, prototype_lr=0.05, layer_weights_lr=0.001)

    assert names["layer_weights"]["params"] == ["fusion.layer_weights"]
    assert names["layer_weights"]["lr"] == 0.001
    assert names["layer_weights"]["weight_decay"] == 0.0
    # The per-layer norms stay with the head, at the head's lr.
    head = {n for g, spec in names.items() if g.startswith("head_") for n in spec["params"]}
    assert any(n.startswith("fusion.layer_norms.") for n in head)

    # Folded back into the head group when the split is not requested.
    names_folded, _, other = _split_groups(model, prototype_lr=0.05)
    assert "layer_weights" not in names_folded
    assert "fusion.layer_weights" in other


def test_frozen_probe_groups_only_the_head() -> None:
    """After ``freeze_backbone`` the optimizer sees head-side params and nothing else.

    This is the pairing that matters in practice: probing scripts freeze, then
    build the groups. A backbone parameter surviving into a group would be
    trained despite ``requires_grad=False`` being the intent.
    """
    model = _vit(
        LayerwiseProtoClassifier, num_classes=NUM_CLASSES, num_prototypes=NUM_PROTOTYPES
    )
    model.freeze_backbone()
    names, _, _ = _split_groups(model, prototype_lr=0.05, layer_weights_lr=0.001)

    grouped = {n for spec in names.values() for n in spec["params"]}
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert grouped == trainable
    assert not any(n.startswith("encoder.") for n in grouped)


def test_mae_pretraining_grouping_is_unaffected() -> None:
    """The MAE pretrainer's call is untouched by the head-side rule.

    It passes no ``prototype_lr``, so the predicate never runs; the encoder is
    grouped by depth and the decoder falls into the final group, exactly as
    before. Worth pinning because ``param_groups_lrd`` lost its
    ``hasattr(model, "encoder")`` fallback in this migration.
    """
    from bioacoustic_ssl.models import MAE

    mae = MAE(
        img_size=ENCODER_KWARGS["img_size"],
        patch_size=ENCODER_KWARGS["patch_size"],
        in_chans=ENCODER_KWARGS["in_chans"],
        encoder_embed_dim=ENCODER_KWARGS["embed_dim"],
        encoder_depth=ENCODER_KWARGS["depth"],
        encoder_num_heads=ENCODER_KWARGS["num_heads"],
        decoder_embed_dim=16,
        decoder_depth=1,
        decoder_num_heads=2,
        mlp_ratio=ENCODER_KWARGS["mlp_ratio"],
    )
    _, names = param_groups_lrd(
        mae,
        no_weight_decay_list=["encoder.cls_token", "encoder.pos_embed"],
        layer_decay=0.75,
    )

    grouped = {n for spec in names.values() for n in spec["params"]}
    assert grouped == {n for n, p in mae.named_parameters() if p.requires_grad}
    assert all(g.startswith("layer_") for g in names), sorted(names)
    # Depth+1 layer ids for the encoder, plus the catch-all the decoder lands in.
    final = f"layer_{ENCODER_KWARGS['depth'] + 1}"
    assert any(
        n.startswith("decoder.")
        for g, spec in names.items()
        if g.startswith(final)
        for n in spec["params"]
    )
