"""Convert a training checkpoint into a publishable HuggingFace artifact.

Two artifacts, one HuggingFace model repo, one subfolder each (spec ADR 0002):

``base``
    The pretrained encoder — a ViT-B/16 MAE encoder, 86M parameters. The MAE
    decoder in the checkpoint is dropped: the release publishes the encoder,
    which is what ``AutoModel`` returns.

``xc-classifier``
    That same encoder, frozen, under the layerwise prototypical head trained
    over all 10 799 Xeno-Canto taxa. Carries its own encoder copy, so it loads on
    its own, and ships ``xc_classes.parquet`` beside the weights — the map from
    output index to ``gbifID`` that logit masking needs, and to the scientific
    and English common name that displaying a prediction needs. ``id2label`` in
    ``config.json`` is the scientific name: common names are missing for 436
    taxa and shared by 38 pairs, so they cannot key ``label2id``.

Both get ``config.json``, ``model.safetensors``, ``preprocessor_config.json``
(the mel front-end), and a copy of the three published modules so the weights
load without cloning this repository.

**The export is gated.** Before anything is written, the published model is
checked against the in-repo model that produced the checkpoint on a fixed input,
and the check is repeated against the artifact reloaded from disk. Bit-exact or
nothing: a conversion that cannot prove parity is not published. The gate is why
this script exists rather than a notebook cell.

Runs in the project env directly. The ``transformers==4.57.1`` override this
docstring used to prescribe was needed only while the project pinned torch 2.6;
since the bump to torch 2.11 the env imports ``hf_model`` and passes its tests::

    uv run python scripts/export_hf_model.py base \
        --ckpt $CKPT_DIR/XC_1M.ckpt \
        --out artifacts/xenomae/base

    uv run python scripts/export_hf_model.py xc-classifier \
        --ckpt $CKPT_DIR/xc_head_XC_1M_step_0100000.ckpt \
        --out artifacts/xenomae/xc-classifier
"""

from dotenv import load_dotenv

load_dotenv()  # load repo .env (secrets, HF cache, CA bundle) before other imports

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))  # `hf_model` is release payload, not an installed package

from hf_model import (  # noqa: E402
    XenoMAEFeatureExtractor,
    XenoMAEForAudioClassification,
    XenoMAEModel,
)
from hf_model.conversion import (  # noqa: E402
    RELEASE_HEAD,
    build_config,
    classifier_state_dict,
    encoder_state_dict,
    reference_encoder_kwargs,
)
from bioacoustic_ssl.models import (  # noqa: E402
    LayerwiseProtoClassifier,
    ViTBackbone,
    ViTEncoder,
)
from bioacoustic_ssl.models.migration import remap_legacy_state_dict  # noqa: E402

# Pointers into the copied modules, so `AutoModel.from_pretrained(..., trust_remote_code=True)`
# resolves without this repository. Written into both config.json and
# preprocessor_config.json.
AUTO_MAP = {
    "AutoConfig": "configuration_xenomae.XenoMAEConfig",
    "AutoModel": "modeling_xenomae.XenoMAEModel",
    "AutoModelForAudioClassification": (
        "modeling_xenomae.XenoMAEForAudioClassification"
    ),
    "AutoFeatureExtractor": "feature_extraction_xenomae.XenoMAEFeatureExtractor",
}
PUBLISHED_MODULES = (
    "configuration_xenomae.py",
    "modeling_xenomae.py",
    "feature_extraction_xenomae.py",
)
DEFAULT_CLASSES = Path("metadata/xc_v0.1.0_all_classes.parquet")


def load_model_state(ckpt: Path) -> dict[str, torch.Tensor]:
    """Read the ``model`` sub-dict of a training checkpoint.

    Memory-mapped: the head checkpoints are 2.5 GB of which 1.4 GB is optimizer
    state this never touches.

    Args:
        ckpt: Path to the training checkpoint.

    Returns:
        The model state dict.
    """
    return torch.load(ckpt, map_location="cpu", mmap=True, weights_only=True)["model"]


def verify(reference: nn.Module, published: nn.Module, inputs: torch.Tensor, what: str) -> None:
    """Gate the export on the two implementations agreeing bit-exactly.

    Args:
        reference: The in-repo model, holding the training checkpoint's weights.
        published: The published model, holding the converted weights.
        inputs: A fixed input batch.
        what: What is being compared, for the message.

    Raises:
        SystemExit: If the outputs differ at all.
    """
    with torch.no_grad():
        expected = reference.eval()(inputs)
        actual = published.eval()(inputs)
    actual = actual.logits if hasattr(actual, "logits") else actual.last_hidden_state

    if not torch.equal(actual, expected):
        difference = (actual - expected).abs().max().item()
        raise SystemExit(
            f"PARITY FAILED ({what}): max |published - reference| = {difference:.3e}. "
            "Do not publish this artifact."
        )
    print(f"  parity OK ({what}): bit-exact over {expected.numel()} values")


def write_artifact(model: nn.Module, out: Path) -> None:
    """Write the weights, the config, the front-end and the published modules.

    Args:
        model: The published model to save.
        out: Artifact directory, created if missing.
    """
    model.config.auto_map = AUTO_MAP
    model.save_pretrained(out)

    extractor = XenoMAEFeatureExtractor()
    extractor.auto_map = AUTO_MAP
    extractor.save_pretrained(out)

    source = REPO_ROOT / "hf_model"
    for module in PUBLISHED_MODULES:
        shutil.copy(source / module, out / module)


def export_base(ckpt: Path, out: Path) -> None:
    """Export the pretrained encoder.

    Args:
        ckpt: An MAE pretraining checkpoint.
        out: Artifact directory.
    """
    state = load_model_state(ckpt)
    reference = ViTEncoder(**reference_encoder_kwargs())
    reference.load_state_dict(encoder_state_dict(state), strict=True)

    published = XenoMAEModel(build_config())
    published.load_state_dict(encoder_state_dict(state), strict=True)

    torch.manual_seed(0)
    inputs = torch.randn(2, 1, published.config.num_mel_bins, published.config.num_frames)

    verify(reference, published, inputs, "encoder")
    write_artifact(published, out)
    verify(reference, XenoMAEModel.from_pretrained(out), inputs, "encoder, reloaded from disk")

    print(f"{ckpt} -> {out}")
    print(f"  {sum(p.numel() for p in published.parameters()):,} parameters")


def export_classifier(ckpt: Path, out: Path, classes: Path) -> None:
    """Export the full-Xeno-Canto classification head with its label map.

    Args:
        ckpt: A ``LayerwiseProtoClassifier`` probe checkpoint.
        out: Artifact directory.
        classes: The frozen class parquet the head was trained against.
    """
    labels = pd.read_parquet(classes).sort_values("label_index")
    if "common_name" not in labels:
        raise SystemExit(
            f"{classes} has no common_name column. Rebuild it — scripts/build_gbif_names.py "
            "then scripts/build_xc_label_space.py — rather than publish a head whose "
            "predictions cannot be read back as species names."
        )
    config = build_config(id2label=dict(zip(labels.label_index, labels.canonical_name, strict=True)))

    # Probe checkpoints written before the composed arms landed hold the encoder
    # flat at the top level; this is a no-op on newer ones. Head keys never move.
    state = remap_legacy_state_dict(load_model_state(ckpt))
    checkpoint_labels = state["head.class_bias"].shape[0]
    if checkpoint_labels != config.num_labels:
        raise SystemExit(
            f"{ckpt} has a {checkpoint_labels}-class head, but {classes} defines "
            f"{config.num_labels} classes. The label space and the checkpoint must be the "
            "same one — pass the parquet the head was trained against, or re-export a head "
            "trained on this label space. Publishing the mismatch would mislabel every logit."
        )

    reference = LayerwiseProtoClassifier(
        ViTBackbone(**reference_encoder_kwargs()),
        num_classes=config.num_labels,
        mixer="block_diagonal",
        layer_norm=True,
        **RELEASE_HEAD,
    )
    reference.load_state_dict(state, strict=True)

    published = XenoMAEForAudioClassification(config)
    published.load_state_dict(classifier_state_dict(state), strict=True)

    torch.manual_seed(0)
    inputs = torch.randn(1, 1, config.num_mel_bins, config.num_frames)

    verify(reference, published, inputs, "classifier logits")
    write_artifact(published, out)
    shutil.copy(classes, out / "xc_classes.parquet")
    verify(
        reference,
        XenoMAEForAudioClassification.from_pretrained(out),
        inputs,
        "classifier logits, reloaded from disk",
    )

    print(f"{ckpt} -> {out}")
    print(f"  {sum(p.numel() for p in published.parameters()):,} parameters")
    named = int(labels.common_name.notna().sum())
    print(f"  {config.num_labels} labels, output index -> gbifID / scientific / common name "
          f"in xc_classes.parquet ({named} have a common name)")


def main() -> None:
    """Parse arguments and export the requested artifact."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", choices=["base", "xc-classifier"])
    parser.add_argument("--ckpt", type=Path, required=True, help="training checkpoint to convert")
    parser.add_argument("--out", type=Path, required=True, help="artifact directory to write")
    parser.add_argument(
        "--classes",
        type=Path,
        default=DEFAULT_CLASSES,
        help=f"class parquet for the head's label map (default: {DEFAULT_CLASSES})",
    )
    args = parser.parse_args()

    if args.artifact == "base":
        export_base(args.ckpt, args.out)
    else:
        export_classifier(args.ckpt, args.out, args.classes)


if __name__ == "__main__":
    main()
