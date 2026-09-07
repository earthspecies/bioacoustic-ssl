"""Materialise published Bird-MAE / AudioMAE ViT-B weights as one of our checkpoints.

**This is no longer a required step.** The birdmae/audiomae arms fetch and load
the published weights themselves — `configs/module/model/backbone/vit_external`
targets `load_published_vit`, which caches the checkpoint under
`$CKPT_DIR`/`checkpoints/` on first use, exactly as the BAT arm does. Probing a
baseline needs no conversion run and no `trainer.resume_from_checkpoint`.

What is left here is the *materialisation*: writing a single `.ckpt` in our
training format (nested under `"model"`, every key prefixed `"encoder."`) for the
cases where a file is what you want — pinning an exact tensor set alongside a
reported number, seeding a finetuning run from disk, or handing the weights to
something that does not build a backbone.

    uv run python scripts/convert_external_ckpt.py birdmae_base
    uv run python scripts/convert_external_ckpt.py audiomae --out checkpoints/amae.ckpt

The conversion itself lives in `bioacoustic_ssl.models.backbones.external`, so
what this writes is by construction the same encoder the arms probe: the state
dict of a `ViTBackbone` that has already taken the published weights with
`strict=True`. BAT is deliberately absent — it does not load into our
`ViTEncoder` at all, so there is nothing to convert.
"""

from dotenv import load_dotenv
load_dotenv()  # load repo .env (secrets, cache paths, CA bundle) before other imports

import argparse
from pathlib import Path

import torch

from bioacoustic_ssl.models import PUBLISHED_VITS, load_published_vit


def convert(model: str, out: Path) -> None:
    """Fetch a published baseline and save it as one of our checkpoints.

    Args:
        model: A key of `PUBLISHED_VITS`.
        out: Where to write the `.ckpt`. Parent directories are created.
    """
    published = PUBLISHED_VITS[model]
    backbone = load_published_vit(model)
    state = backbone.state_dict()

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {f"encoder.{k}": v for k, v in state.items()}}, out)

    print(f"{published.repo_id}@{published.revision[:8]} -> {out}")
    print(f"  tensors={len(state)}  img_size={tuple(backbone.patch_embed.img_size)}")
    if published.regrid_pos_embed:
        print(f"  pos_embed re-gridded -> {tuple(state['pos_embed'].shape)}")


def main() -> None:
    """Parse arguments and run the conversion."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(PUBLISHED_VITS), default="birdmae_base")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output checkpoint path (default: checkpoints/<model>.ckpt)",
    )
    args = parser.parse_args()
    convert(args.model, args.out or Path("checkpoints") / f"{args.model}.ckpt")


if __name__ == "__main__":
    main()
