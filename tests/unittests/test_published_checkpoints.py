"""How published weights reach a backbone, for the three arms we did not train.

BAT, Bird-MAE-Base and AudioMAE all arrive the same way now: the checkpoint is
fetched over plain HTTP into the repo's ``checkpoints/`` on first use and loaded
at construction with ``strict=True``. No ``huggingface_hub``, no conversion
step, and no ``trainer.resume_from_checkpoint`` for any of them.

They differ in *what* the checkpoint dictates. BAT brings its own architecture —
vendored under ``models/architectures/bat/``, with its ``config.json`` as the
authority on geometry. The two MAE baselines load into an encoder of ours, whose
geometry is ours to state, so there ``load_published_vit`` only fills a backbone
the config built.

Nothing here touches the network: the real downloads are exercised by running
the arms. What these tests pin is what has to hold on a machine that has already
downloaded them, or that never will:

1. The vendored BAT architecture imports no HuggingFace client, at source level
   and as imported (:func:`test_vendored_bat_imports_no_huggingface_client`).
2. The cache directory agrees with ``configs/paths/default.yaml``, so a Hydra
   run and a notebook look in the same place.
3. A file already on disk is returned without a request, and the pinned revision
   is part of its path — so bumping a pin cannot silently reuse stale weights.
4. Every published baseline is pinned to a commit, and the state-dict surgery
   each one needs (AudioMAE's re-gridded ``pos_embed``, the dropped readout
   heads) does what it claims.

Run with::

    uv run pytest tests/unittests/test_published_checkpoints.py
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from bioacoustic_ssl.models import (
    BAT_REPO_ID,
    BAT_REVISION,
    PUBLISHED_VITS,
    ViTBackbone,
    checkpoint_dir,
    fetch_checkpoint,
    load_published_vit,
)
from bioacoustic_ssl.models import checkpoints as checkpoints_module
from bioacoustic_ssl.models.backbones import external
from bioacoustic_ssl.models.components import get_2d_sincos_pos_embed

#: The vendored package. Its independence from HuggingFace is the property
#: under test, so it is named by path rather than imported for its attributes.
_VENDORED = Path(checkpoints_module.__file__).parent / "architectures" / "bat"


def test_vendored_bat_imports_no_huggingface_client() -> None:
    """``architectures/bat/`` is plain torch: no Hub client, no safetensors.

    Checked two ways, because two different things can regress.

    The AST scan is per file and is the strict half: the vendored files may
    import neither a Hub client, nor ``safetensors``, nor ``transformers``.
    Reading the imports rather than grepping the text matters here — the module
    docstring names all three while explaining their absence. This is the check
    that catches an import reappearing when upstream is re-synced, which no
    linter would: the file is ``# ruff: noqa``.

    The subprocess is the weaker but broader half: importing the *whole* models
    package must not pull in ``huggingface_hub``. That is the property a user
    without it installed actually experiences, and it is not implied by the
    scan above, which says nothing about the rest of the tree. ``safetensors``
    is deliberately not forbidden there — ``backbones/bat.py`` reads the
    checkpoint with it, and it is a plain tensor-file format, not a Hub client.
    """
    forbidden = {"huggingface_hub", "safetensors", "transformers"}
    for source_file in sorted(_VENDORED.glob("*.py")):
        imported: set[str] = set()
        for node in ast.walk(ast.parse(source_file.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert not imported & forbidden, f"{source_file.name} imports {imported & forbidden}"

    # A subprocess rather than clearing `sys.modules`: this file's own imports
    # have already pulled the package in, and re-importing it in-process re-runs
    # third-party module-level registration that refuses to run twice.
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, bioacoustic_ssl.models as m; "
            "assert m.BatBackbone.from_pretrained is not None; "
            "print(sorted(k for k in sys.modules "
            "if k in ('huggingface_hub', 'transformers')))",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.strip() == "[]", f"importing the models package pulled in {probe.stdout!r}"


def test_checkpoint_dir_follows_the_hydra_paths_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``$CKPT_DIR``, then ``$PROJECT_ROOT``, then this clone.

    The same precedence as ``ckpt_dir`` in ``configs/paths/default.yaml``, so
    a cluster job that points ``$CKPT_DIR`` at a warm scratch mount finds the
    checkpoint BAT downloaded there rather than fetching it again per job.
    """
    monkeypatch.setenv("CKPT_DIR", str(tmp_path / "scratch"))
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path / "ignored"))
    assert checkpoint_dir() == tmp_path / "scratch"

    monkeypatch.delenv("CKPT_DIR")
    assert checkpoint_dir() == tmp_path / "ignored" / "checkpoints"

    monkeypatch.delenv("PROJECT_ROOT")
    assert checkpoint_dir() == Path(__file__).resolve().parents[2] / "checkpoints"


def test_a_cached_file_is_returned_without_a_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The second call is free — which is what makes this safe in a sweep.

    Every job in a multirun builds its own backbone; if ``fetch_checkpoint``
    hit the network each time, a 24-job sweep would pull 371 MB twenty-four
    times. ``_download`` is replaced with a failure so that a request would be
    unmistakable rather than merely slow.
    """
    monkeypatch.setenv("CKPT_DIR", str(tmp_path))

    def refuse(*args: object, **kwargs: object) -> None:
        """Stand in for the downloader, failing if it is reached.

        Args:
            *args: Ignored.
            **kwargs: Ignored.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("fetch_checkpoint went to the network for a cached file")

    cached = tmp_path / f"BAT-vit-b16-pretrainedAS2M@{BAT_REVISION[:8]}" / "config.json"
    cached.parent.mkdir(parents=True)
    cached.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(checkpoints_module, "_download", refuse)
    assert fetch_checkpoint(BAT_REPO_ID, "config.json", BAT_REVISION) == cached


def test_the_revision_is_part_of_the_cache_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bumping the pin must not reuse the weights of the old one.

    Two revisions of a repo cache side by side. Were the path keyed on the
    repo alone, changing :data:`BAT_REVISION` would leave the previous
    checkpoint sitting in ``checkpoints/`` under a name that still looked
    right — a wrong number with nothing to notice it by.
    """
    monkeypatch.setenv("CKPT_DIR", str(tmp_path))
    recorded: list[str] = []

    def record(url: str, dest: Path, label: str) -> None:
        """Stand in for the downloader, creating an empty file.

        Args:
            url: The URL that would have been fetched.
            dest: Where the file goes.
            label: Progress-bar label, unused.
        """
        recorded.append(url)
        dest.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(checkpoints_module, "_download", record)

    pinned = fetch_checkpoint(BAT_REPO_ID, "config.json", BAT_REVISION)
    other = fetch_checkpoint(BAT_REPO_ID, "config.json", "main")

    assert pinned != other
    assert pinned.parent.name.endswith(BAT_REVISION[:8])
    assert [BAT_REVISION in url for url in recorded] == [True, False]
    assert all(url.startswith(f"https://huggingface.co/{BAT_REPO_ID}/resolve/") for url in recorded)


# --------------------------------------------------------------------------
# The published ViT-B/16 baselines (Bird-MAE-Base, AudioMAE), which reach the
# model the same way but load into *our* encoder rather than bringing their own
# architecture. Offline: the fetch is stubbed, so what is pinned is the wiring
# and the one transformation AudioMAE needs.
# --------------------------------------------------------------------------


def test_every_published_vit_pins_a_revision() -> None:
    """No baseline may float on ``main``.

    These weights back reported numbers, and the revision is also what keys the
    local cache — an unpinned entry would both make a rerun unreproducible and
    let a stale download masquerade as the current one.
    """
    assert PUBLISHED_VITS, "the registry is empty"
    for name, published in PUBLISHED_VITS.items():
        assert re.fullmatch(r"[0-9a-f]{40}", published.revision), f"{name} is not pinned to a SHA"
        assert published.repo_id.count("/") == 1, f"{name} has an odd repo id"


def test_an_unknown_baseline_is_rejected_by_name() -> None:
    """A typo in a config fails immediately, and BAT is named as the exception.

    BAT is the one published encoder that must *not* go through here: it does
    not load into our :class:`ViTEncoder`, and a lenient load is how its gated
    attention would go missing. The error says so rather than leaving the next
    reader to work out why.
    """
    with pytest.raises(KeyError, match="BatBackbone.from_pretrained"):
        load_published_vit("bat")


def test_audiomae_pos_embed_is_regridded_from_the_built_encoder(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The re-grid follows ``img_size`` instead of a hardcoded ``(8, 32)``.

    AudioMAE ships a 1024-frame table and its own recipe regenerates the grid
    for the length actually probed, transposed — mel axis first, tokens
    flattened time-first. Deriving the grid from the encoder that was built is
    what keeps that correct if ``img_size`` ever changes, so this asserts the
    transpose rather than the literal numbers: a table sized to the encoder,
    and one that differs from the same generator called the other way round.
    """
    published = external.PUBLISHED_VITS["audiomae"]
    img_size, patch, dim = (256, 128), 16, 32
    grid_h, grid_w = img_size[0] // patch, img_size[1] // patch

    # A tiny encoder's worth of published weights: the real geometry is 85 M
    # parameters, and what is under test is the pos_embed, not the fetch.
    reference = ViTBackbone(
        img_size=img_size, patch_size=patch, embed_dim=dim, depth=1, num_heads=2
    )
    state = dict(reference.state_dict())
    # Stand in for AudioMAE's 513-token table: the wrong length on purpose, so a
    # forgotten re-grid could not accidentally pass.
    state["pos_embed"] = torch.zeros(1, 2 * grid_h * grid_w + 1, dim)
    save_file(state, str(tmp_path / "model.safetensors"))

    monkeypatch.setattr(
        external, "fetch_checkpoint", lambda *a, **k: tmp_path / "model.safetensors"
    )
    backbone = load_published_vit(
        "audiomae", img_size=img_size, patch_size=patch, embed_dim=dim, depth=1, num_heads=2
    )

    assert published.regrid_pos_embed
    assert backbone.pos_embed.shape == (1, grid_h * grid_w + 1, dim)
    transposed = get_2d_sincos_pos_embed(dim, grid_w, grid_h, cls_token=True).unsqueeze(0)
    ours = get_2d_sincos_pos_embed(dim, grid_h, grid_w, cls_token=True).unsqueeze(0)
    assert torch.equal(backbone.pos_embed, transposed)
    assert not torch.equal(transposed, ours), "the transpose is what makes this arm match"


def test_birdmae_keeps_the_checkpoints_own_pos_embed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Bird-MAE ships its own table, and overwriting it would change the model.

    The buffer is persistent, so the checkpoint's tensor lands on top of the
    generated one — which is what makes the forward pass match the published
    model. The counterpart to the AudioMAE case above.
    """
    img_size, patch, dim = (256, 128), 16, 32
    reference = ViTBackbone(
        img_size=img_size, patch_size=patch, embed_dim=dim, depth=1, num_heads=2
    )
    state = dict(reference.state_dict())
    published_table = torch.full_like(state["pos_embed"], 0.5)
    state["pos_embed"] = published_table
    save_file(state, str(tmp_path / "model.safetensors"))

    monkeypatch.setattr(
        external, "fetch_checkpoint", lambda *a, **k: tmp_path / "model.safetensors"
    )
    backbone = load_published_vit(
        "birdmae_base", img_size=img_size, patch_size=patch, embed_dim=dim, depth=1, num_heads=2
    )

    assert not external.PUBLISHED_VITS["birdmae_base"].regrid_pos_embed
    assert torch.equal(backbone.pos_embed, published_table)


def test_published_readout_heads_are_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``fc_norm.*`` and ``head.*`` belong to the release, not to a probe.

    They are the reason the load can be ``strict=True`` at all: our encoder
    declares neither, so leaving them in would make every published baseline
    fail as "unexpected keys" instead of loading.
    """
    img_size, patch, dim = (256, 128), 16, 32
    reference = ViTBackbone(
        img_size=img_size, patch_size=patch, embed_dim=dim, depth=1, num_heads=2
    )
    state = dict(reference.state_dict())
    state["fc_norm.weight"] = torch.ones(dim)
    state["head.weight"] = torch.ones(3, dim)
    save_file(state, str(tmp_path / "model.safetensors"))

    monkeypatch.setattr(
        external, "fetch_checkpoint", lambda *a, **k: tmp_path / "model.safetensors"
    )
    backbone = load_published_vit(
        "birdmae_base", img_size=img_size, patch_size=patch, embed_dim=dim, depth=1, num_heads=2
    )

    assert not hasattr(backbone, "fc_norm")
    assert "head.weight" not in backbone.state_dict()
