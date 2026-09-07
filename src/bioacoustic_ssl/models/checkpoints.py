"""Getting pretrained weights onto disk, and off disk into a backbone.

Free functions rather than methods: this is checkpoint I/O, not model
behaviour, and it needs nothing from a classifier but its ``encoder``.

Two halves, and they meet only at the ``checkpoints/`` directory:

* :func:`fetch_checkpoint` pulls a file out of a HuggingFace repo over plain
  HTTP into :func:`checkpoint_dir`, skipping the download when it is already
  there. It exists so that a published baseline can be *vendored as
  architecture code plus a URL*: ``models/architectures/bat/`` is plain torch
  and numpy, and the one thing BAT still needs from the Hub — its
  checkpoint — arrives through here instead of through ``huggingface_hub``.
* :func:`load_pretrained_encoder` fills a classifier's backbone from one of
  *our own* MAE pretraining checkpoints, which is a different shape of problem:
  the file is already local (a training run wrote it), and the work is
  selecting ``encoder.*`` out of it.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Mapping

import tenacity
import torch
from tqdm import tqdm

from .classifiers.base import Classifier

#: This clone's root — ``src/bioacoustic_ssl/models/checkpoints.py`` is four
#: levels down from it. Used only as :func:`checkpoint_dir`'s last fallback.
_REPO_ROOT = Path(__file__).resolve().parents[3]

#: A single file in a HuggingFace repo, at a pinned revision. This is the
#: public read endpoint the Hub serves; it redirects to a CDN, which
#: ``urllib`` follows on its own.
_HF_RESOLVE = "https://huggingface.co/{repo_id}/resolve/{revision}/{filename}"

#: Streaming chunk size. Large enough that the progress bar is not the
#: bottleneck on a 300 MB checkpoint.
_CHUNK_BYTES = 1 << 20

#: HTTP statuses worth a second attempt: timeouts, rate limits and 5xx. A 401
#: (private repo) or 404 (bad revision) will not fix itself.
_TRANSIENT_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})


def checkpoint_dir() -> Path:
    """Where checkpoints are read from and downloaded to.

    Mirrors ``ckpt_dir`` in ``configs/paths/default.yaml`` so that a Hydra run
    and a bare ``import`` resolve the same directory: ``$CKPT_DIR`` if set,
    else ``$PROJECT_ROOT/checkpoints``, else the ``checkpoints/`` beside this
    clone.

    That last fallback is derived from this file, not from the process's
    working directory, which is the one place this deviates from the Hydra
    config: a run is always launched from the repo root, so ``$PWD`` is safe
    there, while this function is also called from notebooks and tests.

    Returns:
        The directory. It need not exist yet — :func:`fetch_checkpoint`
        creates it.
    """
    if from_env := os.environ.get("CKPT_DIR"):
        return Path(from_env)
    project_root = os.environ.get("PROJECT_ROOT")
    return (Path(project_root) if project_root else _REPO_ROOT) / "checkpoints"


def _is_transient(exc: BaseException) -> bool:
    """Whether a failed download is worth retrying.

    Args:
        exc: The exception raised by an attempt.

    Returns:
        ``True`` for a network error or a retryable HTTP status.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in _TRANSIENT_STATUS
    return isinstance(exc, (urllib.error.URLError, TimeoutError))


@tenacity.retry(
    stop=tenacity.stop_after_attempt(4),
    wait=tenacity.wait_exponential(min=1, max=30),
    retry=tenacity.retry_if_exception(_is_transient),
    reraise=True,
)
def _download(url: str, dest: Path, label: str) -> None:
    """Stream ``url`` to ``dest``, atomically and with a progress bar.

    The body goes to a ``.part`` sibling that is renamed into place only after
    the stream closes cleanly, so an interrupted download can never be
    mistaken for a cached file by the next call. Each retry restarts the
    ``.part`` from zero: the Hub supports ranged requests, but resuming would
    mean trusting a partial file written by an attempt that already failed.

    A refusal from the Hub surfaces as ``urllib``'s own ``HTTPError``, after
    :func:`_is_transient` has decided whether to retry it. A 404 means the
    repo, revision or filename is wrong, and is raised on the first attempt.

    Args:
        url: The file to fetch.
        dest: Final path. Its parent must exist.
        label: Short name for the progress bar.
    """
    partial = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "bioacoustic-ssl"})
    with urllib.request.urlopen(request) as response:  # noqa: S310 - https literal above
        total = int(response.headers.get("Content-Length") or 0)
        with (
            partial.open("wb") as sink,
            tqdm(total=total or None, unit="B", unit_scale=True, desc=label) as bar,
        ):
            while chunk := response.read(_CHUNK_BYTES):
                sink.write(chunk)
                bar.update(len(chunk))
    partial.replace(dest)


def fetch_checkpoint(repo_id: str, filename: str, revision: str) -> Path:
    """Download one file from a HuggingFace repo into ``checkpoints/``, once.

    A deliberately small stand-in for ``huggingface_hub.hf_hub_download``: it
    speaks plain HTTP to the Hub's public read endpoint and caches inside the
    repo, where the rest of our checkpoints live, rather than in
    ``$HF_HOME``. That keeps a published baseline's weights next to our own and
    keeps ``huggingface_hub`` out of the model code entirely. It reads public
    repos only — there is no token handling.

    Args:
        repo_id: The Hub repo, e.g. ``"lrauch/BAT-vit-b16-pretrainedAS2M"``.
        filename: Path within the repo, e.g. ``"model.safetensors"``.
        revision: Commit SHA, tag or branch. Pin a SHA for anything whose
            numbers are reported: it is what makes a rerun reproducible, and
            it is also what makes the cache safe, since it is part of the
            local path.

    Returns:
        The local path, guaranteed to exist. Subsequent calls return it
        without touching the network.
    """
    name = repo_id.rsplit("/", maxsplit=1)[-1]
    # The revision is part of the path, not just of the URL: bumping the pin in
    # a config must fetch new weights rather than silently reuse the old file
    # under a name that no longer describes it.
    dest = checkpoint_dir() / f"{name}@{revision[:8]}" / filename
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    _download(
        _HF_RESOLVE.format(repo_id=repo_id, revision=revision, filename=filename),
        dest,
        f"{name}/{filename}",
    )
    return dest


def load_pretrained_encoder(
    model: Classifier,
    state: Mapping[str, torch.Tensor],
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load backbone weights out of a *pretraining* checkpoint.

    Only ``encoder.*`` is read; an MAE checkpoint's ``decoder.*`` and any other
    top-level keys are ignored. Because a classifier mounts its backbone at
    ``encoder``, this is a straight filtered load with no key rewriting — the
    prefix surgery both eval scripts used to do by hand is gone.

    Args:
        model: The classifier whose backbone should be filled.
        state: The checkpoint's model state dict, i.e. ``ckpt["model"]``.
        strict: Require every backbone parameter to be present in the
            checkpoint. ``True`` by default, unlike the ``strict=False`` the
            scripts used — there, laxness was needed to tolerate the missing
            head keys, which this function never looks at, so it would only
            hide a genuinely incomplete encoder.

    Returns:
        The ``(missing, unexpected)`` key lists from the underlying load.

    Raises:
        KeyError: If the checkpoint has no ``encoder.*`` keys at all, which
            means it is not a pretraining checkpoint of this shape.
    """
    encoder_state = {
        key[len("encoder."):]: value
        for key, value in state.items()
        if key.startswith("encoder.")
    }
    if not encoder_state:
        raise KeyError(
            "No 'encoder.*' keys in the checkpoint. Pass a pretraining "
            f"checkpoint's ckpt['model']; got keys like {sorted(state)[:3]}."
        )
    result = model.encoder.load_state_dict(encoder_state, strict=strict)
    return list(result.missing_keys), list(result.unexpected_keys)
