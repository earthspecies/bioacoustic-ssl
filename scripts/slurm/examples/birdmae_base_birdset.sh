#!/usr/bin/env bash
# The published Bird-MAE-Base baseline on BirdSet, end to end.
#
#   sbatch scripts/slurm/examples/birdmae_base_birdset.sh
#   sbatch scripts/slurm/examples/birdmae_base_birdset.sh data/datasets=train/birdset/per
#
# There is no conversion step and no checkpoint argument: `module/model=
# layerwise/birdmae` pulls `backbone/birdmae`, which downloads the released
# weights into `${paths.ckpt_dir}` on first use and strict-loads them at
# construction — the same way the BAT arm works. Later runs, and every job in a
# sweep, read the cached file.
#
# Two things must still move together and are both set below: the encoder
# (`module/model=layerwise/birdmae` — (frames, n_mels) input, no QK-norm, and
# Bird-MAE's weights) and the front-end (`data/transforms=birdmae`, that model's
# own preprocessing). Change one without the other and the probe is measuring a
# mismatch.
#
# The strict load is the guard: a geometry mismatch fails at construction rather
# than quietly producing a near-chance probe result later.
#
# For all 8 BirdSet tasks instead of one, the sweep already exists — run it the
# way sweep_birdset_layerwise.sh does, with nothing to prepare first:
#
#   uv run python scripts/birdset_eval.py --multirun \
#     experiment=sweeps/layerwise/birdset/birdmae \
#     hydra/launcher="${HYDRA_LAUNCHER:-slurm}"
#
# AudioMAE works identically: `module/model=layerwise/audiomae
# data/transforms=audiomae`.
#
# `scripts/convert_external_ckpt.py birdmae_base` still exists if a
# materialised `.ckpt` of these weights is wanted for its own sake; it is not
# needed to run this.
#SBATCH --job-name=birdmae-base-birdset
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00

set -eo pipefail

cd "${PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"

# Secrets + shared env. The Bird-MAE repo is public, so no token is needed. Note
# that the published weights no longer land in HF_HOME: they are cached under
# CKPT_DIR with the rest of our checkpoints. See .env.example.
set -a
if [ -f .env ]; then source .env; fi
set +a

# Where the download lands, and the same directory `${paths.ckpt_dir}` resolves
# to. Exported so the eval process resolves it identically — on a shared mount
# this makes the fetch a one-time cost across every job.
export CKPT_DIR="${CKPT_DIR:-$PWD/checkpoints}"
mkdir -p "$CKPT_DIR"

uv sync

srun uv run python scripts/birdset_eval.py \
  module/model=layerwise/birdmae \
  data/transforms=birdmae \
  data/datasets=train/birdset/hsn \
  trainer.resume_from_checkpoint=null \
  data.loaders.train.num_workers=20 \
  data.loaders.val_test.num_workers=16 \
  "$@"
