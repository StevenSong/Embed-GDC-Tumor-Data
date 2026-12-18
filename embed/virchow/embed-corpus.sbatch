#!/bin/bash
#SBATCH --job-name=virchow-embed
#SBATCH --nodelist=kg35-nvl02
#SBATCH --gres=gpu:1
#SBATCH --output=%x-%j.log
#
# Embed a corpus of WSIs with embed/virchow. Resumable: slides that already have
# an .h5 are skipped, so a job that hits the time limit can simply be resubmitted.
#
#   SLIDE_DIR=/path/to/input/wsis \
#   OUT_DIR=/path/to/output \
#     sbatch embed/virchow/embed-corpus.sbatch
#
# To spread the corpus over several GPUs, submit one job per shard against the
# same SLIDE_DIR and OUT_DIR, varying SHARD=i with SHARDS=n. Each job takes every
# Nth slide and skips anything already embedded, so the shards never collide and
# any one of them can be resubmitted on its own.
#
# Stain normalization and output size are set from the environment, and each
# stain arm needs its own OUT_DIR (the embedder refuses a directory written by
# another arm):
#
#   STAIN_NORM=macenko FEATURES=0 THUMBNAIL_WIDTH=1024 \
#   SLIDE_DIR=... OUT_DIR=.../virchow-macenko sbatch embed/virchow/embed-corpus.sbatch
#
# This is one step of two. run-corpus.sh submits the shards and then
# aggregate.sbatch, which waits on all of them to write $OUT_DIR/hist.h5; use it
# rather than submitting this by hand.
#
set -euo pipefail

# Required
SLIDE_DIR=${SLIDE_DIR:?set SLIDE_DIR to the directory of slides to embed}
OUT_DIR=${OUT_DIR:?set OUT_DIR to the directory to write embeddings into}

# Optional
IMAGE=${IMAGE:-virchow-embedder:latest}
# 64g not because the working set needs it -- that is ~10 GB -- but because a
# tmpfs that merely runs tight silently collapses reader throughput 3-6x on
# large slides. See the throughput note in README.md.
SHM_SIZE=${SHM_SIZE:-64g}
SHARD=${SHARD:-0}
SHARDS=${SHARDS:-1}
STAIN_NORM=${STAIN_NORM:-none}          # none | macenko | reinhard
FEATURES=${FEATURES:-1}                 # 0 keeps only the slide mean and tile coords
THUMBNAIL_WIDTH=${THUMBNAIL_WIDTH:-2048}
# a host directory for TorchInductor's cache, shared by every job: without it
# each job pays the full ~60-100 s compile, which adds up over many short shards
INDUCTOR_CACHE=${INDUCTOR_CACHE:-}

extra=()
case "$FEATURES" in
  1) ;;
  0) extra+=(--no-features) ;;
  *) echo "FEATURES must be 0 or 1, got $FEATURES" >&2; exit 1 ;;
esac

cache=()
if [[ -n "$INDUCTOR_CACHE" ]]; then
  mkdir -p "$INDUCTOR_CACHE"
  cache=(-e TORCHINDUCTOR_CACHE_DIR=/inductor -v "$INDUCTOR_CACHE:/inductor")
fi

# Read from slurm reservation
: "${CUDA_VISIBLE_DEVICES:?must specify GPU}"

mkdir -p "$OUT_DIR" # make output directory first so we own it, rather than root owned from inside docker

NAME="virchow-embed-$SLURM_JOB_ID"

# The container is a child of dockerd, not of this job step, so scancel and the
# time limit would otherwise leave it running on the GPU we just gave back.
cleanup() { docker stop -t 30 "$NAME" >/dev/null 2>&1 || true; }
# With STATUS_DIR set, the job's exit code is left in $STATUS_DIR/<jobid>.exit.
# That is how dispatch-stain-arms.py learns how a job ended, since this cluster
# has no accounting (no sacct) to ask afterwards. Only the EXIT trap writes it,
# so a job killed outright at its time limit leaves no file, never a false 0.
STATUS_DIR=${STATUS_DIR:-}
on_exit() {
  local rc=$?
  cleanup
  if [[ -n "$STATUS_DIR" ]]; then echo "$rc" >"$STATUS_DIR/$SLURM_JOB_ID.exit"; fi
}
trap on_exit EXIT
trap cleanup TERM INT

echo "job $SLURM_JOB_ID on $(hostname), GPU $CUDA_VISIBLE_DEVICES, image $IMAGE," \
     "shard $SHARD/$SHARDS, stain $STAIN_NORM, features $FEATURES"
# The source is baked into the image, so a stale build fails on new flags with an
# argparse error that says nothing about staleness. Print what we are actually
# running against so the log answers that question on its own.
echo "image built $(docker image inspect -f '{{.Created}}' "$IMAGE" 2>/dev/null || echo UNKNOWN)"

docker run --rm --name "$NAME" \
  --gpus "\"device=$CUDA_VISIBLE_DEVICES\"" \
  --shm-size="$SHM_SIZE" \
  -v "$SLIDE_DIR:/slides:ro" \
  -v "$OUT_DIR:/out" \
  "${cache[@]}" \
  "$IMAGE" --slide-dir /slides --out-dir /out --shard "$SHARD" --shards "$SHARDS" \
  --stain-norm "$STAIN_NORM" --thumbnail-width "$THUMBNAIL_WIDTH" "${extra[@]}" &

wait $!
