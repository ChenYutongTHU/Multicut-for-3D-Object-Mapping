#!/bin/bash
# One video end to end on one node: Gemma server (GPU_LLM) + the pipeline (GPU). Inside the container / env that has the
# pipeline's packages:
#   GPU=0 GPU_LLM=1 bash scripts/run_video.sh --video clip.mp4 --categories cats.json --out out/clip [--start 25:44 --end 25:56]
#   GPU=0 bash scripts/run_video.sh --video clip.mp4 --out out/clip --gemma-api      # hosted Gemma, no local server
# Extra arguments go to run.py (also key=value config overrides). VENV (if it exists) is activated for run.py.
# Gemma: with --gemma-api the hosted API (key in GEMINI_API_KEY), no server is started. Otherwise GEMMA_URL=http://host:port/v1
# uses that server, or the one on PORT (default 8013) of this node, started on GPU_LLM if none runs
# (serve_gemma.sh --ensure, in the background while the reconstruction runs) and left running for the next run;
# KEEP_GEMMA=0 stops one started here.
# One GPU visible (or ONE_GPU=1): Gemma and the pipeline take turns on it. The server starts after the reconstruction
# and stops before SAM 3 (GEMMA_MEM, default 0.9: its share of the GPU, which needs 80 GB or more).
set -e
cd "$(dirname "$0")/.."
# GPU / GPU_LLM: the pipeline's and Gemma's GPU (physical numbers); by default the first two of CUDA_VISIBLE_DEVICES
VIS=(${CUDA_VISIBLE_DEVICES//,/ })
GPU=${GPU:-${VIS[0]:-0}}; GPU_LLM=${GPU_LLM:-${VIS[1]:-1}}; PORT=${PORT:-8013}
USE_API=; for x in "$@"; do case "$x" in   # no local Gemma server: hosted API, or Gemma boxes replayed from a file
  --gemma-api|--gemma_api) USE_API=1;; proposals.replay=*) [ "${x#*=}" != null ] && USE_API=1;; esac; done
URL_ARG=()
if [ -n "$CUDA_VISIBLE_DEVICES" ]; then NGPU=$(echo "$CUDA_VISIBLE_DEVICES" | tr ',' '\n' | grep -c .)
else NGPU=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU'); fi
if [ -z "$USE_API" ] && [ -z "$GEMMA_URL" ] && [ "${ONE_GPU:-$([ "$NGPU" -le 1 ] && echo 1)}" = 1 ] \
   && ! curl -sf -m 5 http://127.0.0.1:$PORT/health >/dev/null; then
  # one GPU: the Gemma server gets it to itself. run.py starts the server after the reconstruction, and stops it once
  # Gemma has answered, before SAM 3 (~3 min more per run, as the server is not kept for the next one)
  echo "one GPU: Gemma runs on GPU $GPU between the reconstruction and SAM 3"
  S="ONE_RUN=1 GPU=$GPU PORT=$PORT GEMMA_MEM=${GEMMA_MEM:-0.9} bash $PWD/scripts/serve_gemma.sh"
  URL_ARG=(--gemma_url http://127.0.0.1:$PORT/v1 --gemma_start "$S --ensure" --gemma_stop "$S --stop")
elif [ -z "$USE_API" ]; then
  if [ -z "$GEMMA_URL" ]; then
    GEMMA_URL=http://127.0.0.1:$PORT/v1
    if curl -sf -m 5 http://127.0.0.1:$PORT/health >/dev/null; then
      GPU=$GPU_LLM PORT=$PORT bash scripts/serve_gemma.sh --ensure      # checks that it serves Gemma
    else
      # two GPUs: the server starts on GPU_LLM in the background while the frames and the reconstruction run on GPU;
      # run.py waits for it (--gemma_start) only once Gemma is needed
      GPU=$GPU_LLM PORT=$PORT bash scripts/serve_gemma.sh --ensure &
      ENSURE=$!
      [ "${KEEP_GEMMA:-1}" = 0 ] && \
        trap 'rc=$?; kill $ENSURE 2>/dev/null || true; kill -- -$(cat logs/vllm-$PORT.pid 2>/dev/null) 2>/dev/null || true; exit $rc' EXIT
      W="while kill -0 $ENSURE 2>/dev/null; do sleep 2; done; curl -sf -m 5 http://127.0.0.1:$PORT/health >/dev/null"
      W="$W || { echo 'the Gemma server did not start: see logs/vllm-$PORT.log'; exit 1; }"
      URL_ARG=(--gemma_start "$W")
    fi
  fi
  URL_ARG+=(--gemma_url "$GEMMA_URL")
fi
[ -n "$VENV" ] && source "$VENV/bin/activate"   # VENV: a virtual environment to activate for run.py (optional)
CUDA_VISIBLE_DEVICES=$GPU python run.py "${URL_ARG[@]}" "$@"
