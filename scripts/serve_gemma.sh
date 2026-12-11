#!/bin/bash
# Gemma 4 31B vLLM server (OpenAI-compatible API) on one GPU, with the paper's settings: bf16, MTP-4 speculative decoding
# (the -assistant draft model), at most one image per prompt at ~280 visual tokens.
#   GPU=1 PORT=8013 bash scripts/serve_gemma.sh            # the server in the foreground (blocks)
#   GPU=1 PORT=8013 bash scripts/serve_gemma.sh --ensure   # a server on PORT of this node: reuse the running one, or start
#                                                          # one in the background (log logs/vllm-$PORT.log, pid .pid)
#                                                          # and return when it is ready (~3 min); it stays up
#   PORT=8013 bash scripts/serve_gemma.sh --stop           # stop the background server on PORT and wait until it is gone
# Stop a background server: pkill -f "vllm serve". Needs vLLM (VLLM_ENV: its env, else `vllm` on the PATH) and both checkpoints in the Hugging Face
# cache (HF_HUB_CACHE, default weights/huggingface/hub: scripts/download_weights.sh --gemma); a GPU with 80 GB or more.
GPU=${GPU:-0}; PORT=${PORT:-8013}; NAME=gemma-4-31b-it; SELF=$(realpath "$0")
# GEMMA_MEM: the share of the GPU vLLM takes (default 0.85; weights 60 GiB + activations, the rest is KV cache)

if [ "$1" = --stop ]; then
  cd "$(dirname "$SELF")/.." && P=$(cat logs/vllm-$PORT.pid 2>/dev/null)
  if [ -n "$P" ] && kill -- -$P 2>/dev/null; then
    while pgrep -g $P >/dev/null; do sleep 1; done; echo "Gemma server on port $PORT stopped"
  fi
  exit 0
fi

if [ "$1" = --ensure ]; then
  cd "$(dirname "$SELF")/.." && mkdir -p logs
  LOG=logs/vllm-$PORT.log; URL=http://127.0.0.1:$PORT
  if curl -sf -m 5 $URL/health >/dev/null; then
    curl -sf -m 5 $URL/v1/models | grep -q "\"$NAME\"" && { echo "using the Gemma server already running on port $PORT"; exit 0; }
    echo "port $PORT answers but does not serve $NAME: set PORT to a free port or GEMMA_URL to the Gemma server"; exit 1
  fi
  GPU=$GPU PORT=$PORT setsid bash "$SELF" > $LOG 2>&1 < /dev/null &
  S=$!; echo $S > logs/vllm-$PORT.pid
  trap '[ -n "$READY" ] || kill -- -$S 2>/dev/null' EXIT   # stopped if it never comes up
  echo "starting the Gemma server on GPU $GPU (log: $LOG), about 3 minutes. Grab your coffee :)"
  # startup milestones: a line of the vLLM log -> what to print (each printed once)
  MARKS=("Initializing a V1 LLM engine|vLLM engine initialising"
         "Model loading took|Gemma 4 31B loaded on the GPU (~60 GiB)"
         "torch.compile took|torch.compile done"
         "Capturing CUDA graphs|capturing CUDA graphs"
         "Multi-modal warmup completed|image-encoder warmup done"
         "init engine|engine warmup done"
         "Starting vLLM server|API server starting")
  seen=(); T0=$SECONDS
  until curl -sf $URL/health >/dev/null; do
    kill -0 $S 2>/dev/null || { echo "Gemma server died, see $LOG"; exit 1; }
    [ $((SECONDS - T0)) -gt 2700 ] && { echo "Gemma server not ready after 45 min, see $LOG"; exit 1; }
    for k in "${!MARKS[@]}"; do
      if [ -z "${seen[$k]}" ] && grep -qF "${MARKS[$k]%%|*}" $LOG 2>/dev/null; then
        seen[$k]=1; printf '  [%4ds] %s\n' $((SECONDS - T0)) "${MARKS[$k]#*|}"
      fi
    done
    sleep 5
  done
  READY=1
  if [ -n "$ONE_RUN" ]; then printf '  [%4ds] Gemma server ready; it stops once Gemma has answered\n' $((SECONDS - T0))
  else printf '  [%4ds] Gemma server ready; it stays up for the next runs (stop: pkill -f "vllm serve")\n' $((SECONDS - T0)); fi
  exit 0
fi

# vLLM: VLLM_ENV (its environment) if set, else `vllm` on the PATH
HF_HUB_CACHE=${HF_HUB_CACHE:-${OBMAP_WEIGHTS:-$(dirname "$SELF")/../weights}/huggingface/hub}   # as run.py
CACHE=${VLLM_CACHE:-$HOME/.cache/vllm}
VLLM=${VLLM_ENV:+$VLLM_ENV/bin/}vllm
snap() { local d=$HF_HUB_CACHE/models--google--$1; echo $d/snapshots/$(cat $d/refs/main); }
MODEL=$(snap gemma-4-31B-it); DRAFT=$(snap gemma-4-31B-it-assistant)
exec env -u PYTHONPATH -u VIRTUAL_ENV PATH=${VLLM_ENV:+$VLLM_ENV/bin:}$PATH CUDA_VISIBLE_DEVICES=$GPU HF_HUB_CACHE=$HF_HUB_CACHE \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_CACHE_ROOT=$CACHE/vllm TRITON_CACHE_DIR=$CACHE/triton \
  TORCHINDUCTOR_CACHE_DIR=$CACHE/inductor VLLM_USE_FLASHINFER_SAMPLER=0 \
  $VLLM serve "$MODEL" --served-model-name $NAME --host 127.0.0.1 --port $PORT \
    --dtype bfloat16 --max-model-len 4096 --gpu-memory-utilization ${GEMMA_MEM:-0.85} \
    --limit-mm-per-prompt '{"image": 1, "audio": 0}' --mm-processor-kwargs '{"max_soft_tokens": 280}' \
    --speculative-config "{\"model\": \"$DRAFT\", \"num_speculative_tokens\": 4}"
