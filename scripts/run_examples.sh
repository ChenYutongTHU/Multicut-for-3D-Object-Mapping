#!/bin/bash
# Reproduce the example scenes (the project page's demos) from their shipped reconstruction and Gemma boxes: no Gemma,
# no reconstruction, so the result is the page's. Each example folder holds
#   frames/  recon/  proposals/boxes.json  categories.json  recipe.txt (the config overrides of its run)
#   expected/{objects.json, viewer.html, viewer_2d.html} (the result to compare with; index.html links all the pages)
#   bash scripts/run_examples.sh <examples dir> [out dir (default out/examples)] [Name ...]
# Then open <out dir>/<Name>/viewer.html. The objects stage runs IDFormer, the multicut and BoxerNet on one GPU (GPU, default 0).
# To run an example from its frames instead (new reconstruction, Gemma boxes still replayed: close to, not identical to,
# the page, since the reconstruction varies slightly between runs and GPUs):
#   python run.py --video <ex>/frames/images --out out/<Name>-full proposals.replay=<ex>/proposals/boxes.json $(cat <ex>/recipe.txt) recon.method=ours
# (recon.method=ours: the paper's reconstruction, which the examples used; leave it out for LoopMap)
set -e
cd "$(dirname "$0")/.."
EX=${1:?usage: run_examples.sh <examples dir> [out dir] [Name ...]}; OUT=${2:-out/examples}; shift $(( $# < 2 ? $# : 2 ))
NAMES=("$@"); [ ${#NAMES[@]} -eq 0 ] && NAMES=($(cd "$EX" && ls -d */ | tr -d /))
[ -n "$VENV" ] && source "$VENV/bin/activate"
mkdir -p "$OUT"; fail=0
for n in "${NAMES[@]}"; do
  e=$EX/$n; o=$OUT/$n
  [ -f "$e/proposals/boxes.json" ] || { echo "$n: not an example folder, skipped"; continue; }
  rm -rf "$o"; mkdir -p "$o/proposals"
  cp -r "$e/frames" "$e/recon" "$o/"                         # stages 0-1 are skipped: their outputs exist
  CUDA_VISIBLE_DEVICES=${GPU:-0} python run.py --video "$o/frames/images" --out "$o" \
    proposals.replay="$e/proposals/boxes.json" $(cat "$e/recipe.txt" 2>/dev/null) > "$o/run.log" 2>&1 \
    || { echo "$n: FAILED, see $o/run.log"; fail=1; continue; }
  if cmp -s "$o/objects.json" "$e/expected/objects.json"; then r='identical to the expected result'
  else r='DIFFERENT from the expected result'; fail=1; fi
  echo "$n: $(grep -o '"label"' "$o/objects.json" | wc -l) objects, $r -> $o/viewer.html"
done
exit $fail
