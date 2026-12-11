#!/bin/bash
# Download the weights the pipeline needs (once, ~13 GB; + ~65 GB with --gemma for a local Gemma server):
#   weights/idformer.pt              IDFormer (ours)                      huggingface $OBMAP_HF_REPO
#   weights/vggt_omega_1b_512.pt     VGGT-Omega                           huggingface facebook/VGGT-Omega  (gated: request
#                                                                         access on its page, then `hf auth login`)
#   weights/pi3x.safetensors         Pi3X                                 huggingface yyfz233/Pi3X
#   weights/loopmap.safetensors      LoopMap (default reconstruction)     huggingface facebook/loopmap     (gated, as above)
#   weights/boxer/                   BoxerNet + its DINOv3 / OWLv2        huggingface facebook/boxer
#                                    (third_party/boxer/ckpts links to it: boxer reads its weights from there)
#   Hugging Face cache               SAM 3                                huggingface facebook/sam3        (gated, as above)
#   --gemma: Hugging Face cache      Gemma 4 31B + its draft model        huggingface google/gemma-4-31B-it(-assistant)
# RoMaV2 and GeoCalib download their own weights on first use (into weights/torch_hub, or $TORCH_HOME).
#   bash scripts/download_weights.sh [--gemma]
# OBMAP_WEIGHTS changes the weights folder (default <repo>/weights; run.py reads the same variable).
set -e
cd "$(dirname "$0")/.."
W=${OBMAP_WEIGHTS:-$PWD/weights}; mkdir -p "$W/boxer"
export HF_HUB_CACHE=${HF_HUB_CACHE:-$W/huggingface/hub}   # where run.py and serve_gemma.sh look (the login token stays in HF_HOME)
[ -e third_party/boxer/ckpts ] || ln -s "$W/boxer" third_party/boxer/ckpts
REPO=${OBMAP_HF_REPO:-ChenYutongTHU/OBMap}     # TODO(release): the Hugging Face repo holding idformer.pt
get() {   # <repo> <file in the repo> <destination file>
  if [ -s "$3" ]; then echo "have $3"; return; fi
  echo "downloading $1/$2 -> $3"
  python - "$1" "$2" "$3" <<'EOF'
import os, shutil, sys
from huggingface_hub import hf_hub_download
repo, name, dst = sys.argv[1:4]
tmp = os.path.join(os.path.dirname(dst), ".download")   # straight to disk (not via the cache), then renamed
os.replace(hf_hub_download(repo, name, local_dir=tmp), dst)
shutil.rmtree(tmp, ignore_errors=True)
EOF
}
get "$REPO" idformer.pt "$W/idformer.pt"
get facebook/VGGT-Omega vggt_omega_1b_512.pt "$W/vggt_omega_1b_512.pt"
get yyfz233/Pi3X model.safetensors "$W/pi3x.safetensors"
get facebook/loopmap model.safetensors "$W/loopmap.safetensors"
for f in boxernet_hw960in4x6d768-3e37cfc4.ckpt dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth owlv2-base-patch16-ensemble.pt; do
  get facebook/boxer "$f" "$W/boxer/$f"
done
snapshot() { echo "downloading $1 into the Hugging Face cache"; python -c "from huggingface_hub import snapshot_download as s; s('$1')"; }
snapshot facebook/sam3
if [ "$1" = --gemma ]; then
  snapshot google/gemma-4-31B-it
  snapshot google/gemma-4-31B-it-assistant
fi
echo "done: weights in $W"
