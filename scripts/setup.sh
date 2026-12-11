#!/bin/bash
# After cloning: fetch the submodules at their pinned commits and apply our patches. Safe to run twice.
#   third_party/Pi3      yyfz/Pi3 08d7288 + pi3.patch (attention kernel selection: the numerics of the paper's runs)
#   third_party/RoMaV2   Parskatt/RoMaV2 95c9968 (v2.0.1), unmodified
#   third_party/boxer    facebookresearch/boxer fd6bf73 + boxer.patch (our 2 commits: "yutong modifications",
#                        "boxernet: DEBUG_BOXER off")
# obmap/__init__.py puts them on the Python path; nothing is pip-installed here.
#   bash scripts/setup.sh
set -e
cd "$(dirname "$0")/.."
git submodule update --init --recursive
patch_once() {   # <submodule dir> <patch>
  if git -C "$1" apply --reverse --check "$2" 2>/dev/null; then echo "$(basename "$1"): patch already applied"
  else git -C "$1" apply --whitespace=nowarn "$2" && echo "$(basename "$1"): patch applied"; fi
}
patch_once third_party/Pi3 ../pi3.patch
patch_once third_party/boxer ../boxer.patch
echo "next: bash scripts/download_weights.sh (the weights, into weights/)"
