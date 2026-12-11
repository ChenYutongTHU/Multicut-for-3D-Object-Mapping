"""OBMap MVP: open-vocabulary 3D object mapping from an RGB video (inference only). See README.md."""
import os
import sys

# third_party/ holds the git submodules at pinned commits (scripts/setup.sh), first on the path so that they are used
# even where another version of the package is installed: Pi3 (`pi3`, + pi3.patch), RoMaV2 (`romav2`), boxer (+ boxer.patch)
_TP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'third_party')
for _p in (_TP, os.path.join(_TP, 'Pi3'), os.path.join(_TP, 'RoMaV2', 'src'),
           os.path.join(_TP, 'boxer')):   # boxer's own code imports `boxernet` / `utils` from its repo root
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Weights: configs/default.yaml names them ${weights:<file>} (in OBMAP_WEIGHTS, default <repo>/weights, filled by
# scripts/download_weights.sh) or ${repo:<path in this repository>}. Packages that download their own weights (RoMaV2,
# GeoCalib, DINOv3's code for RoMaV2) use the torch hub cache: <weights>/torch_hub unless TORCH_HOME is set; SAM 3 the
# Hugging Face cache: <weights>/huggingface/hub unless HF_HUB_CACHE is set (the login token stays in HF_HOME).
from omegaconf import OmegaConf  # noqa: E402

REPO = os.path.dirname(_TP)
WEIGHTS = os.path.abspath(os.environ.get('OBMAP_WEIGHTS', os.path.join(REPO, 'weights')))
OmegaConf.register_new_resolver('weights', lambda p: os.path.join(WEIGHTS, p), replace=True)
OmegaConf.register_new_resolver('repo', lambda p: os.path.join(REPO, p), replace=True)
os.environ.setdefault('TORCH_HOME', os.path.join(WEIGHTS, 'torch_hub'))
os.environ.setdefault('HF_HUB_CACHE', os.path.join(WEIGHTS, 'huggingface', 'hub'))
