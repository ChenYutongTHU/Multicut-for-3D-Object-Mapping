# Installation

OBMap runs on Linux with NVIDIA GPUs. Tested on NVIDIA GH200 (96 GB). How much GPU memory you need:

| | GPU memory |
| - | - |
| Gemma 4 31B (local vLLM server) | 80 GB (the weights alone take 60 GiB) |
| 3D reconstruction, LoopMap + Pi3X (default) | up to 35 GiB on our examples (7 to 88 frames; more frames need more) |
| 3D reconstruction, ours (`recon.method=ours`) | up to 41 GiB on our examples |
| SAM 3 | up to ~8 GiB |
| IDFormer, multicut and 3D boxes | up to ~4 GiB |

One GPU with 80 GB or more runs everything: `scripts/run_video.sh` sees that only one GPU is visible, starts Gemma
after the reconstruction and stops it before SAM 3 (about 3 extra minutes per run, for starting the server). With two
GPUs, Gemma gets the second one: its server starts while the reconstruction runs on the first, and stays up between
runs, so later runs don't wait for it. On a smaller GPU, use Google's hosted Gemma
(`--gemma-api`, free tier), or start with the examples: they come with Gemma's boxes saved and need ~8 GiB.

## 1. Code

```bash
git clone https://github.com/ChenYutongTHU/Multicut-for-3D-Object-Mapping.git && cd Multicut-for-3D-Object-Mapping
bash scripts/setup.sh        # submodules at pinned commits (Pi3, RoMaV2, boxer) + our patches
```

## 2. Weights

Three of the models are gated on Hugging Face: request access at https://huggingface.co/facebook/loopmap,
https://huggingface.co/facebook/VGGT-Omega and https://huggingface.co/facebook/sam3, then log in once with `hf auth login` (a token from
https://huggingface.co/settings/tokens). Then

```bash
bash scripts/download_weights.sh            # ~13 GB into weights/
bash scripts/download_weights.sh --gemma    # + Gemma 4 31B for a local server, ~65 GB
```

Everything goes into `weights/` (set `OBMAP_WEIGHTS` for another folder):

| | |
| - | - |
| `idformer.pt` | IDFormer (ours) |
| `loopmap.safetensors`, `pi3x.safetensors` | LoopMap and Pi3X (the default 3D reconstruction) |
| `vggt_omega_1b_512.pt` | VGGT-Omega (our paper's 3D reconstruction, with Pi3X) |
| `boxer/` | BoxerNet with its DINOv3 / OWLv2 (3D boxes) |
| `huggingface/` | SAM 3, and Gemma 4 with `--gemma` |
| `torch_hub/` | RoMaV2 and GeoCalib, downloaded on first use |

## 3. Python environment

We use Python 3.12 with PyTorch 2.6 (CUDA 12) and flash-attn 2. Install those first in whatever way suits your
machine, then:

```bash
pip install omegaconf==2.3.0 opencv-python-headless imageio-ffmpeg scikit-learn scipy einops rich tqdm timm==1.0.25 \
  ftfy==6.1.1 regex iopath huggingface_hub safetensors kornia matplotlib requests pillow plyfile
pip install --no-build-isolation "git+https://github.com/pawelswoboda/RAMA.git@ee459d6cc0c51b56f82690e91ddf769064e2a47e"
pip install --no-deps "git+https://github.com/facebookresearch/vggt-omega.git@39a0cb8" \
  "git+https://github.com/facebookresearch/sam3.git@c12f6a4" \
  "git+https://github.com/cvg/GeoCalib.git@982f625d822fbb2b50c65d123fd1362a5c01ec2c" \
  "git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b" \
  "git+https://github.com/EasternJournalist/utils3d.git@3913c65d81e05e47b9f367250cf8c0f7462a0900" \
  "git+https://github.com/facebookresearch/loopmap.git@55eeb37"
```

The default reconstruction (LoopMap) needs nothing more. The paper's reconstruction (`recon.method=ours`) also needs
pycolmap for bundle adjustment: `pip install pycolmap==3.13.0`. PyPI has wheels for x86_64 but not for ARM64 (e.g.
GH200); there, build COLMAP 3.13 from source following https://colmap.github.io/install.html.

For a local Gemma server, install vLLM 0.31 in a separate environment (it brings its own PyTorch) and point
`VLLM_ENV` at it, or have `vllm` on the PATH. `scripts/run_video.sh` starts it for you (`scripts/serve_gemma.sh`).


## 4. Check the installation

Download the examples folder (link coming) and run them: each scene must end with "identical to the expected result".

```bash
bash scripts/run_examples.sh <examples folder> out/examples
```

On a GPU of another type the last digits of the boxes can differ (the GPU kernels differ), so the comparison may say
DIFFERENT while the objects are the same: compare the pages.
