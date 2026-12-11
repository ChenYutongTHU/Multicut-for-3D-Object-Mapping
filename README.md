# Learning Affinities, Optimizing Identities: Minimum Cost Multicut for 3D Object Mapping

[Project page](https://chenyutongthu.github.io/research/multicut-objmap/) · Paper: (link coming)

Give it an RGB video, or a handful of photos, and tell it which categories you care about. It finds every object of
those categories, counts them, and returns each one as a 3D point cloud with a 3D bounding box: a 3D object map of the
scene.

It works on indoor and outdoor scenes and on open-vocabulary categories. Every model in it is open source, so it runs
at no API cost.

We treat the task as a [minimum cost multicut](https://en.wikipedia.org/wiki/Correlation_clustering) problem.
[Gemma 4](https://deepmind.google/models/gemma/gemma-4/) and [SAM 3](https://ai.meta.com/research/sam3/) find 2D masks
in every frame. Our IDFormer then predicts how likely each pair of masks is to show the same object, and the
[RAMA](https://github.com/pawelswoboda/RAMA) solver turns these affinities into one consistent partition of all the
masks. Each cluster becomes an object, lifted to a 3D point cloud and a bounding box.


## Installation

```bash
git clone https://github.com/ChenYutongTHU/Multicut-for-3D-Object-Mapping.git && cd Multicut-for-3D-Object-Mapping
bash scripts/setup.sh              # fetches the submodules and applies our patches
bash scripts/download_weights.sh   # puts the weights into weights/ (three models are gated, see INSTALL.md)
bash scripts/download_examples.sh  # TODO: the examples' frames and intermediate results
```

[INSTALL.md](INSTALL.md) covers the Python environment and the weights in detail.

### GPU requirements

The stages run one after another, so what you need is the largest stage, not their sum. Peak GPU memory on our
examples (7 to 88 frames, measured on an NVIDIA GH200):

| Stage | Peak GPU memory |
| - | - |
| Gemma 4 31B on a local vLLM server (2D boxes) | a GPU with 80 GB or more (the weights alone take 60 GiB) |
| SAM 3 (2D masks) | up to 7.4 GiB |
| 3D reconstruction with [LoopMap](https://github.com/facebookresearch/loopmap) and Pi3X (default) | up to 35 GiB |
| 3D reconstruction with our paper's pipeline (`recon.method=ours`) | up to 41 GiB |
| IDFormer, the multicut and BoxerNet (objects and 3D boxes) | up to 4.1 GiB |

Without Gemma, the largest stage is the 3D reconstruction: up to 35 GiB by default, or 41 GiB with our pipeline,
whose peak comes from the camera-conditioned Pi3X step. Longer videos need more. Our own part of the method, IDFormer
and the multicut, never needs more than about 4 GiB.

**One GPU or two?** Both work, and `scripts/run_video.sh` picks the right setup from the GPUs it can see.

- **One GPU** (80 GB or more): Gemma and the rest of the pipeline take turns. Gemma's server needs most of the GPU, so
  it can only start once the reconstruction is done, and it has to stop again before SAM 3. Starting it takes 2 to 3
  minutes, and every run pays that again. Gemma's answers themselves are quick, so this wait is what makes a one-GPU
  run slow: 268 s for a 7-frame clip, half of it spent waiting for the server.
- **Two GPUs** (recommended): Gemma gets the second GPU. Its server starts while the first GPU reconstructs the scene,
  and it stays up after the run. The first run still waits for most of the startup, but every later run on the same
  machine reuses the server: 117 s for the same clip.
- **A smaller GPU**: use Google's hosted Gemma instead (`--gemma-api`, there is a free tier). No GPU is needed for
  Gemma, but it is slower because the free tier allows only a few requests per minute. The rest then needs the memory
  of the reconstruction, as above.


## Examples

TODO: `scripts/download_examples.sh` (coming) downloads our example scenes with their frames, reconstructions and
Gemma's boxes. To run them:

```bash
bash scripts/run_examples.sh <examples folder>
```

This loads the saved reconstruction and 2D boxes, runs IDFormer and the multicut, and estimates the 3D point clouds
and boxes. Each scene's result is written to `out/examples/<scene>/viewer.html`, and the script checks that it matches
our own result.

To recompute an example from its frames, reconstruction and Gemma included, run it like any of your own videos
(next section), on `<examples folder>/<scene>/frames/images` with `--categories <examples folder>/<scene>/categories.json`.


## Run it on your own video

```bash
export CUDA_VISIBLE_DEVICES=0,1   # one GPU works too, but a second one keeps Gemma's server running between runs
bash scripts/run_video.sh --video <a video, or a folder of photos> --categories "cow,tree,fence" --out out/my_scene
```

For example, on the harbour photos that come with this repository:

```bash
bash scripts/run_video.sh --video examples/harbor/images --categories examples/harbor/categories.json --out out/harbor
```

Then open `out/harbor/viewer.html`.

Categories work much better when each has a short definition, as in `examples/harbor/categories.json`:

```json
[{"name": "boat", "definition": "A boat or ship on or at the water (rowing boats, sailing boats, motor boats, passenger ships).",
  "instance_rule": "One instance per hull."}]
```

Leave out `--categories` and Gemma proposes the categories itself. [configurations.md](configurations.md) explains
this and every other option: using only part of a video, the reconstruction method, the hosted Gemma, small and
crowded objects, and more.

### Outputs

| File | What's in it |
| - | - |
| `viewer.html` | The input next to Gemma's 2D boxes, with one frame slider for both, and below them the objects in 3D: show boxes and points, colour by object or category, save a PNG. |
| `viewer_2d.html` | Linked from `viewer.html`: one row per multicut cluster with its masks over time, including the clusters and masks that were filtered out, and why. |
| `objects.json` | One line per object: its label, how many views it was seen in, and its 3D box. |
| `objects.bin` | The full objects (masks per view, boxes), to load in Python with `torch.load`. |
| `association.json` | The multicut's clusters per category. |
| `categories.json` | The categories Gemma proposed, if you didn't give any. |
| `recon/` | The camera poses and a metric point map per frame (`recon.bin`), and `recon_info.json`. |
| `proposals/` | Gemma's boxes (`boxes.json`) and SAM 3's masks. |


## Limitations

- **Static scenes only.** Objects that move during the video break the reconstruction and the association. Mapping
  dynamic objects is future work.
- **Geometry is only as good as the reconstruction.** Errors of the 3D reconstruction (LoopMap and Pi3X, or our
  paper's pipeline) carry over to the objects. Each object's point cloud also covers only the surfaces the camera
  saw. For complete shapes, an object-level generation model such as
  [MV-SAM3D](https://github.com/devinli123/MV-SAM3D), or a VLM agent, can turn each object's 2D masks into a full
  mesh.
- **Detection is only as good as the 2D models.** Objects that Gemma 4 misses or SAM 3 segments poorly cannot be
  recovered later. Stronger image models will improve the results directly.

Section S6 of our paper, Limitations and Future Directions, discusses these in more detail.


## License

Our code is released under the [MIT license](LICENSE). The pipeline also uses models from others, and several of them
are for non-commercial use only, so the pipeline as a whole is for non-commercial research. [license.md](license.md)
lists every component and its license.
