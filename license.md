# Licenses

Our own code, the multicut object mapping (`obmap/`, `run.py`, `scripts/` and `configs/`), is released under the
[MIT license](LICENSE). The pipeline also relies on models and code from others, each under its own license, and
you'll need to follow those as well. **Several of them are for non-commercial use only** (marked below), so the
pipeline as a whole is suitable for non-commercial research.

| Component | Used for | Code | Weights |
| - | - | - | - |
| [Gemma 4](https://huggingface.co/google/gemma-4-31B-it) | 2D boxes | (vLLM: Apache 2.0) | Apache 2.0 ([Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license)) |
| [SAM 3](https://github.com/facebookresearch/sam3) | 2D masks | SAM License | SAM License |
| [LoopMap](https://github.com/facebookresearch/loopmap) | cameras and depth (default reconstruction) | FAIR Noncommercial Research License (**non-commercial**) | FAIR Noncommercial Research License (**non-commercial**) |
| [VGGT-Omega](https://github.com/facebookresearch/vggt-omega) | 3D reconstruction (`recon.method=ours`) | FAIR Noncommercial Research License | FAIR Noncommercial Research License (**non-commercial**) |
| [Pi3X](https://github.com/yyfz/Pi3) | 3D reconstruction; with LoopMap, the metric scale and the confidence | Pi3 license, BSD-2-Clause for academic use (**non-commercial**) | CC BY-NC 4.0 (**non-commercial**) |
| [RoMaV2](https://github.com/Parskatt/RoMaV2) | matches for bundle adjustment and triangulation | MIT | MIT (release v2.0.1) |
| [GeoCalib](https://github.com/cvg/GeoCalib) | gravity | Apache 2.0 | Apache 2.0 |
| [COLMAP / pycolmap](https://github.com/colmap/colmap) | bundle adjustment | BSD-3-Clause | |
| [MoGe](https://github.com/microsoft/MoGe) (geometry utilities) | focal length from Pi3X's points | MIT | |
| [RAMA](https://github.com/pawelswoboda/RAMA) | multicut solver | BSD-3-Clause | |
| [Boxer](https://github.com/facebookresearch/boxer) (BoxerNet) | 3D boxes | CC BY-NC 4.0 (**non-commercial**; some parts differ, see its NOTICE) | Boxer license, with [DINOv3](https://ai.meta.com/resources/models-and-libraries/dinov3-license) (DINOv3 License) and [OWLv2](https://huggingface.co/google/owlv2-base-patch16-ensemble) (Apache 2.0) |
| IDFormer (ours) | affinities | MIT | TODO |
