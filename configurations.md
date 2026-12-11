# Configurations

Every setting lives in [`configs/default.yaml`](configs/default.yaml), with a comment on what it does. You can change any
of them for one run by adding `key=value` to the command:

```bash
bash scripts/run_video.sh --video my_clip.mp4 --categories "boat" --out out/my_clip recon.method=ours
```

## Rerunning a folder

The pipeline has five stages: `frames`, `recon`, `proposals`, `objects` and `viewer`. A stage whose output already
exists in the output folder is skipped, so a second run on the same folder only redoes what's missing. If you change a
setting on a folder you've already run, name the stage it belongs to and every stage after it with `--redo`:

```bash
bash scripts/run_video.sh ... --redo proposals objects viewer
```

The two reconstruction settings `recon.gravity=plane` and `recon.triangulate.enabled=true` are the exception. On a
finished run they only add their own step to the existing reconstruction, and the objects and the viewer are redone
for you.

## Input

- **Part of a video**: `--start 25:44 --end 25:56` uses only that stretch (seconds or mm:ss).
- **Frame rate**: frames are sampled at 3 per second by default; `--fps 2` changes that. The reconstruction compares
  every pair of frames, so long videos are worth sampling more sparsely.
- **Photos**: `--video` also takes a folder of images. They are used in name order.

## Categories

- **With definitions**: a plain list such as `--categories "cow,tree"` works, but a JSON file with a short definition
  for each category works much better. `instance_rule` says what counts as one object, and `exclude` names things
  that look similar but should be left out:

  ```json
  [{"name": "floating pier or dock",
    "definition": "A floating platform or jetty on the water where boats moor or people walk.",
    "instance_rule": "Each physically separate floating platform is one instance.",
    "exclude": ["fixed stone quay walls", "boats"]}]
  ```

- **Let Gemma choose**: leave out `--categories`. Gemma looks at 8 frames spread over the video and proposes up to 5
  categories that dominate the scene and can be counted, each with a definition. They are saved to
  `<out>/categories.json` and reused by later runs on that folder. To adjust them, edit the file and pass it back with
  `--categories <out>/categories.json --redo proposals objects viewer`. Categories you write yourself usually work
  better: Gemma tends to pick broad classes such as "furniture" where you would name "cabinet".

## Gemma

- **Local server (default)**: Gemma 4 31B runs on a vLLM server on the same machine. With two GPUs it gets the second
  one and stays up after the run, so later runs don't wait for it to start. With one GPU it starts and stops within
  every run (see the GPU requirements in the [README](README.md)).
  - Stop a server that is still running with `pkill -f "vllm serve"`; it also stops when your job ends. With
    `KEEP_GEMMA=0`, a run stops the server it started once it's done.
  - Start one without running anything, and wait until it's ready: `GPU=1 bash scripts/serve_gemma.sh --ensure`.
  - The server listens on 127.0.0.1, so runs have to be on the same machine. `PORT` changes its port (default 8013),
    and `GEMMA_URL=http://host:port/v1` points a run at a server elsewhere.
- **Hosted Gemma**: `--gemma-api` sends Gemma's requests to Google's Gemini API, which serves Gemma 4. It has a free
  tier: get a key at https://aistudio.google.com/apikey and `export GEMINI_API_KEY=...`. Keep the key out of any file
  you commit. The free tier allows only a few requests per minute, so this is slower. Any other OpenAI-compatible
  endpoint works too: set `proposals.gemma.api`.
- **Reusing earlier answers**: `proposals.replay=<out>/proposals/boxes.json` takes the boxes of an earlier run, and
  Gemma isn't asked at all. Gemma never answers exactly the same way twice, even with fixed seeds, so this is how you
  reproduce a run exactly; the examples do this. The input has to give the same frames.

## Small and crowded objects

Gemma sees each frame at a low resolution. Two problems follow, and by default a second round of questions fixes each
of them. Both rounds cost extra time; turn them off to get the paper's proposals.

- **Small objects** (`proposals.zoom`): small objects that touch each other can end up in a single box. So every box
  smaller than 2% of the frame is asked about again on a full-resolution crop around it, and split up if Gemma now
  sees several objects there. This is one extra request per small box: about 40 s for a harbour with some 140 small
  boats, and about 6 minutes for a herd of 30 or more cows. Off: `proposals.zoom.enabled=false`.
- **Crowded frames** (`proposals.split`): when a frame holds so many objects that Gemma's answer is cut off before the
  list ends, the frame is asked about again in two halves, each at full resolution. Off:
  `proposals.split.enabled=false`.

## 3D reconstruction

- **Method**: by default (`recon.method=loopmap`), [LoopMap](https://github.com/facebookresearch/loopmap) gives the
  cameras and the depth of every frame, and Pi3X fills in two things LoopMap doesn't provide. LoopMap's depth has no
  real-world scale, so Pi3X's metric depth sets it; the 3D boxes rely on it. LoopMap also gives no confidence per
  pixel, so Pi3X's confidence is used to leave out the sky and unreliable points, as in our paper. This needs no bundle
  adjustment and no extra packages. `recon.method=ours` runs the pipeline of our paper instead: VGGT-Omega, bundle adjustment on RoMaV2 matches, and Pi3X conditioned on the adjusted cameras. It is
  slower (about 4 minutes instead of under one for 88 frames) and needs pycolmap (see [INSTALL.md](INSTALL.md)). The
  examples' reconstructions were made with it.
- **Far-away objects outdoors**: `recon.triangulate.enabled=true`. Pi3X's depth can drift relative to the cameras, so
  a distant boat may land a few metres apart in different views. This re-triangulates every pixel from dense RoMaV2
  matches and keeps the pixels that triangulate well. It takes about 20 s per 20 frames. The paper's harbour and
  garden results use it, with `recon.method=ours`.
- **When GeoCalib gets gravity wrong**: `recon.gravity=plane`. GeoCalib finds "up" from vertical lines in the images,
  so it struggles without them, for instance in top-down views from a robot camera over a table. This setting takes
  "up" to be the normal of the largest flat surface instead, such as the table or the floor. `recon/recon_info.json`
  tells you how much tilt it corrected.
