"""OBMap MVP: an RGB video (or a folder of photos) + object categories -> 3D objects (points + a box each) + a viewer page.

    python run.py --video clip.mp4 --categories cats.json --out out/clip [--start 25:44 --end 25:56] [--fps 3] [key=value ...]
    python run.py --video clip.mp4 --out out/clip --gemma-api        # Gemma proposes the categories; hosted Gemma API

Configuration (configs/default.yaml) values are overridden with key=value arguments (dotted paths, as in Hydra), e.g.
    proposals.zoom.enabled=false         no second Gemma pass on crops around small boxes (faster)
    proposals.split.enabled=false        no re-asking the two halves of a frame whose Gemma answer is cut off
    recon.triangulate.enabled=true       re-triangulate the points with the BA cameras
    recon.ba.enabled=false frames.fps=2  (any key of the config)

Stages (each skipped when its output exists; --redo <stage ...> forces them):
    frames     <out>/frames/images/*.jpg                       video -> JPEG frames            (obmap/frames.py)
    recon      <out>/recon/recon.bin                           cameras + metric point maps     (obmap/recon.py)
    proposals  <out>/proposals/{boxes.json,masks.bin}          Gemma 4 boxes -> SAM 3 masks    (obmap/proposals.py)
               (+ <out>/categories.json without --categories:  Gemma's proposed categories)
    objects    <out>/objects.bin, objects.json                 IDFormer + multicut -> 3D boxes (obmap/association.py, boxes.py)
    viewer     <out>/viewer.html, viewer_2d.html               3D page (+ input clip, Gemma's  (obmap/viewer.py,
                                                               boxes), 2D tracklet page        viewer_2d.py)
The proposals stage needs Gemma: a running vLLM server (scripts/serve_gemma.sh; --gemma_url, default from the config), or
with --gemma-api a hosted API (default Google's Gemini API, key in the env var GEMINI_API_KEY: proposals.gemma.api).
--categories: a JSON list [{"name": ..., "definition": ..., "instance_rule": ...}] or a comma-separated list of names;
omitted: Gemma proposes at most 5 dominant, countable categories from frames of the video (proposals.categories).
"""
import argparse
import gc
import json
import logging
import os
import subprocess
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from obmap import association, boxes, frames, proposals, recon, viewer   # noqa: E402
from obmap.viewer_2d import write_page_2d                                # noqa: E402
from obmap.idformer.scene import build_scene                             # noqa: E402

STAGES = ['frames', 'recon', 'proposals', 'objects', 'viewer']
log = logging.getLogger('obmap')


def load_categories(arg):
    if os.path.isfile(arg):
        cats = json.load(open(arg))
        return [c if isinstance(c, dict) else {'name': c} for c in cats]
    return [{'name': n.strip()} for n in arg.split(',') if n.strip()]


def get_categories(a, frame_paths, cfg, pdir):
    """--categories, or (omitted) the categories Gemma proposes from the video, kept in <out>/categories.json: a rerun
    reuses them (edit that file and pass it as --categories to change them; --redo proposals asks Gemma again)."""
    if a.categories:
        return load_categories(a.categories)
    path = os.path.join(a.out, 'categories.json')
    if os.path.exists(path) and 'proposals' not in a.redo:
        cats = load_categories(path)
        log.info('categories (proposed by Gemma in an earlier run, %s): %s', path, ', '.join(c['name'] for c in cats))
        return cats
    cats = proposals.propose_categories(frame_paths, cfg.proposals.gemma, cfg.proposals.categories, pdir)
    json.dump(cats, open(path, 'w'), indent=1)
    return cats


def gemma_window(a):
    """Run a.gemma_start just before Gemma is asked (after the reconstruction) and return the function that runs
    a.gemma_stop once Gemma has answered (if given). scripts/run_video.sh sets them: on one GPU, start and stop the
    server around Gemma (PyTorch's cache is freed first, as the server needs the GPU); on two GPUs, wait for the server
    it started in the background before the reconstruction."""
    if a.gemma_stop:
        gc.collect()
        torch.cuda.empty_cache()
        log.info('one GPU: starting the Gemma server next to this run (%.1f GiB held here)',
                 torch.cuda.memory_reserved() / 2**30)
    subprocess.run(a.gemma_start, shell=True, check=True)
    stopped = []

    def stop():
        if a.gemma_stop and not stopped:
            stopped.append(1)
            subprocess.run(a.gemma_stop, shell=True)
            log.info('one GPU: Gemma server stopped, the GPU is free for SAM 3')
    return stop


def objects_summary(objects):
    """objects.json: one line per object, without the masks."""
    out = []
    for k, o in enumerate(objects):
        b = o.get('bbox3d')
        out.append({'id': k, 'label': o['label'], 'n_views': int(len(np.unique(o['mask_xyi'][:, 2].cpu().numpy()))),
                    'n_masks': o['n_obs'], 'n_pixels': int(len(o['mask_xyi'])),
                    'box': None if b is None else {'centroid': np.round(b['centroid'], 4).tolist(),
                                                   'axes': np.round(b['axes'], 5).tolist(),
                                                   'extents': np.round(b['extents'], 4).tolist(),
                                                   'source': 'points' if o['box_info'].get('refit_points') else 'boxernet'}})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--video', required=True, help='a video file or a folder of images')
    ap.add_argument('--categories', default=None,
                    help='JSON file or comma-separated names (default: Gemma proposes them, saved as <out>/categories.json)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--start', default=None, help='clip start (seconds or mm:ss)')
    ap.add_argument('--end', default=None, help='clip end (seconds or mm:ss)')
    ap.add_argument('--fps', type=float, default=None, help='sampling rate (default: the config)')
    ap.add_argument('--config', default=os.path.join(ROOT, 'configs', 'default.yaml'))
    ap.add_argument('--gemma_url', default=None, help='vLLM server URL(s), comma-separated (default: the config)')
    ap.add_argument('--gemma-api', '--gemma_api', dest='gemma_api', action='store_true',
                    help='use a hosted Gemma API instead of a local vLLM server (proposals.gemma.api; key in $GEMINI_API_KEY)')
    ap.add_argument('--redo', nargs='*', default=[], metavar='STAGE',
                    help=f're-run these stages even if their output exists ({", ".join(STAGES)})')
    ap.add_argument('--stop_after', default=None, choices=STAGES)
    ap.add_argument('--gemma_start', default=None, help='a shell command run only when Gemma is about to be asked '
                    '(after the reconstruction), e.g. one that starts the Gemma server or waits for it; --gemma_stop is run '
                    'once Gemma has answered (before SAM 3). scripts/run_video.sh sets both on a one-GPU node, so Gemma '
                    'gets the GPU to itself, and only --gemma_start on two GPUs, to wait for the server it started')
    ap.add_argument('--gemma_stop', default=None, help='see --gemma_start')
    a, extra = ap.parse_known_args()
    # key=value config overrides may stand anywhere, also after --redo (whose list would otherwise take them)
    a.overrides = [x for x in extra + a.redo if '=' in x and not x.startswith('-')]
    a.redo = [x for x in a.redo if x not in a.overrides]
    bad = [x for x in extra if x not in a.overrides] + [x for x in a.redo if x not in STAGES]
    if bad:
        ap.error(f'unrecognized arguments: {" ".join(bad)} (stages: {", ".join(STAGES)}; config overrides are key=value)')
    # our progress lines (obmap.*) at INFO; third-party libraries (VGGT-Omega's 'dinov3', SAM 3, ...) only from WARNING
    logging.basicConfig(level=logging.WARNING, format='[%(asctime)s %(name)s] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger('obmap').setLevel(logging.INFO)
    cfg = OmegaConf.load(a.config)
    OmegaConf.set_struct(cfg, True)                    # an override of a key the config does not have is an error
    try:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(a.overrides))
    except Exception as e:
        ap.error(f'config override: {e}')
    if a.overrides:
        log.info('config overrides: %s', ' '.join(a.overrides))
    if a.gemma_url:
        cfg.proposals.gemma.vllm_urls = a.gemma_url.split(',')
    if a.gemma_api:
        cfg.proposals.gemma.backend = 'api'
    if proposals.is_api(cfg.proposals.gemma) and not cfg.proposals.replay:
        proposals.api_key(cfg.proposals.gemma)      # fail now, not after the reconstruction, if the key is missing
    device = cfg.device
    os.makedirs(a.out, exist_ok=True)
    todo = lambda st, path: st in a.redo or not os.path.exists(path)
    t0 = time.time()

    fdir = os.path.join(a.out, 'frames')
    if todo('frames', os.path.join(fdir, 'frames.json')):
        n = frames.extract_frames(a.video, fdir, fps=a.fps or cfg.frames.fps, start=a.start, end=a.end)
        log.info('frames: %d', n)
    imgs = frames.read_frames(fdir)
    frame_paths = [os.path.join(fdir, 'images', f'{i:06d}.jpg') for i in range(len(imgs))]
    if a.stop_after == 'frames':
        return

    rdir = os.path.join(a.out, 'recon')
    if todo('recon', os.path.join(rdir, 'recon.bin')):
        rec = recon.run(imgs, cfg.recon, device, rdir, paths=frame_paths)
    else:
        rec = torch.load(os.path.join(rdir, 'recon.bin'), map_location='cpu', weights_only=False)
        if recon.needs_finish(rec, cfg.recon):   # e.g. recon.gravity=plane / triangulation asked for on an existing run
            rec = recon.refinish(cfg.recon, device, rdir)
            a.redo += ['objects', 'viewer']                                 # they were built on the old points
    if a.stop_after == 'recon':
        return

    pdir = os.path.join(a.out, 'proposals')
    if todo('proposals', os.path.join(pdir, 'masks.bin')):
        paths = frame_paths
        gemma_done = None
        if a.gemma_start and not cfg.proposals.replay and not proposals.is_api(cfg.proposals.gemma):
            gemma_done = gemma_window(a)       # one GPU: the server starts now and stops before SAM 3; two: wait for it
        try:
            cats = [] if cfg.proposals.replay else get_categories(a, paths, cfg, pdir)
            _, masks = proposals.run(paths, imgs, cats, cfg.proposals, device, pdir, gemma_done=gemma_done)
        finally:
            if gemma_done:
                gemma_done()
    else:
        masks = torch.load(os.path.join(pdir, 'masks.bin'), weights_only=False)
    if a.stop_after == 'proposals':
        return

    if todo('objects', os.path.join(a.out, 'objects.bin')):
        half = os.path.join(rdir, 'halfres')
        meta = torch.load(os.path.join(half, 'meta.pt'), weights_only=False)
        halfres = {'points': np.load(os.path.join(half, 'points.npy')), 'conf': np.load(os.path.join(half, 'conf.npy')),
                   'c2w': meta['c2w'], 'K_norm': meta['K_norm']}
        fids = rec['frame_indices'].tolist()
        scene = build_scene([imgs[f] for f in fids], fids, masks, halfres, rec['frame_valid'].tolist(),
                            cfg.association.min_mask_pixels)
        objects, P_by_category, _ = association.run(scene, rec, cfg.association, device)
        # the multicut's clusters, incl. the ones dropped (< min_nV masks), for viewer_2d.html: per category its
        # observations as [frame, index in masks.bin[frame]] and the clusters as lists of observation indices
        json.dump({'min_nV': cfg.association.min_nV, 'min_mask_pixels': cfg.association.min_mask_pixels,
                   'categories': {c: {'obs': [[int(fids[o['img_id0']]), int(o['mask_idx'])]
                                              for o in scene['proposals2d_by_category'][c]],
                                      'clusters': [torch.where(row)[0].tolist() for row in P]}
                                  for c, P in P_by_category.items()}},
                  open(os.path.join(a.out, 'association.json'), 'w'))
        objects = boxes.run([imgs[f] for f in fids], scene, rec, objects, cfg.boxes, device)
        objects = [{k: (v.cpu() if torch.is_tensor(v) else v) for k, v in o.items()} for o in objects]
        torch.save(objects, os.path.join(a.out, 'objects.bin'))
        json.dump(objects_summary(objects), open(os.path.join(a.out, 'objects.json'), 'w'), indent=1)
    else:
        objects = torch.load(os.path.join(a.out, 'objects.bin'), weights_only=False)
    if a.stop_after == 'objects':
        return

    page = os.path.join(a.out, 'viewer.html')
    if todo('viewer', page):
        name = os.path.basename(os.path.normpath(a.out))
        page2d = os.path.join(a.out, 'viewer_2d.html')
        n2d = write_page_2d(a.out, imgs, rec, objects, masks, page2d, name)
        if n2d is None:
            log.warning('viewer: no association.json (a run from before it existed): rerun with --redo objects viewer '
                        'for viewer_2d.html')
        else:
            log.info('viewer: %d masks -> %s', n2d, page2d)
        n = viewer.write_page(rec, objects, page, name, frames=imgs, out_dir=a.out, link2d=n2d is not None)
        log.info('viewer: %d objects -> %s', n, page)
    log.info('done in %.0f s: %s', time.time() - t0, a.out)


if __name__ == '__main__':
    main()
