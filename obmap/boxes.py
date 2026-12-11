"""Stage 4: one 3D bounding box per object.

    BoxerNet: a monocular 3D box for every 2D observation (its frame, its camera, its point map)
    -> per object: its observations' BoxerNet boxes fused (fuse_cluster: consensus of the members, then checked against
       the object's own lifted points; rejected when it lies off them)
    -> an object left without a box gets the 7-DoF box fitted to its points ("w/o drop": every object has a box)

Dropped: BoxerNet's own clustering / fusion (Boxer the baseline), per-frame visualisation videos.

A box = {'centroid' (3,), 'axes' (3, 3) rows = box axes, 'extents' (3,), 'confidence'}, in the reconstruction's frame.
"""
import logging

import cv2
import numpy as np
import torch
from omegaconf import OmegaConf

from .association import lift_points
from .box_fusion import _fit_from_points, cfg_from, fuse_cluster

logger = logging.getLogger(__name__)


def boxernet_per_frame(frames, obs_by_frame, recon, ckpt):
    """BoxerNet on every frame with observations. frames: RGB uint8 per frame row; obs_by_frame: {frame row: [obs]}
    (obs: label, 2dbox [x0,y0,x1,y1] normalised, full_id). -> (ObbTW boxes (n,), [(label, full_id)] per box)."""
    from boxer.utils.tw.camera import CameraTW
    from boxer.utils.tw.pose import PoseTW
    from boxernet.boxernet import BoxerNet
    net = BoxerNet.load_from_checkpoint(ckpt)
    cams = recon['cameras']
    H0, W0, hw = cams['H'], cams['W'], net.hw
    points = torch.nn.functional.interpolate(recon['points'].permute(0, 3, 1, 2), size=(hw, hw), mode='nearest').permute(0, 2, 3, 1)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    raw, keys = [], []
    for i in sorted(obs_by_frame):
        boxes = obs_by_frame[i]
        if not boxes:
            continue
        img = torch.from_numpy(cv2.resize(frames[i], (hw, hw)))[None].permute(0, 3, 1, 2) / 255.0
        K = cams['intrinsics'][i]
        params = torch.tensor([K[0, 0] * hw / W0, K[1, 1] * hw / H0, hw / 2, hw / 2], dtype=torch.float32)
        datum = {'img0': img, 'cam0': CameraTW.from_surreal(width=hw, height=hw, type_str='Pinhole', params=params),
                 'T_world_rig0': PoseTW.from_Rt(R=cams['c2w'][i][:3, :3], t=cams['c2w'][i][:3, 3]),
                 'sdp_w': points[i].reshape(-1, 3), 'rotated0': torch.tensor(False).reshape(1), 'frame_idx': i,
                 # BoxerNet's 2D box order is [xmin, xmax, ymin, ymax] in pixels of the hw x hw input
                 'bb2d': torch.tensor([[b['2dbox'][0] * hw, b['2dbox'][2] * hw, b['2dbox'][1] * hw, b['2dbox'][3] * hw]
                                       for b in boxes], dtype=torch.float32),
                 'obs_id_in_category': [b['full_id'] for b in boxes], 'label': [b['label'] for b in boxes]}
        with torch.autocast(device_type='cuda', dtype=dtype):
            out = net.forward(datum)
        raw.append(out['obbs_pr_w'].cpu()[0])
        keys += [(b['label'], b['full_id']) for b in boxes]
    del net
    torch.cuda.empty_cache()
    return (torch.cat(raw, 0) if raw else None), keys


def _as_box(b, confidence):
    return {**{k: np.asarray(b[k].cpu() if torch.is_tensor(b[k]) else b[k], np.float64) for k in ('centroid', 'axes', 'extents')},
            'confidence': float(confidence)}


def run(frames, scene, recon, objects, cfg, device):
    """Stage 4: adds 'bbox3d' (and 'box_info') to every object it can box. Object order unchanged."""
    obs_by_frame = {f_row: objs for f_row, objs in
                    ((scene['frame_ids'].index(f), objs) for f, objs in scene['all_obs_by_frame'].items())}
    all_obbs, keys = boxernet_per_frame(frames, obs_by_frame, recon, cfg.boxernet_ckpt)
    row_of = {k: r for r, k in enumerate(keys)}
    fuse_cfg = cfg_from(OmegaConf.create(OmegaConf.to_container(cfg.fuse, resolve=True)))
    fit_cfg = cfg_from(None)   # the point fit's defaults (as the refit of the paper results)
    dev = torch.device(device)
    n_fused = n_fit = 0
    for o in objects:
        full_ids = [scene['proposals2d_by_category'][o['label']][i]['full_id'] for i in o['obs_ids']]
        rows = [row_of[(o['label'], j)] for j in full_ids if (o['label'], j) in row_of]
        pts = lift_points(recon, o['mask_xyi'], cfg.lift) if o.get('mask_xyi') is not None else None
        info = {'n_boxer': len(rows)}
        box = None
        if rows and all_obbs is not None:
            box, finfo = fuse_cluster(all_obbs[rows], fuse_cfg, points=pts.to(dev) if pts is not None else None)
            info.update({k: v for k, v in finfo.items() if isinstance(v, (int, float, str, bool)) or v is None})
        else:
            info['rejected'] = 'no_boxer_box'
        if box is not None:
            o['bbox3d'] = _as_box(box, info.get('confidence', 1.0))
            n_fused += 1
        elif pts is not None and len(pts):   # w/o drop: the box fitted to the object's own points
            fit = _fit_from_points(pts.cpu(), fit_cfg)
            if fit is not None:
                o['bbox3d'] = _as_box(fit, info.get('confidence', 0.0))
                info['refit_points'] = info.get('rejected', 'none')
                n_fit += 1
        o['box_info'] = info
    logger.info('boxes: %d fused from BoxerNet, %d fitted to points, %d without a box', n_fused, n_fit,
                len(objects) - n_fused - n_fit)
    return objects
