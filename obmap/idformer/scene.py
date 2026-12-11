"""IDFormer's view of one scene: resized images, the half-res point map, and every 2D observation with its covered token
cells (inference only: no ground truth, no training-time sampling).

build_scene() -> {
  'images'      (F, H, W, 3) float in [0,1], longest side 518 (OpenCV bilinear),
  'frame_ids'   [F] frame ids,
  'token_grid'  (h, w) DINOv2 / Pi3X token grid (14-px patches, width 518),
  'geometry'    {'points' (F, 7h, 7w, 3) fp16, 'conf' (F, 7h, 7w) fp16, 'c2w' (F,4,4), 'K_norm' (F,3,3)},
  'proposals2d_by_category' {label: [obs]}, obs = {label, 2dbox, obs_id_in_category, img_id0, mask_xys, mask_score,
                                                    cells (token cells), cells_hr (half-res point-map cells), full_id},
  'all_obs_by_frame' {frame: [obs]} every observation incl. the small ones, numbered by full_id (BoxerNet's input)}
Observations on invalid frames (BA camera unreliable) and observations whose mask covers fewer than min_mask_pixels pixels
of the 518-wide image are left out; obs_id_in_category runs 0..n-1 per label over the kept ones.
"""
import cv2
import torch

from .nodes import mask_cells

POINT_PATCH = 7          # half-res point-map pixels per token cell side (196x259 / 7 = 28x37)
GEO_CHANNELS = POINT_PATCH * POINT_PATCH * 4  # 49 points x [x, y, z, conf]
PATCH, WIDTH = 14, 518


def token_grid(H, W):
    if W == WIDTH and H % PATCH == 0:
        return H // PATCH, W // PATCH
    Ht = max(PATCH, round(WIDTH * H / W / PATCH) * PATCH)
    return Ht // PATCH, WIDTH // PATCH


def _box_from_mask(xy):
    """Tight [xmin, ymin, xmax, ymax] of a mask's normalised points, None if empty."""
    if xy is None or len(xy) == 0:
        return None
    return [xy[:, 0].min().item(), xy[:, 1].min().item(), xy[:, 0].max().item(), xy[:, 1].max().item()]


def build_scene(frames, frame_ids, masks, halfres, frame_valid, min_mask_pixels):
    """frames: RGB uint8 arrays of the frames in frame_ids; masks: the proposal stage's {frame: [obs]};
    halfres: {'points', 'conf', 'c2w', 'K_norm'} of the recon (write_halfres's content, rows in frame_ids order);
    frame_valid: (F,) bool."""
    invalid = {f for f, ok in zip(frame_ids, frame_valid) if not ok}
    # 1. observations: one per mask, on the valid frames, the box = the mask's tight box (the detector's if empty)
    by_frame = {}
    for f, objs in masks.items():
        f = int(f)
        if not objs or f not in frame_ids or f in invalid:
            continue
        by_frame[f] = []
        for j, o in enumerate(objs):
            xy = o['sam3_masks'] if o['sam3_masks'] is not None else torch.empty((0, 2), dtype=torch.float32)
            by_frame[f].append({'label': o['label'], 'obs_id_in_category': o['obs_id_in_category'], 'mask_idx': j,
                                'img_id0': frame_ids.index(f), 'mask_xys': xy, 'mask_score': o.get('sam3_scores', 0.0),
                                '2dbox': _box_from_mask(xy) or o['2dbox']})
    # 2. images and the token grid
    h0, w0 = frames[0].shape[:2]
    new_h, new_w = (518, int(518 * w0 / h0)) if h0 > w0 else (int(518 * h0 / w0), 518)
    images = torch.stack([torch.from_numpy(cv2.resize(fr, (new_w, new_h), interpolation=cv2.INTER_LINEAR).astype('float32') / 255.)
                          for fr in frames], 0)
    h, w = token_grid(*images.shape[1:3])
    # every observation numbered 0..n-1 per label (frame order): BoxerNet sees all of them ('full_id')
    per_label = {}
    for objs in by_frame.values():
        for o in objs:
            per_label.setdefault(o['label'], []).append(o)
    for obs_list in per_label.values():
        for k, o in enumerate(sorted(obs_list, key=lambda o: o['obs_id_in_category'])):
            o['full_id'] = k
    # 3. small masks out (min_mask_pixels on the 518-wide grid), then obs ids renumbered 0..n-1 per label (frame order)
    by_category = {}
    for f in sorted(by_frame):
        for o in sorted(by_frame[f], key=lambda o: o['obs_id_in_category']):
            if min_mask_pixels and len(mask_cells(o['mask_xys'], h * PATCH, w * PATCH)) < min_mask_pixels:
                continue
            by_category.setdefault(o['label'], []).append(o)
    for label, obs_list in by_category.items():
        obs_list.sort(key=lambda o: o['obs_id_in_category'])
        for k, o in enumerate(obs_list):
            o['obs_id_in_category'] = k
            o['cells_hr'] = mask_cells(o['mask_xys'], h * POINT_PATCH, w * POINT_PATCH)
            o['cells'] = mask_cells(o['mask_xys'], h, w)
    geometry = {'points': torch.as_tensor(halfres['points']), 'conf': torch.as_tensor(halfres['conf']),
                'c2w': torch.as_tensor(halfres['c2w']).float(), 'K_norm': torch.as_tensor(halfres['K_norm']).float()}
    return {'images': images, 'frame_ids': list(frame_ids), 'token_grid': (h, w), 'geometry': geometry,
            'proposals2d_by_category': by_category, 'all_obs_by_frame': by_frame}


def point_cells(points, conf, grid):
    """points (F, Hg, Wg, 3), conf (F, Hg, Wg) -> (F, h, w, 49 * 4) per token cell, cell-major [49 x (x, y, z, conf)]."""
    F_, Hg, Wg, _ = points.shape
    h, w = grid
    assert (Hg, Wg) == (h * POINT_PATCH, w * POINT_PATCH), f"point map {Hg}x{Wg} != token grid {h}x{w} x {POINT_PATCH}"
    g = torch.cat([points.float(), conf.float()[..., None]], dim=-1)                 # (F, Hg, Wg, 4)
    g = g.view(F_, h, POINT_PATCH, w, POINT_PATCH, 4).permute(0, 1, 3, 2, 4, 5)      # (F, h, w, 7, 7, 4)
    return g.reshape(F_, h, w, GEO_CHANNELS)


def median_depth(points, conf, c2w, conf_min):
    """Each frame's median depth of its own valid points, in its own camera: (F,)."""
    w2c = torch.linalg.inv(c2w.float())
    z = torch.einsum('fij,fhwj->fhwi', w2c[:, :3, :3], points.float())[..., 2] + w2c[:, None, None, 2, 3]
    ok = (conf.float() >= conf_min) & torch.isfinite(points.float()).all(-1) & (z > 0)
    z = torch.where(ok, z, torch.full_like(z, float('nan')))
    return torch.nan_to_num(torch.nanmedian(z.flatten(1), dim=1).values, nan=1.0).clamp(min=1e-3)


def reference_frame(nodes, ref, w2c, depth, node_cfg, conf_min, max_points=65536, seed=None):
    """A category chunk's coordinate frame for XYZTokens (p = (R x + t) / s) -> (ref_w2c (4, 4), ref_scale ()).
    Rotation R: always the reference camera's (ref = a frame of the chunk; random in training = rotation augmentation).
    node_cfg.xyz_origin: 'camera' -- the reference camera centre (t of its w2c)
                         'centroid' -- the median of the chunk's mask-cell points (t = -R c)
    node_cfg.xyz_scale:  'depth' -- the reference frame's median depth;  'spread' -- the median distance of the chunk's
                         mask-cell points to their median;  'fixed' -- node_cfg.xyz_scale_value (1 = reconstruction units)
    Defaults camera / depth = the original behaviour. Centroid and spread use the nodes' own crop points (the
    GEO_CHANNELS at the end of each crop token, mask cells only, conf >= conf_min).
    seed: the subsample of > max_points points for the medians is drawn with this seed (evaluation: reproducible edge
    costs); None = the global RNG (training)."""
    origin, scale = node_cfg.get('xyz_origin', 'camera'), node_cfg.get('xyz_scale', 'depth')
    assert origin in ('camera', 'centroid') and scale in ('depth', 'spread', 'fixed'), (origin, scale)
    T = w2c[ref].clone()
    s = depth[ref]
    if origin == 'camera' and scale != 'spread':
        return T, (s if scale == 'depth' else s.new_tensor(float(node_cfg.get('xyz_scale_value', 1.0))))
    # mask cells of all nodes, in node order: one boolean index for the chunk (was one per node, each a host sync)
    alpha = torch.cat([n['alpha'] for n in nodes])
    g = torch.cat([n['crop'][:, -GEO_CHANNELS:] for n in nodes])[alpha == 1].float().view(-1, 4)
    pts = g[:, :3][(g[:, 3] >= conf_min) & torch.isfinite(g[:, :3]).all(-1)]
    if len(pts) > max_points:  # the medians do not need every point
        gen = torch.Generator(device=pts.device).manual_seed(seed) if seed is not None else None
        pts = pts[torch.randperm(len(pts), device=pts.device, generator=gen)[:max_points]]
    c = pts.median(dim=0).values if len(pts) else torch.zeros(3, device=T.device)
    if origin == 'centroid':
        T[:3, 3] = -T[:3, :3].float() @ c
    if scale == 'spread':
        s = ((pts - c).norm(dim=-1).median() if len(pts) else s.new_tensor(1.0)).clamp(min=1e-3)
    elif scale == 'fixed':
        s = s.new_tensor(float(node_cfg.get('xyz_scale_value', 1.0)))
    return T, s
