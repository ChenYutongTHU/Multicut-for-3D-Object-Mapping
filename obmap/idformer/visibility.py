"""Cross-view visibility pair features for a category chunk. No learning, Pi3X geometry only (the model's own input).

Direction A -> B: up to n_points of A's mask points (half-res Pi3X point map, conf >= conf_min, mask eroded by `erode`
px) projected into B's frame (Pi3X c2w / K_norm). A point is
    in frustum -- in front of B's camera and inside its image;
    visible    -- also |z - depth_B| < max(tol_abs, tol * z) (tol_abs None = tol), depth_B = B's own Pi3X points' z (a point behind B's surface
                  is occluded, one in front of it contradicts B's depth: neither counts);
    in mask    -- visible and inside B's mask (dilated by `dilate` px)                  -> "same" evidence;
    other      -- visible, not in B's mask, inside ANOTHER mask of the category in B's frame (all the category's
                  observations, not only the chunk's)                                 -> "different" evidence;
    background -- the remaining visible points.
Per direction (FEATS_PER_DIR): [frustum share (of A's points), visible share (of those in frustum), in-mask, other,
background (shares of the visible ones; 0 unless checkable), confidence log1p(#visible) / log1p(n_points),
checkable (#visible >= min_vis)]. Pair features (a, b) = [A -> B, B -> A] (PAIR_DIM). Not checkable = no evidence:
shares 0, flag 0 (the model learns what that means; nothing forces a split). A pair of one frame: A projects onto its
own pixels, so in-mask = the masks' overlap (a duplicate mask of one instance -> same, disjoint masks -> different).
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

FEATS_PER_DIR = 7
PAIR_DIM = 2 * FEATS_PER_DIR
# tol_abs (None = tol) / near: the absolute depth-test floor and near plane, in reconstruction units; 0 / 0 makes the test
# scale-free, for non-metric geometry (VGGT-Omega, Oct 31).
# other_scope: 'category' -- the 'other' masks are ALL of the category's observations (the recipe);
# 'pair' -- only the two nodes of the pair itself (no third observation enters a pair's features: for a cross-frame pair
# 'other' is then 0, for a same-frame pair it is A's own mask in that frame) = pair_features([a, b], [a, b]) per pair.
DEFAULTS = dict(enable=False, n_points=400, tol=0.05, tol_abs=None, near=0.05, min_vis=20, erode=1, dilate=2, block=32,
                other_scope='category')


def config(node_cfg):
    """nodes.visibility merged over DEFAULTS (absent = disabled: older configs / checkpoints)."""
    return dict(DEFAULTS, **(node_cfg.get('visibility') or {}))


@torch.no_grad()
def scene_context(points, conf, c2w, K_norm, conf_min):
    """One scene's half-res Pi3X geometry on the GPU: points (F, Hg, Wg, 3) world, conf (F, Hg, Wg), c2w (F, 4, 4),
    K_norm (F, 3, 3) (intrinsics / image size) -> what pair_features needs, incl. each frame's own depth map."""
    F_, Hg, Wg, _ = points.shape
    pts = points.float()
    w2c = torch.linalg.inv(c2w.float())
    ok = (conf.float() >= conf_min) & torch.isfinite(pts).all(-1)
    cam = torch.einsum('fij,fhwj->fhwi', w2c[:, :3, :3], torch.nan_to_num(pts)) + w2c[:, None, None, :3, 3]
    depth = torch.where(ok & (cam[..., 2] > 0), cam[..., 2], torch.zeros_like(cam[..., 2]))
    K = K_norm.float().to(pts.device).clone()
    K[:, 0] *= Wg
    K[:, 1] *= Hg
    return {'points': pts.reshape(F_, Hg * Wg, 3), 'ok': ok.reshape(F_, Hg * Wg), 'depth': depth.reshape(-1),
            'w2c': w2c, 'K': K, 'Hg': Hg, 'Wg': Wg, 'F': F_}


def _masks(nodes, ctx, device):
    """(n, Hg * Wg) bool masks of the nodes' half-res cells."""
    HW = ctx['Hg'] * ctx['Wg']
    m = torch.zeros(len(nodes), HW, dtype=torch.bool, device=device)
    cells = [np.asarray(n['cells_hr'], dtype=np.int64).reshape(-1) for n in nodes]
    flat = np.repeat(np.arange(len(nodes), dtype=np.int64) * HW, [len(c) for c in cells]) + np.concatenate(cells)
    m.view(-1)[torch.from_numpy(flat).to(device)] = True  # one host -> device copy (was one tensor per node)
    return m


def _morph(m, ctx, px, dilate):
    if px <= 0:
        return m
    x = m.view(-1, 1, ctx['Hg'], ctx['Wg']).float()
    k = 2 * px + 1
    out = F.max_pool2d(x, k, 1, px) if dilate else -F.max_pool2d(-x, k, 1, px)
    return out.view(m.shape) > 0.5


@torch.no_grad()
def category_union(all_nodes, ctx, vcfg):
    """(F, Hg * Wg) bool: per frame, the union of the category's (dilated) masks -- the 'other' evidence of
    pair_features. Depends only on the scene and category: compute once per scene load, not per chunk."""
    device = ctx['points'].device
    allm = _morph(_masks(all_nodes, ctx, device), ctx, int(vcfg['dilate']), dilate=True)
    union = torch.zeros(ctx['F'], ctx['Hg'] * ctx['Wg'], device=device)
    frames = torch.from_numpy(np.array([nd['frame'] for nd in all_nodes], dtype=np.int64)).to(device)
    return union.index_add_(0, frames, allm.float()) > 0


@torch.no_grad()
def pair_features(nodes, all_nodes, ctx, vcfg, union=None):
    """nodes: one chunk's nodes (each with 'frame' and 'cells_hr'); all_nodes: every node of the category in the scene
    (for the 'other' masks; or union = category_union(all_nodes, ...) precomputed). -> (n, n, PAIR_DIM) float32,
    row a / column b = [a -> b, b -> a]."""
    device = ctx['points'].device
    n, P, HW, Wg, Hg = len(nodes), int(vcfg['n_points']), ctx['Hg'] * ctx['Wg'], ctx['Wg'], ctx['Hg']
    frame = torch.from_numpy(np.array([nd['frame'] for nd in nodes], dtype=np.int64)).to(device)
    own = _masks(nodes, ctx, device)
    # A's sample points: P evenly spaced among its eroded mask's valid points (deterministic)
    src = _morph(own, ctx, int(vcfg['erode']), dilate=False)
    src = torch.where(src.any(1, keepdim=True), src, own) & ctx['ok'][frame]
    rank = torch.cumsum(src.long(), 1)
    count = rank[:, -1]
    k = torch.arange(P, device=device)
    target = torch.floor((k[None] + 0.5) * count[:, None].float() / P).long() + 1          # (n, P) ranks to take
    pos = torch.searchsorted(rank, target.contiguous()).clamp(max=HW - 1)
    pvalid = (count[:, None] > 0) & (k[None] < count[:, None])                              # duplicates if count < P
    pts = ctx['points'][frame[:, None], pos]                                                # (n, P, 3)
    # B's masks (dilated) and the category's union per frame (all its observations, dilated)
    dil = _morph(own, ctx, int(vcfg['dilate']), dilate=True)
    scope = vcfg.get('other_scope', 'category')
    assert scope in ('category', 'pair'), scope
    if union is None and scope == 'category':
        union = category_union(all_nodes, ctx, vcfg)
    w2c, K, tol = ctx['w2c'][frame], ctx['K'][frame], float(vcfg['tol'])
    tol_abs = tol if vcfg.get('tol_abs') is None else float(vcfg['tol_abs'])
    D = torch.zeros(n, n, FEATS_PER_DIR, device=device)
    n_pts = pvalid.sum(1).clamp(min=1).float()
    for a0 in range(0, n, int(vcfg['block'])):                                              # A blocks: bounded memory
        a1 = min(n, a0 + int(vcfg['block']))
        q = torch.einsum('bij,apj->abpi', w2c[:, :3, :3], pts[a0:a1]) + w2c[None, :, None, :3, 3]   # (na, n, P, 3)
        z = q[..., 2]
        front = z > float(vcfg.get('near', 0.05))
        uvw = torch.einsum('bij,abpj->abpi', K, q)
        zs = uvw[..., 2].clamp(min=1e-6)
        u, v = torch.floor(uvw[..., 0] / zs).long(), torch.floor(uvw[..., 1] / zs).long()
        inside = front & (u >= 0) & (u < Wg) & (v >= 0) & (v < Hg) & pvalid[a0:a1, None]
        flat = (v.clamp(0, Hg - 1) * Wg + u.clamp(0, Wg - 1))
        fb = frame[None, :, None]
        d = ctx['depth'][fb * HW + flat]
        vis = inside & (d > 0) & ((z - d).abs() < torch.clamp(tol * z, min=tol_abs))
        inm = vis & dil.view(-1)[torch.arange(n, device=device)[None, :, None] * HW + flat]
        if scope == 'category':
            oth = vis & ~inm & union.view(-1)[fb * HW + flat]
        else:  # union of the pair {A, B} in B's frame = B's mask (+ A's if same frame): 'other' = A's mask there
            same = (frame[a0:a1, None] == frame[None, :])[..., None]                               # (na, n, 1)
            in_a = dil.view(-1)[torch.arange(a0, a1, device=device)[:, None, None] * HW + flat]
            oth = vis & ~inm & same & in_a
        n_in, n_vis = inside.sum(-1).float(), vis.sum(-1).float()
        chk = n_vis >= float(vcfg['min_vis'])
        sv = n_vis.clamp(min=1)
        f_in, f_ot = inm.sum(-1) / sv, oth.sum(-1) / sv
        cf = chk.float()
        D[a0:a1] = torch.stack([n_in / n_pts[a0:a1, None], n_vis / n_in.clamp(min=1), f_in * cf, f_ot * cf,
                                (1 - f_in - f_ot) * cf, torch.log1p(n_vis) / math.log1p(P), cf], -1)
    return torch.cat([D, D.transpose(0, 1)], -1)
