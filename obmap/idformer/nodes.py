"""IDFormer node tokens: one scene's observations -> packed, budgeted batches of variable-length nodes.

Node of one observation (all channels = the backbone's concatenated features, e.g. Pi3X decoder-33 ++ DINOv2, 2048):
    [ r node-register slots | R image-register tokens of its frame | crop tokens ]
    - crop: token-grid cells around the mask, each with alpha (1 = cell covered by the mask, 0 = context) and its
      ABSOLUTE (row, col) in the frame (for 2D RoPE: crops of one frame stay mutually consistent). `region`:
        'box'  -- the mask's bounding box dilated by `margin` cells (full rectangle: object + surrounding context)
        'mask' -- the mask's cells dilated by `margin` cells (margin=0: the mask only); ~half the tokens of 'box'
      `max_crop_tokens` caps the crop's CELLS on the token grid (not pixels; node/image registers come on top). A crop
      whose (dilated) bounding box is larger is average-pooled (adaptive_avg_pool2d) to the largest grid under the cap
      with the same aspect ratio -- features of neighbouring cells are averaged, acceptable since only large objects
      are affected -- alpha = covered fraction > 0.5, position = pooled cell centre; 'mask' keeps pooled cells the
      dilated mask touches. Default 400 (~95th percentile of ScanNet box/margin-1 crops: ~5% of nodes pooled).
    - image registers: the frame's register tokens (Pi3X's 5 ++ DINOv2's CLS + 4), no position.
    - node registers: placeholders; the model fills them with its learnable tokens and reads the pair logits there.
Token kinds (type ids): CROP=0, IMAGE_REGISTER=1, NODE_REGISTER=2.

Batches (built by data.CategoryStream): one category chunk = one global-attention group, each with its own reference
camera; a batch may mix categories of several scenes. Each node carries its own image-register tokens.
"""




import math

import numpy as np


import torch


import torch.nn.functional as F




from .attention import PackedLayout


CROP, IMAGE_REGISTER, NODE_REGISTER = 0, 1, 2


def pooled_grid(ch, cw, cap):
    """Largest (th, tw) <= (ch, cw) with th * tw <= cap and about the crop's aspect ratio."""
    f = math.sqrt(cap / (ch * cw))
    th, tw = max(1, min(ch, math.floor(ch * f))), max(1, min(cw, math.floor(cw * f)))
    grown = True
    while grown:  # spend what flooring left of the budget, on the side further below its ratio
        grown = False
        for dh, dw in sorted([(1, 0), (0, 1)], key=lambda d: (th + d[0]) / ch + (tw + d[1]) / cw):
            if th + dh <= ch and tw + dw <= cw and (th + dh) * (tw + dw) <= cap:
                th, tw, grown = th + dh, tw + dw, True
                break
    return th, tw


def _adaptive_bins(n_in, n_out, n_max):
    """adaptive_avg_pool's bins along one axis, per crop: (k, n_max) start / end (exclusive) of output bin i
    (= floor(i * in / out), ceil((i + 1) * in / out)); bins i >= n_out are empty."""
    i = np.arange(n_max)[None]
    start = (i * n_in[:, None]) // n_out[:, None]
    end = -((-(i + 1) * n_in[:, None]) // n_out[:, None])
    valid = i < n_out[:, None]
    return np.where(valid, start, 0), np.where(valid, end, 0)



def mask_cells(mask_xys, h, w):
    """Flat indices (row * w + col) of the token cells a mask covers -- same rounding (half to even) and clamping as
    mask_xy_to_patch_idx. Cheap to keep instead of the full-resolution pixel list (run in the loader workers)."""
    xy = np.asarray(mask_xys, dtype=np.float32).reshape(-1, 2)
    xy = xy[np.isfinite(xy).all(axis=1)]
    x = np.clip(np.round(xy[:, 0] * w).astype(np.int64), 0, w - 1)
    y = np.clip(np.round(xy[:, 1] * h).astype(np.int64), 0, h - 1)
    cover = np.zeros(h * w, dtype=bool)  # O(N + h*w) instead of np.unique's sort; same sorted unique output
    cover[y * w + x] = True
    return np.flatnonzero(cover).astype(np.int32)


def scene_nodes(patch_tokens, register_tokens, data, margin=1, max_crop_tokens=400, region='box'):
    """One scene (dataloader dict + its backbone outputs) -> {category: [node, ...]} (categories with >= 2 nodes).
    patch_tokens (F, h, w, C) and register_tokens (F, R, C) or None, frames in data['frame_ids'] order.
    node: {'crop': (l, C), 'alpha': (l,), 'pos': (l, 2), 'img_reg': (R, C) its own frame's register tokens,
           'frame': int, 'obs_id': int, 'instance': int (-1 = unlabeled)}
    Same result as running crop_node per observation, vectorized over ALL the
    scene's observations: the cell work (cover, dilation, bounding box, selection) is one batched numpy pass, every
    crop that needs no pooling is gathered in ONE index_select, and a pooled crop (bounding box > max_crop_tokens) is
    one adaptive_avg_pool2d of its feature window whose alpha / position / kept cells are counted exactly on the CPU
    (no host sync; was crop_node per pooled observation)."""
    assert region in ('box', 'mask'), region
    Fr, h, w, C = patch_tokens.shape
    device = patch_tokens.device
    no_reg = patch_tokens.new_zeros(0, C)
    obs_all = [(category, obs) for category, obs_list in data['proposals2d_by_category'].items() for obs in obs_list]
    if not obs_all:
        return {}
    # 'cells' (flat token cells, precomputed) or the raw mask
    covered = [np.asarray(obs['cells'] if 'cells' in obs else mask_cells(obs['mask_xys'], h, w), dtype=np.int64)
               for _, obs in obs_all]
    n = len(obs_all)
    counts = np.array([len(c) for c in covered])
    cover = np.zeros((n, h * w), dtype=bool)
    cover[np.repeat(np.arange(n), counts), np.concatenate(covered)] = True
    cover = cover.reshape(n, h, w)
    keep = cover.copy()
    for dy in range(-margin, margin + 1):  # square dilation (= max_pool2d with kernel 2*margin+1)
        for dx in range(-margin, margin + 1):
            if dy or dx:
                keep[:, max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] |= \
                    cover[:, max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    valid = counts > 0
    ra, ca = keep.any(2), keep.any(1)                                         # (n, h), (n, w)
    r0, r1 = ra.argmax(1).astype(np.int64), (h - ra[:, ::-1].argmax(1)).astype(np.int64)
    c0, c1 = ca.argmax(1).astype(np.int64), (w - ca[:, ::-1].argmax(1)).astype(np.int64)
    ch, cw = r1 - r0, c1 - c0
    pooled = valid & (ch * cw > max_crop_tokens)
    direct = valid & ~pooled
    # direct crops: the bounding box ('box') or the dilated mask ('mask'), row-major, one gather
    if region == 'box':
        rr, cc = np.arange(h)[None, :, None], np.arange(w)[None, None, :]
        sel = (rr >= r0[:, None, None]) & (rr < r1[:, None, None]) & (cc >= c0[:, None, None]) & (cc < c1[:, None, None])
    else:
        sel = keep.copy()
    sel &= direct[:, None, None]
    o, r, c = np.nonzero(sel)                                                 # sorted by observation, then row-major
    lengths = np.bincount(o, minlength=n)
    img = np.array([obs['img_id0'] for _, obs in obs_all])
    direct_out = {}
    if len(o):
        idx = torch.from_numpy(img[o] * h * w + r * w + c).to(device)
        split = lengths[direct].tolist()
        gathered = torch.split(patch_tokens.reshape(-1, C).index_select(0, idx), split)
        alphas = torch.split(torch.from_numpy(cover[o, r, c].astype(np.int64)).to(device), split)
        poss = torch.split(torch.from_numpy(np.stack([r, c], 1).astype(np.float32)).to(device), split)
        direct_out = dict(zip(np.flatnonzero(direct).tolist(), zip(gathered, alphas, poss)))
    # pooled crops: (th, tw) grid of each; bins, kept cells, alpha (covered fraction > 0.5) and the cell-centre
    # positions counted on the CPU (exact: integer counts), features = adaptive_avg_pool2d of the window
    pooled_out = {}
    pi = np.flatnonzero(pooled)
    if len(pi):
        grids = np.array([pooled_grid(int(ch[k]), int(cw[k]), max_crop_tokens) for k in pi])
        th, tw = grids[:, 0], grids[:, 1]
        hs, he = _adaptive_bins(ch[pi], th, th.max())
        ws, we = _adaptive_bins(cw[pi], tw, tw.max())
        for j, k in enumerate(pi):
            a, b = int(th[j]), int(tw[j])
            win_cov = cover[k, r0[k]:r1[k], c0[k]:c1[k]].astype(np.int64)
            S = np.zeros((win_cov.shape[0] + 1, win_cov.shape[1] + 1), dtype=np.int64)  # integral image
            S[1:, 1:] = win_cov.cumsum(0).cumsum(1)
            y0, y1, x0, x1 = hs[j, :a, None], he[j, :a, None], ws[j, None, :b], we[j, None, :b]
            box_sum = lambda T: T[y1, x1] - T[y0, x1] - T[y1, x0] + T[y0, x0]          # (a, b) sums per bin
            cnt = (y1 - y0) * (x1 - x0)
            alpha = 2 * box_sum(S) > cnt                                               # covered fraction > 0.5
            if region == 'box':
                kept = np.ones((a, b), dtype=bool)
            else:
                Sk = np.zeros_like(S)
                Sk[1:, 1:] = keep[k, r0[k]:r1[k], c0[k]:c1[k]].astype(np.int64).cumsum(0).cumsum(1)
                kept = box_sum(Sk) > 0
            pos = np.stack(np.broadcast_arrays(r0[k] + (y0 + y1 - 1) / 2, c0[k] + (x0 + x1 - 1) / 2), -1)
            win = patch_tokens[int(img[k]), int(r0[k]):int(r1[k]), int(c0[k]):int(c1[k])]
            tok = F.adaptive_avg_pool2d(win.permute(2, 0, 1)[None], (a, b))[0].permute(1, 2, 0).reshape(-1, C)
            flat_keep = np.flatnonzero(kept.reshape(-1))
            if len(flat_keep) < a * b:
                tok = tok.index_select(0, torch.from_numpy(flat_keep).to(device))
            pooled_out[int(k)] = (tok, torch.from_numpy(alpha.reshape(-1)[flat_keep].astype(np.int64)).to(device),
                                  torch.from_numpy(pos.reshape(-1, 2)[flat_keep].astype(np.float32)).to(device))
    out = {}
    for k, (category, obs) in enumerate(obs_all):
        if not valid[k]:
            continue
        crop, alpha, pos = direct_out[k] if direct[k] else pooled_out[k]
        out.setdefault(category, []).append({
            'crop': crop, 'alpha': alpha, 'pos': pos,
            'img_reg': register_tokens[obs['img_id0']] if register_tokens is not None else no_reg,
            'frame': obs['img_id0'], 'obs_id': obs['obs_id_in_category'], 'instance': -1,   # GT identity: training only
            'cells_hr': obs.get('cells_hr')})
    return {c: n_ for c, n_ in out.items() if len(n_) >= 2}  # a category with one node has no pair to supervise


def node_length(node, r):
    """Tokens a node takes in a packed sequence: r node registers + its image registers + its crop."""
    return r + len(node['img_reg']) + len(node['crop'])


class PackedBatch:
    """Packed category chunks, possibly from several scenes. groups: [{'category', 'nodes', 'ref_w2c' (4, 4),
    'ref_scale' (), 'ref_frame'}], nodes in token order. features (T, C); type_id, alpha (T,) long; pos (T, 2)
    (NaN = no position); layout: node / group boundaries; register_index (N, r); ref_w2c (G, 4, 4), ref_scale (G,);
    is_ref (T,) long: 1 = token of a node from its group's reference frame; instances (N,).
    pair_feats: per group its (n, n, visibility.PAIR_DIM) cross-view visibility features, or None (groups without
    'pair_feats': visibility disabled)."""

    def __init__(self, groups, r):
        # Token layout per node: r node registers | R image registers | l crop tokens. Built as numpy index arrays and
        # filled with one concatenation + indexed write per tensor (was 3 small GPU tensors per node).
        nodes = [node for g in groups for node in g['nodes']]
        device = nodes[0]['crop'].device
        R = np.array([len(n['img_reg']) for n in nodes], dtype=np.int64)
        l = np.array([len(n['crop']) for n in nodes], dtype=np.int64)
        lengths = r + R + l
        types = np.repeat(np.tile(np.array([NODE_REGISTER, IMAGE_REGISTER, CROP], dtype=np.int64), len(nodes)),
                          np.stack([np.full(len(nodes), r, dtype=np.int64), R, l], 1).reshape(-1))
        starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
        content_idx = torch.from_numpy(np.flatnonzero(types != NODE_REGISTER)).to(device)
        crop_idx = torch.from_numpy(np.flatnonzero(types == CROP)).to(device)
        content = torch.cat([x for n in nodes for x in (n['img_reg'], n['crop'])])
        self.features = torch.zeros(int(lengths.sum()), content.shape[-1], device=device,
                                    dtype=torch.promote_types(content.dtype, torch.float32))
        self.features[content_idx] = content.to(self.features.dtype)
        crop_alpha = torch.cat([n['alpha'] for n in nodes])
        self.alpha = torch.zeros(len(types), dtype=torch.promote_types(crop_alpha.dtype, torch.long), device=device)
        self.alpha[crop_idx] = crop_alpha.to(self.alpha.dtype)
        crop_pos = torch.cat([n['pos'] for n in nodes])
        self.pos = torch.full((len(types), 2), float('nan'), device=device,
                              dtype=torch.promote_types(crop_pos.dtype, torch.float32))
        self.pos[crop_idx] = crop_pos.to(self.pos.dtype)
        self.type_id = torch.from_numpy(types).to(device)
        self.register_index = torch.from_numpy(starts[:, None] + np.arange(r, dtype=np.int64)[None]).to(device)
        node_group = np.repeat(np.arange(len(groups), dtype=np.int64), [len(g['nodes']) for g in groups])
        node_lengths = torch.from_numpy(lengths).to(device)
        self.layout = PackedLayout(node_lengths, torch.from_numpy(node_group).to(device))
        is_ref = np.array([int(n['frame'] == g['ref_frame']) for g in groups for n in g['nodes']], dtype=np.int64)
        self.is_ref = torch.from_numpy(np.repeat(is_ref, lengths)).to(device)
        self.ref_w2c = torch.stack([g['ref_w2c'] for g in groups])
        self.ref_scale = torch.stack([g['ref_scale'] for g in groups])
        self.groups = groups
        self.group_sizes = [len(g['nodes']) for g in groups]
        self.instances = torch.from_numpy(np.array([n['instance'] for n in nodes], dtype=np.int64)).to(device)
        self.pair_feats = [g.get('pair_feats') for g in groups]
