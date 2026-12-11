"""Stage 3: 2D observations -> 3D objects.

    IDFormer affinities (idformer/affinity.py) -> minimum-cost multicut per category (RAMA, primal-dual, cycles <= 4)
    -> clusters with >= min_nV observations become objects -> each object's masks, pooled over its views, are
    lifted onto the reconstruction -> Pi3X point vote: a pixel is dropped when the other views of the same object
    see its 3D point outside the object's mask there

An object = {'label', 'mask_xyi' (M, 3) int32 (x, y, frame row) mask pixels on the reconstruction grid, 'n_obs'}.
"""
import logging
import multiprocessing as mp
import os
import resource
import signal

import numpy as np
import torch

from .masks import deduplicate_masks_list

logger = logging.getLogger(__name__)


# ============================================================================================================ multicut
def _rama_worker(conn):
    """rama_cuda in its own process: its dual solver can abort the process on very dense graphs (int32 overflow in
    the cycle search), which must not take the pipeline down. Mode 'PD+@4' = PD+ with conflicted cycles capped at 4."""
    for sig in (signal.SIGABRT, signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGTERM):
        signal.signal(sig, signal.SIG_DFL)
    resource.setrlimit(resource.RLIMIT_CORE, (0, resource.getrlimit(resource.RLIMIT_CORE)[1]))   # no core dumps
    import rama_py
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg is None:
            return
        edges, mode = msg
        try:
            base, _, cap = mode.partition('@')
            opts = rama_py.multicut_solver_options(base)
            if cap:
                opts.max_cycle_length_lb = min(opts.max_cycle_length_lb, int(cap))
                opts.max_cycle_length_primal = min(opts.max_cycle_length_primal, int(cap))
            opts.verbose = False
            labels, _, _, _ = rama_py.rama_cuda(*edges, opts)
            conn.send(('ok', list(labels)))
        except Exception as e:
            conn.send(('error', f'{type(e).__name__}: {e}'))


class Multicut:
    """A persistent RAMA worker (restarted after a crash), pinned to this process's GPU."""

    def __init__(self):
        self.proc = self.conn = None

    def _start(self):
        # the spawned worker opens its CUDA context on the default device: expose only this process's GPU to it
        dev = torch.cuda.current_device()
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        env_before = visible
        os.environ['CUDA_VISIBLE_DEVICES'] = visible.split(',')[dev] if visible else str(dev)
        ctx = mp.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_rama_worker, args=(child,), daemon=True)
        self.proc.start()
        if env_before is None:
            os.environ.pop('CUDA_VISIBLE_DEVICES')
        else:
            os.environ['CUDA_VISIBLE_DEVICES'] = env_before

    def _solve(self, edges, mode):
        if self.proc is None or not self.proc.is_alive():
            self._start()
        try:
            self.conn.send((edges, mode))
            status, payload = self.conn.recv()
        except (EOFError, OSError, BrokenPipeError):
            self.proc = None
            return None
        return payload if status == 'ok' else None

    def partition(self, C, empty_ids, mode='PD+', max_cycle_length=4):
        """C: (n, n) edge costs (> 0 attract); empty_ids: observations in no cluster. -> P (n_clusters, n) 0/1, or None."""
        valid = torch.ones(C.shape[0], dtype=torch.bool)
        if len(empty_ids):
            valid[torch.tensor(sorted(empty_ids), dtype=torch.long)] = False
        n = int(valid.sum())
        if n == 0:
            return None
        if n == 1:
            P_valid = torch.ones((1, 1), dtype=torch.int64)
        else:
            Cv = C[valid][:, valid]
            iu = torch.triu_indices(n, n, offset=1)
            edges = (iu[0].int().tolist(), iu[1].int().tolist(), Cv[iu[0], iu[1]].float().tolist())
            labels = None
            for cap, m in ((max_cycle_length, mode), (min(max_cycle_length, 3), mode), (None, 'P')):   # safer on a crash
                labels = self._solve(edges, f'{m}@{cap}' if cap else m)
                if labels is not None:
                    break
                logger.warning('RAMA %s@%s failed on a %d-node graph; trying a safer setting', m, cap, n)
            labels = torch.tensor(labels, dtype=torch.int64)
            P_valid = torch.zeros((labels.max().item() + 1, n), dtype=torch.int64)
            P_valid[labels, torch.arange(n)] = 1
        P = torch.zeros((P_valid.shape[0], C.shape[0]), dtype=P_valid.dtype)
        P[:, valid] = P_valid
        return P

    def close(self):
        if self.proc is not None and self.proc.is_alive():
            self.conn.send(None)
            self.proc.join(timeout=10)


# ============================================================================================================= objects
def cluster_objects(scene, P_by_category, recon_hw, min_nV, device):
    """Clusters -> objects: every cluster with >= min_nV observations; its masks (rescaled to the reconstruction grid,
    each observation's pixels deduplicated) pooled over its views as (x, y, frame row)."""
    H, W = recon_hw
    objects = []
    for category, P in P_by_category.items():
        obs_list = scene['proposals2d_by_category'][category]
        mask_xy = deduplicate_masks_list([torch.as_tensor(o['mask_xys'], dtype=torch.float32, device=device) for o in obs_list],
                                         H, W, device)
        for row in P:
            ids = torch.where(row)[0].tolist()
            if len(ids) < min_nV:
                continue
            mask = torch.cat([torch.cat([mask_xy[i] for i in ids]).int(),
                              torch.cat([torch.full((len(mask_xy[i]),), obs_list[i]['img_id0'], dtype=torch.int32,
                                                    device=device) for i in ids]).unsqueeze(1)], dim=1)
            objects.append({'label': category, 'mask_xyi': mask, 'n_obs': len(ids), 'obs_ids': ids})
    return objects


def lift_points(recon, mask_xyi, prefilter):
    """An object's mask pixels -> its confident 3D points: conf >= max(min_conf_value, the min_conf_quantile quantile),
    relaxed to keep at least at_least_percentage of the pixels. -> (N, 3) tensor, or None."""
    if mask_xyi is None or len(mask_xyi) == 0:
        return None
    idx = mask_xyi.cpu().long()
    pts = recon['points'][idx[:, 2], idx[:, 1], idx[:, 0]]
    conf = recon['points_conf'][idx[:, 2], idx[:, 1], idx[:, 0]]
    q = lambda x, p: torch.quantile(x, p) if x.numel() <= 16_000_000 else torch.tensor(float(np.quantile(x.float().numpy(), float(p))))
    thr = max(prefilter.min_conf_value, q(conf, prefilter.min_conf_quantile))
    keep = conf >= thr
    if keep.sum() < prefilter.at_least_percentage * len(conf):
        keep = conf >= q(conf, 1 - prefilter.at_least_percentage)
    return pts[keep]


def pi3x_vote(rec, objs, device, support=0.5, min_vis=1, depth_rel=0.03, depth_abs=0.05, conf_min=1.05, max_vote_views=64,
              chunk=2_000_000):
    """Per-pixel multi-view vote (no pixel is ever added). A mask pixel with a reliable point (conf >= conf_min) is
    projected into the object's other views (<= max_vote_views, evenly spread); a view votes if the point is visible
    there (in the image, |z - depth| < max(depth_abs, depth_rel z), conf there >= conf_min), 'in' when it lands inside
    the object's mask in that view. Kept if in >= support x votes; pixels with < min_vis votes keep."""
    t_ = lambda x: x.to(device) if torch.is_tensor(x) else torch.as_tensor(np.asarray(x), device=device)
    pts, conf = t_(rec['points']).float(), t_(rec['points_conf']).float()
    S, H, W, _ = pts.shape
    w2c, K = t_(rec['cameras']['w2c']).float(), t_(rec['cameras']['intrinsics']).float()
    depth = torch.einsum('sij,shwj->shwi', w2c[:, :3, :3], pts)[..., 2] + w2c[:, None, None, 2, 3]
    out = []
    for o in objs:
        m = o.get('mask_xyi')
        if m is None or len(m) == 0:
            out.append(o)
            continue
        xyi = t_(m).long()
        views = torch.unique(xyi[:, 2])
        N = len(xyi)
        if len(views) < 2:   # nothing to vote against
            out.append(o)
            continue
        masks = torch.zeros(S, H, W, dtype=torch.bool, device=device)
        masks[xyi[:, 2], xyi[:, 1], xyi[:, 0]] = True
        vv = views if len(views) <= max_vote_views else views[torch.linspace(0, len(views) - 1, max_vote_views).round().long()]
        keep = torch.ones(N, dtype=torch.bool, device=device)
        for a in range(0, N, chunk):
            sel = xyi[a:a + chunk]
            X = pts[sel[:, 2], sel[:, 1], sel[:, 0]]
            ok = conf[sel[:, 2], sel[:, 1], sel[:, 0]] >= conf_min
            vis_n = torch.zeros(len(sel), dtype=torch.int32, device=device)
            in_n = torch.zeros_like(vis_n)
            for t in vv.tolist():
                R, tr = w2c[t][:3, :3], w2c[t][:3, 3]
                pc = X @ R.T + tr
                z = pc[:, 2]
                zs = z.clamp_min(1e-6)
                u = torch.round(K[t][0, 0] * pc[:, 0] / zs + K[t][0, 2]).long()
                v = torch.round(K[t][1, 1] * pc[:, 1] / zs + K[t][1, 2]).long()
                inb = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (sel[:, 2] != t)
                uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
                vis = inb & (conf[t][vc, uc] >= conf_min) & ((z - depth[t][vc, uc]).abs() < (depth_rel * z).clamp_min(depth_abs))
                vis_n += vis
                in_n += vis & masks[t][vc, uc]
            keep[a:a + chunk] = ~(ok & (vis_n >= min_vis) & (in_n < support * vis_n))
        out.append({**o, 'mask_xyi': xyi[keep].to(torch.int32).to(m.device if torch.is_tensor(m) else 'cpu')})
    return out


# ============================================================================================================== driver
def run(scene, recon, cfg, device, idformer=None):
    """Stage 3. idformer: (dino, model, cfg) from idformer.affinity.load_idformer (loaded here if None).
    -> (objects, {category: P}, {category: C})."""
    from .idformer.affinity import edge_costs, load_idformer
    dino, model, icfg = idformer or load_idformer(cfg.ckpt, device)
    C_by_category, empty = edge_costs(scene, dino, model, icfg, device)
    mc = Multicut()
    try:
        P_by_category = {c: P for c, C in C_by_category.items()
                         if (P := mc.partition(C, empty[c], cfg.cut_mode, cfg.max_cycle_length)) is not None}
    finally:
        mc.close()
    objects = cluster_objects(scene, P_by_category, recon['points'].shape[1:3], cfg.min_nV, device)
    objects = pi3x_vote(recon, objects, device)
    logger.info('association: %d objects (%s)', len(objects),
                ', '.join(f'{c} {sum(o["label"] == c for o in objects)}' for c in P_by_category))
    return objects, P_by_category, C_by_category
