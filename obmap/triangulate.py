"""Stage 1, optional last step (recon.triangulate.enabled=true): re-triangulate every keyframe pixel from dense RoMa
matches into its co-visible partner views with the BA cameras, replacing the feed-forward point.

  partners   per valid view, the valid views sharing the most of its confident points (Pi3X co-visibility: projects in front
             of and inside the other camera, depth-consistent there); at most max_partners, at least min_covis share
  matching   RoMa (recon.matcher_setting), both directions, on the union of the partner pairs, at the grid's resolution
  depth      each partner whose match is confident (conf > match_conf, cycle error < max_cycle_px) and lands on a non-sky pixel
             gives one depth hypothesis on the pixel's ray (closest point of the two rays, angle >= min_hyp_deg); the hypothesis
             with the most inlier matches (within max_reproj_px at the partner's focal length) wins, is refined in closed form
             (ImLoc: confidence-weighted least squares to the inlier rays) and re-checked; kept if the track (pixel + inliers)
             has >= min_track_len views and its largest triangulation angle is >= min_tri_deg. Sky (conf logit <
             sky_logit_thr) is never triangulated.
  output     points 'tri': the triangulated point where kept | 'pi3x_verified': the feed-forward point where a kept
             triangulation agrees with it (|dz| <= verify_rel_depth z); fallback for the other pixels 'drop' (conf set to 1.0,
             below the 1.05 cut of every consumer) | 'pi3x' (keep the feed-forward point). Adds 'points_tri' (N,H,W,3, NaN where
             not kept) and 'triangulation' (parameters, coverage).
"""
import logging
import time

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _ang(u, v):
    """Angle (rad) between vectors, stable for small angles."""
    return torch.atan2(torch.linalg.norm(torch.linalg.cross(*torch.broadcast_tensors(u, v)), dim=-1), (u * v).sum(-1))


def covisibility(points, conf_ok, c2w, K, n_samp=3000, rel_tol=0.1, seed=0):
    """(S,S) share of view i's confident points (sampled) that project inside view j, in front of it, and agree with view j's
    own depth there (|z - z_j| < rel_tol z). Diagonal 0."""
    S, H, W = points.shape[:3]
    g = torch.Generator().manual_seed(seed)
    w2c = torch.linalg.inv(c2w).float()
    zmaps = (torch.einsum('sij,shwj->shwi', w2c[:, :3, :3], points.float()) + w2c[:, None, None, :3, 3])[..., 2]
    rows = torch.arange(S)[:, None]
    M = torch.zeros(S, S)
    for i in range(S):
        idx = torch.nonzero(conf_ok[i].reshape(-1)).squeeze(1)
        if len(idx) == 0:
            continue
        X = points[i].reshape(-1, 3)[idx[torch.randperm(len(idx), generator=g)[:n_samp]]].float()
        q = torch.einsum('sij,nj->sni', w2c[:, :3, :3], X) + w2c[:, None, :3, 3]          # (S,n,3) in every camera
        z = q[..., 2]
        uv = torch.einsum('sij,snj->sni', K.float(), q)[..., :2] / z.clamp_min(1e-9)[..., None]
        u, v = uv[..., 0].round().long(), uv[..., 1].round().long()                        # pixel centres at integers
        inside = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
        M[i] = (inside & ((z - zmaps[rows, vc, uc]).abs() < rel_tol * z) & conf_ok[rows.expand_as(u), vc, uc]).float().mean(1)
    M.fill_diagonal_(0)
    return M


def triangulate_view(i, js, pix, cams, matches, valid_px, p, device, chunk=2048):
    """Pixels pix (N,2 int x, y) of view i against partners js. -> X (N,3), inlier partners (N,), mean error (deg), largest
    triangulation angle (deg)."""
    N = len(pix)
    x, y = pix[:, 0], pix[:, 1]
    ones = torch.ones(N, device=device)
    Ci = cams['c2w'][i, :3, 3]
    ri = torch.stack([x.float(), y.float(), ones], -1) @ (cams['c2w'][i, :3, :3] @ cams['Kinv'][i]).T   # z = 1: parameter = depth
    D, V, Wc, Rj, Cj, TH = [], [], [], [], [], []
    for j in js:
        warp, conf, cyc = matches[i, j]
        q, c, e = warp.to(device)[y, x].float(), conf.to(device)[y, x].float(), cyc.to(device)[y, x].float()
        H, W = valid_px[j].shape
        qi = q.round().long()
        inb = (q[:, 0] >= -0.5) & (q[:, 0] < W - 0.5) & (q[:, 1] >= -0.5) & (q[:, 1] < H - 0.5)
        ok = (c > p.match_conf) & (e < p.max_cycle_px) & inb & valid_px[j][qi[:, 1].clamp(0, H - 1), qi[:, 0].clamp(0, W - 1)]
        rj = torch.stack([q[:, 0], q[:, 1], ones], -1) @ (cams['c2w'][j, :3, :3] @ cams['Kinv'][j]).T
        cj = cams['c2w'][j, :3, 3]
        w0 = cj - Ci                                                                       # closest point of Ci + s ri ~ cj + t rj
        a11, a12, a22 = (ri * ri).sum(-1), (ri * rj).sum(-1), (rj * rj).sum(-1)
        b1, b2 = (ri * w0).sum(-1), (rj * w0).sum(-1)
        den = (a11 * a22 - a12 ** 2).clamp_min(1e-12)
        s, t = (b1 * a22 - b2 * a12) / den, (b1 * a12 - b2 * a11) / den
        ok &= (s > 0) & (t > 0) & (_ang(ri, rj) > np.radians(p.min_hyp_deg))
        D.append(s); V.append(ok); Wc.append(c); Rj.append(torch.nn.functional.normalize(rj, dim=-1)); Cj.append(cj)
        TH.append(float(np.arctan(p.max_reproj_px / cams['f'][j])))
    D, V, Wc, Rj, Cj = torch.stack(D, 1), torch.stack(V, 1), torch.stack(Wc, 1), torch.stack(Rj, 1), torch.stack(Cj, 0)
    thr = torch.tensor(TH, device=device)[None]                                            # (1,J) per partner
    X = torch.full((N, 3), float('nan'), device=device); n_inl = torch.zeros(N, dtype=torch.long, device=device)
    err = torch.full((N,), float('nan'), device=device); tri = torch.zeros(N, device=device)
    for s0 in range(0, N, chunk):
        sl = slice(s0, s0 + chunk)
        d, v, w, rj, r_i = D[sl], V[sl], Wc[sl], Rj[sl], ri[sl]
        n = len(d)
        if not v.any():
            continue
        Xk = Ci + d[:, :, None] * r_i[:, None, :]                                          # (n,K,3) hypotheses
        inl = (_ang(Xk[:, :, None, :] - Cj[None, None], rj[:, None, :, :]) < thr[:, None]) & v[:, None, :]
        k = inl.sum(-1).masked_fill(~v, -1).argmax(1)
        dd, sel = d[torch.arange(n), k], inl[torch.arange(n), k]
        A = torch.linalg.cross(rj, r_i[:, None, :].expand_as(rj))                         # closed-form refine (ImLoc)
        B = torch.linalg.cross(rj, (Ci - Cj)[None].expand_as(rj))
        dist = ((Ci + dd[:, None] * r_i)[:, None, :] - Cj[None]).norm(dim=-1).clamp_min(1e-3)
        ww = w * sel / dist ** 2
        dd = (-(ww * (A * B).sum(-1)).sum(1) / ((ww * (A * A).sum(-1)).sum(1) + 1e-12)).clamp_min(1e-3)
        Xf = Ci + dd[:, None] * r_i
        e1 = _ang(Xf[:, None, :] - Cj[None], rj)
        sel = (e1 < thr) & v
        cnt = sel.sum(1)
        X[sl], n_inl[sl] = Xf, cnt
        err[sl] = torch.where(cnt > 0, (e1 * sel).sum(1) / cnt.clamp_min(1), torch.full_like(dd, float('nan')))
        tri[sl] = (_ang(Xf[:, None, :] - Ci, Xf[:, None, :] - Cj[None]) * sel).max(1).values
    return X, n_inl, torch.rad2deg(err), torch.rad2deg(tri)


def run(rec, p, matcher_setting, device):
    """rec: the recon on the Pi3X grid (CPU, recon.to_pi3x_grid). p: cfg.recon.triangulate. -> (new recon, info dict)."""
    from .matcher import init_roma_matcher
    from .recon import dense_matches
    t0 = time.time()
    S, H, W = rec['points'].shape[:3]
    valid = torch.as_tensor(rec.get('frame_valid', torch.ones(S, dtype=torch.bool))).bool()
    c2w = rec['cameras']['c2w'].double()
    if c2w.shape[-2] == 3:
        c2w = torch.cat([c2w, torch.tensor([0, 0, 0, 1.], dtype=c2w.dtype).expand(S, 1, 4)], 1)
    K = rec['cameras']['intrinsics'].double()
    conf = rec['points_conf'].float()
    nonsky = (torch.log((conf - 1).clamp_min(1e-12)) >= p.sky_logit_thr) & valid[:, None, None]
    # partners by co-visibility (symmetric)
    cov = covisibility(rec['points'], nonsky & (conf > 1.05), c2w, K)
    cov[~valid] = 0; cov[:, ~valid] = 0
    sym = (cov + cov.T) / 2
    partners = {i: [int(j) for j in torch.argsort(sym[i], descending=True)[:p.max_partners] if sym[i, j] >= p.min_covis and j != i]
                for i in torch.nonzero(valid).squeeze(1).tolist()}
    pairs = sorted({(min(i, j), max(i, j)) for i, js in partners.items() for j in js})
    for a, b in pairs:                                     # each view uses the pair both ways (appended in this order: ties)
        if b not in partners[a]:
            partners[a].append(b)
        if a not in partners[b]:
            partners[b].append(a)
    # dense matches at the grid's resolution
    t1 = time.time()
    matches = {}
    if pairs:
        matcher = init_roma_matcher(device=device, setting=matcher_setting, channels_last=True)
        imgs = rec['images'].float()
        imgs = imgs / 255. if imgs.max() > 1.5 else imgs                                     # images may be stored as 0..255
        res = dense_matches(matcher, imgs.to(device), torch.tensor(pairs, dtype=torch.long, device=device),
                            p.match_batch_size, output_resolution='native')
        del matcher; torch.cuda.empty_cache()
        for (a, b), r in zip(pairs, res):
            matches[a, b] = (r['matches'][0].half(), r['confidences'][0].half(), r['cycle_error'][0].half())   # a's pixels -> b
            matches[b, a] = (r['matches'][1].half(), r['confidences'][1].half(), r['cycle_error'][1].half())
    t_match = time.time() - t1
    # depth per pixel
    cams = {'c2w': c2w.float().to(device), 'Kinv': torch.linalg.inv(K).float().to(device), 'f': ((K[:, 0, 0] + K[:, 1, 1]) / 2).tolist()}
    valid_px = [m.to(device) for m in nonsky]
    pts_tri = torch.full((S, H, W, 3), float('nan'))
    n_inl = torch.zeros(S, H, W, dtype=torch.int16); tri = torch.zeros(S, H, W); err = torch.full((S, H, W), float('nan'))
    for i, js in sorted(partners.items()):
        if not js:
            continue
        ys, xs = torch.nonzero(nonsky[i], as_tuple=True)
        X, n, e, t = triangulate_view(i, js, torch.stack([xs, ys], 1).to(device), cams, matches, valid_px, p, device)
        pts_tri[i, ys, xs], n_inl[i, ys, xs], tri[i, ys, xs] = X.cpu(), n.short().cpu(), t.cpu()
        err[i, ys, xs] = (torch.tan(torch.deg2rad(e)) * cams['f'][i]).cpu()               # mean inlier error, ~px
    keep = (n_inl + 1 >= p.min_track_len) & (tri >= p.min_tri_deg) & torch.isfinite(pts_tri).all(-1)
    # output points / conf
    P0 = rec['points'].float()
    if p.points == 'tri':
        use = keep
        P = torch.where(use[..., None], pts_tri, P0)
    elif p.points == 'pi3x_verified':
        w2c = torch.linalg.inv(c2w).float()
        depth = lambda X: (torch.einsum('sij,shwj->shwi', w2c[:, :3, :3], X) + w2c[:, None, None, :3, 3])[..., 2]
        z0, zt = depth(P0), depth(torch.nan_to_num(pts_tri))
        use = keep & ((z0 - zt).abs() <= p.verify_rel_depth * zt.abs())
        P = P0
    else:
        raise ValueError(f'recon.triangulate.points: {p.points}')
    if p.fallback == 'drop':
        Cn = torch.where(use, conf, torch.ones_like(conf))                                 # 1.0 = below every conf cut (1.05)
    elif p.fallback == 'pi3x':
        Cn = torch.where(use | ~keep, conf, torch.ones_like(conf))                        # no kept triangulation: Pi3X point
    else:
        raise ValueError(f'recon.triangulate.fallback: {p.fallback}')
    base = nonsky & (conf > 1.05)
    nb = max(int(base.sum()), 1)
    info = {'pairs': len(pairs), 'time_s': round(time.time() - t0, 1), 'match_s': round(t_match, 1),
            'coverage_tri_kept': float((keep & base).sum()) / nb, 'coverage_used': float((use & base).sum()) / nb,
            'kept_after_fallback': float(((Cn > 1.05) & base).sum()) / nb,
            'median_err_px': float(err[keep].median()) if keep.any() else float('nan'),
            'per_view_kept': [round(float((keep[i] & base[i]).sum()) / max(int(base[i].sum()), 1), 3) for i in range(S)]}
    logger.info('triangulation: %d views, %d pairs, kept %.2f of the confident non-sky pixels (after fallback %.2f), '
                'median error %.2f px, %.0f s', S, len(pairs), info['coverage_tri_kept'], info['kept_after_fallback'],
                info['median_err_px'], info['time_s'])
    out = {**rec, 'points': P.to(rec['points'].dtype), 'points_conf': Cn.to(rec['points_conf'].dtype),
           'points_tri': pts_tri.half(), 'triangulation': info}
    return out, info
