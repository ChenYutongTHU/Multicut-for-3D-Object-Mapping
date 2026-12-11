"""Configurable 7-DoF fusion of per-observation monocular boxes over multicut clusters.

A local variant of boxer's BoundingBox3DFuser._fuse_clusters, kept out of the `boxer/`
submodule so the upstream fuser stays available as an unmodified control. Every
difference from upstream is a config flag (see FusionCfg below), so `translation=mean,
extents=mean, outlier_reduce=mean, weight_fn=huber, geometry off` reproduces upstream
exactly and is the replication baseline.
"""


import logging


import numpy as np


import torch
from scipy.spatial import ConvexHull, QhullError


logger = logging.getLogger(__name__)


def _members(cluster_detections):
    """(translations, sizes, yaws, probs) for one cluster's ObbTW slice, all (M, ...)."""
    extents = cluster_detections.bb3_object  # (M, 6) [xmin, xmax, ymin, ymax, zmin, zmax]
    sizes = torch.stack([extents[:, 1] - extents[:, 0],
                         extents[:, 3] - extents[:, 2],
                         extents[:, 5] - extents[:, 4]], dim=1)  # (M, 3)
    poses = cluster_detections.T_world_object
    # Same element-wise stack upstream uses -- PoseTW's .t is per-pose.
    translations = torch.stack([pose.t for pose in poses])  # (M, 3)
    yaws = poses.to_euler()[:, 2]  # (M,)
    probs = cluster_detections.prob.reshape(-1)  # (M,), reshape not squeeze (M=1 -> scalar)
    return translations, sizes, yaws, probs


def box_from_yaw(centroid, sizes, yaw):
    """Our box dict from a fused (centroid, sizes, yaw). numpy, matching the other path."""
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    return {
        "centroid": np.asarray(centroid, dtype=np.float32),
        "axes": np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        "extents": np.asarray(sizes, dtype=np.float32),
    }


def point_box_distance(points, box):
    """Distance from each point to the OBB surface: 0 inside, Euclidean outside.

    points: (N, 3) tensor. box: our box dict (rows of `axes` are the box's axis
    directions in world space). Returns (N,).
    """
    to_t = lambda a: torch.as_tensor(np.asarray(a), dtype=points.dtype, device=points.device)
    centroid, axes = to_t(box["centroid"]).reshape(3), to_t(box["axes"]).reshape(3, 3)
    half = to_t(box["extents"]).reshape(3) / 2
    local = (points - centroid) @ axes.T  # project onto the box's own axes
    return torch.linalg.norm(torch.clamp(local.abs() - half, min=0.0), dim=1)


def point_agreement(points, box, margin=0.05):
    """(inlier_frac, d_norm) for a box against a cluster's lifted points.

    inlier_frac: share of points within `margin` of the box (inside counts as 0 distance).
    d_norm: MEDIAN distance to the box surface, normalized by the box's linear scale
    (cube root of volume) so the statistic means the same thing for a mug and a sofa.
    Median, not mean, so a few mask-bleed points cannot set it.
    Returns (nan, nan) when there is nothing to measure.
    """
    if points is None or len(points) == 0 or box is None:
        return float("nan"), float("nan")
    d = point_box_distance(points, box)
    scale = float(np.prod(np.asarray(box["extents"], dtype=np.float64))) ** (1.0 / 3.0)
    scale = max(scale, 1e-3)
    return float((d <= margin).float().mean()), float(d.median()) / scale


def _members_d_norm(points, translations, sizes, yaws, max_elems=1 << 25):
    """point_agreement(points, box_from_yaw(t_j, s_j, yaw_j))[1] for every member j at once, on points' device (Nov 19:
    replaces fuse_cluster's per-member loop, which was ~70% of the 3DBB fusion time). Same float32 box as box_from_yaw
    (cos/sin in float64, then float32), same lower median, same cube-root-of-volume scale. -> (M,) float64 tensor (CPU)."""
    dev = points.device
    pts = points.float()
    t = translations.to(dev, torch.float32)
    half = sizes.to(dev, torch.float32) / 2
    yd = yaws.detach().double()
    c, s = torch.cos(yd).float().to(dev), torch.sin(yd).float().to(dev)
    scale = torch.prod(sizes.detach().cpu().float().double(), dim=1).pow(1.0 / 3.0).clamp(min=1e-3)
    step = max(1, max_elems // max(len(pts), 1))
    med = []
    for a in range(0, len(t), step):
        d = pts.unsqueeze(0) - t[a:a + step].unsqueeze(1)                      # (m, N, 3)
        cj, sj = c[a:a + step, None], s[a:a + step, None]
        lx = cj * d[..., 0] + sj * d[..., 1]                                    # rows of axes: [c, s, 0], [-s, c, 0], [0, 0, 1]
        ly = -sj * d[..., 0] + cj * d[..., 1]
        loc = torch.stack([lx, ly, d[..., 2]], dim=-1)
        out = torch.linalg.norm(torch.clamp(loc.abs() - half[a:a + step, None], min=0.0), dim=-1)
        med.append(out.median(dim=1).values)
    return torch.cat(med).double().cpu() / scale


def _robust_weights(translations, sizes, yaws, probs, cfg):
    """Per-member fusion weights, unnormalized. Mirrors upstream's median/MAD z-score with
    two knobs: how the three channels are reduced, and the tail shape of the weight."""
    M = len(probs)
    if M <= 2:
        # Too few for robust statistics -- upstream returns confidence alone; keep that so
        # `weight_fn` changes cannot silently alter the small-cluster regime.
        return probs

    median_pos = translations.median(dim=0).values
    median_size = sizes.median(dim=0).values
    # Unweighted circular mean for the yaw reference (upstream does the same here).
    mean_yaw = _circular_mean(yaws, torch.ones_like(yaws))

    dev_pos = torch.linalg.norm(translations - median_pos, dim=1)
    dev_size = torch.linalg.norm(sizes - median_size, dim=1)
    dev_yaw = _angular_distance(yaws, mean_yaw)

    scale = 1.4826
    norm = torch.stack([
        dev_pos / (scale * dev_pos.median().clamp(min=1e-6)),
        dev_size / (scale * dev_size.median().clamp(min=1e-6)),
        dev_yaw / (scale * dev_yaw.median().clamp(min=1e-6)),
    ], dim=0)  # (3, M)

    # mean dilutes a catastrophic error in one channel behind two healthy ones; max does not.
    score = norm.mean(dim=0) if cfg["outlier_reduce"] == "mean" else norm.max(dim=0).values

    k = cfg["threshold"]
    if cfg["weight_fn"] == "huber":
        # w = 1 inside, k/s outside: an absolute-loss tail, so far outliers keep decaying
        # only as 1/s and never reach zero.
        w = torch.where(score <= k, torch.ones_like(score), k / score.clamp(min=1e-6))
    elif cfg["weight_fn"] == "tukey":
        # Redescending: exactly zero beyond k, so a far outlier contributes nothing.
        u = (score / k).clamp(max=1.0)
        w = (1 - u ** 2) ** 2
    else:
        raise ValueError(f"unknown weight_fn {cfg['weight_fn']!r}")
    w = probs * w

    if cfg["weight_fn"] == "tukey":
        # Floor: never let the redescending weight annihilate the cluster (every member
        # zeroed, or a bimodal cluster collapsing onto whichever mode happens to win).
        keep = max(1, (M + 1) // 2)
        if int((w > 0).sum()) < keep:
            # Fall back to the k/s tail for this cluster rather than inventing a winner.
            w = probs * torch.where(score <= k, torch.ones_like(score), k / score.clamp(min=1e-6))
    return w


def _circular_mean(angles, weights):
    """Weighted mean of pi-periodic angles (a box at yaw and yaw+pi is the same box)."""
    w = weights / weights.sum().clamp(min=1e-8)
    return 0.5 * torch.atan2((w * torch.sin(2 * angles)).sum(), (w * torch.cos(2 * angles)).sum())


def _angular_distance(angles, ref):
    """Distance to `ref` under pi-periodicity, in [0, pi/2]."""
    d = (angles - ref).abs() % np.pi
    return torch.minimum(d, np.pi - d)


def _weighted_median(values, weights):
    """Per-column weighted median of (M, D) values with (M,) weights."""
    out = torch.empty(values.shape[1], dtype=values.dtype, device=values.device)
    w = weights.clamp(min=0)
    total = w.sum()
    if total <= 0:
        return values.median(dim=0).values
    for j in range(values.shape[1]):
        order = torch.argsort(values[:, j])
        cw = torch.cumsum(w[order], dim=0) / total
        idx = int(torch.searchsorted(cw, torch.tensor(0.5, device=cw.device, dtype=cw.dtype)))
        out[j] = values[order[min(idx, len(order) - 1)], j]
    return out


def consensus_subset(cluster_detections, cfg, device=None):
    """Indices of the cluster's agreeing members, selected by pairwise 3D IoU.

    Precisely what "agreeing" means, since there are three defensible definitions:
      - `component`: agrees with AT LEAST ONE other member (largest connected component
        of the IoU graph). Chains -- see below.
      - `maxsupport` (default): agrees with THE HYPOTHESIS, the single highest-degree box.
        Note this does not make the kept set mutually agreeing: two kept boxes both
        overlap the hypothesis but need not overlap each other.
      - a true clique (every pair agrees) would be stricter still; not implemented,
        and untested -- the measured gap between component and maxsupport is only
        -0.0013 mF, so the remaining headroom is probably small.

    Upstream boxer never has to do this: 3D IoU *is* its clustering criterion, so its
    fusion inputs agree by construction. Multicut groups by identity instead, which finds
    more instances but offers no geometric guarantee -- so we re-impose boxer's agreement
    criterion inside each cluster, as member selection.

    Unlike the median/MAD weighting, this is a PAIRWISE test: it needs no central estimate
    and so makes no unimodality assumption. Given two competing modes it keeps the larger
    one rather than averaging between them.

    Returns (indices, support) where `support` is |consensus| / M. An empty consensus
    (no two members overlap at theta) is reported as indices=None.
    """
    from boxer.utils.tw.obb import iou_mc7

    M = len(cluster_detections)
    if M <= 1:
        return list(range(M)), 1.0
    theta = cfg["consensus_theta"]
    # Upstream's own Monte-Carlo IoU, so "agreement" means here what it means in boxer.
    cd = cluster_detections.to(device) if device is not None else cluster_detections
    iou = iou_mc7(cd, cd, samp_per_dim=cfg["consensus_samples"], all_pairs=True).reshape(M, M)
    adj = (iou >= theta).cpu().clone()
    adj.fill_diagonal_(False)

    mode = cfg["consensus"]
    if mode == "component":
        # "each box overlaps at least one other" -- cheapest, but chains: a floater joins
        # through one marginal edge and a long chain can drift arbitrarily far.
        seen, best = set(), []
        for start in range(M):
            if start in seen:
                continue
            stack, comp = [start], []
            while stack:
                u = stack.pop()
                if u in seen:
                    continue
                seen.add(u); comp.append(u)
                stack.extend(torch.where(adj[u])[0].tolist())
            if len(comp) > len(best):
                best = comp
        return (sorted(best), len(best) / M) if len(best) > 1 else (None, 1.0 / M)

    # "maxsupport" (default): RANSAC with a one-element minimal set. `support` is each
    # box's degree in the IoU graph and is used ONLY to pick the hypothesis; membership is
    # then decided by agreement with that hypothesis, not by degree. So a kept box agrees
    # with the hypothesis rather than merely with a chain -- O(M^2), no combinatorics.
    support = adj.sum(dim=1)
    best_i = int(torch.argmax(support))
    if int(support[best_i]) == 0:
        return None, 1.0 / M
    keep = sorted(set([best_i] + torch.where(adj[best_i])[0].tolist()))
    return keep, len(keep) / M


def support_weights(cluster_detections, cfg):
    """Per-member IoU-support fraction: share of the other members this box agrees with.

    The soft counterpart of consensus_subset. Hard selection throws away a member that
    agrees with most but not all of the cluster; this keeps it at reduced weight, which
    matters when M is small and the subset decision is close. Returns (M,) in [0, 1].
    """
    from boxer.utils.tw.obb import iou_mc7

    M = len(cluster_detections)
    if M <= 1:
        return torch.ones(M, device=cluster_detections.prob.device)
    iou = iou_mc7(cluster_detections, cluster_detections,
                  samp_per_dim=cfg["consensus_samples"], all_pairs=True).reshape(M, M)
    adj = (iou >= cfg["consensus_theta"]).float().clone()
    adj.fill_diagonal_(0)
    return adj.sum(dim=1) / (M - 1)


def fuse_cluster(cluster_detections, cfg, points=None):
    """Fuse one cluster's monocular boxes into a single box dict (+ diagnostics).

    cluster_detections: ObbTW slice (M, 165) for this cluster's members.
    points: (N, 3) tensor of the cluster's lifted mask points, or None to disable the
        geometric cross-check.

    Returns (box_or_None, info). `info` carries the per-cluster diagnostics the
    exploration plan's E0.1 wants: M, fused confidence, member dispersion, point
    agreement, and which rule (if any) rejected or replaced the box.
    """
    full_detections = cluster_detections
    M_full = len(cluster_detections)
    info = {"M": M_full}
    no_consensus = False
    if cfg["consensus"] is not None and M_full > 1:
        # Nov 19: the pairwise IoU on the points' device (GPU in box_head); same deterministic sample grid
        keep, frac = consensus_subset(cluster_detections, cfg,
                                      device=points.device if points is not None and points.is_cuda else None)
        info["consensus_frac"] = frac
        if keep is None:
            # No two members overlap at theta. Averaging mutually-contradictory boxes is
            # the worst option (the mean of two non-overlapping boxes matches neither), so
            # the fallbacks below deliberately do not include it.
            no_consensus = True
            info["no_consensus"] = True
            if cfg["consensus_fallback"] == "reject":
                info["rejected"] = "no_consensus"
                return None, info
            if cfg["consensus_fallback"] == "best_conf":
                cluster_detections = cluster_detections[[int(
                    torch.argmax(cluster_detections.prob.reshape(-1)))]]
        else:
            cluster_detections = cluster_detections[keep]
    if cfg["reject_consensus_frac"] is not None and \
            info.get("consensus_frac", 1.0) < cfg["reject_consensus_frac"]:
        info["rejected"] = "consensus_frac"
        return None, info

    translations, sizes, yaws, probs = _members(cluster_detections)
    M = len(probs)

    from boxer.utils.fuse_3d_boxes import align_boxes_r90

    # Step 1: 90-degree alignment, so a box reported as 2x1 at 0deg and one as 1x2 at
    # 90deg are not treated as disagreeing.
    ref_w = probs / probs.sum().clamp(min=1e-8)
    if cfg["r90_reference"] == "uniform":
        # A confident outlier cannot set the reference yaw and flip the good boxes to it.
        ref_w = torch.ones_like(probs) / max(M, 1)
    aligned_sizes, aligned_yaws = align_boxes_r90(sizes, yaws, ref_w)

    # Step 2: robustness weights from the ALIGNED geometry.
    w = _robust_weights(translations, aligned_sizes, aligned_yaws, probs, cfg)

    # Step 2b: soft consensus -- down-weight (rather than drop) members that agree with
    # few others. Applied on the same footing as the geometric weight below, so the two
    # kinds of evidence -- internal agreement and external reconstruction -- compose.
    if cfg["consensus_soft_p"] is not None and M > 1:
        sup = support_weights(cluster_detections, cfg)
        w = w * (sup.clamp(min=1e-3) ** cfg["consensus_soft_p"])
        info["support_mean"] = float(sup.mean())

    # Step 3: geometric cross-check -- an independent witness. Internal agreement cannot
    # detect a cluster whose members are CONSISTENTLY wrong; the reconstruction can.
    if points is not None and len(points) > 0 and cfg["geom_tau"] is not None:
        # one batched call (Nov 19); was a loop of point_agreement(points, box_from_yaw(...))[1] per member
        d_t = _members_d_norm(points, translations, aligned_sizes, aligned_yaws).to(w.device, w.dtype)
        d_t = torch.nan_to_num(d_t, nan=0.0)
        # Soft, never a veto: the lifted points carry their own error, so a box with no
        # points inside is evidence, not proof.
        w = w * torch.exp(-d_t / cfg["geom_tau"])
        info["member_d_norm_median"] = float(d_t.median())

    if float(w.sum()) <= 0:
        w = probs.clone()
    w = w / w.sum().clamp(min=1e-8)
    info["eff_members"] = float(1.0 / (w ** 2).sum())  # participation ratio: effective M

    # Step 4: reduce. Mean is upstream; median is immune to an arbitrarily bad member,
    # which a weighted mean never is (Huber's tail still lets it pull).
    if cfg["translation"] == "median" and M >= 3:
        centroid = _weighted_median(translations, w)
    else:
        centroid = (translations * w.unsqueeze(1)).sum(dim=0)
    if cfg["extents"] == "median" and M >= 3:
        fused_sizes = _weighted_median(aligned_sizes, w)
    else:
        fused_sizes = (aligned_sizes * w.unsqueeze(1)).sum(dim=0)
    yaw = float(_circular_mean(aligned_yaws, w))

    box = box_from_yaw(centroid.cpu().numpy(), fused_sizes.cpu().numpy(), yaw)
    info["confidence"] = float((probs * w).sum())
    info["dispersion"] = float(torch.linalg.norm(translations - translations.median(dim=0).values,
                                                 dim=1).median()) if M >= 2 else 0.0

    # Step 4b (F7, fuse-then-refit): use the fused monocular box only as a PRIOR -- gate the
    # cluster's points to it, then refit from those points. The monocular box is robust to
    # partial views but carries monocular depth error; the reconstruction is metrically
    # accurate but its mask bleeds onto background. Gating one with the other uses each
    # where it is strong, instead of picking a single source globally.
    if cfg["refit_margin"] is not None and points is not None and len(points) > 0:
        d = point_box_distance(points, box)
        sel = points[d <= cfg["refit_margin"]]
        if len(sel) >= cfg["refit_min_points"]:
            refit = _fit_from_points(sel, cfg)
            if refit is not None:
                info["refit"] = True
                info["refit_kept"] = int(len(sel))
                box = refit

    # Step 5: judge the fused box against the points, and optionally reject or replace it.
    if no_consensus and cfg["consensus_fallback"] == "points" and points is not None and len(points) > 0:
        # The monocular boxes cannot agree among themselves -- fall back to the one piece
        # of evidence that does not depend on them.
        fitted = _fit_from_points(points, cfg)
        if fitted is not None:
            info.update(fallback="points_no_consensus")
            info["confidence"] = float(full_detections.prob.reshape(-1).max())
            return fitted, info

    if points is not None and len(points) > 0:
        inlier_frac, d_norm = point_agreement(points, box, cfg["geom_margin"])
        info["inlier_frac"], info["d_norm"] = inlier_frac, d_norm
        if cfg["fallback_d_norm"] is not None and d_norm == d_norm and d_norm > cfg["fallback_d_norm"]:
            # Every member disagrees with the reconstruction: prefer a box fitted to the
            # points over a monocular box we can see is floating.
            fitted = _fit_from_points(points, cfg)
            if fitted is not None:
                fitted_agreement = point_agreement(points, fitted, cfg["geom_margin"])
                info.update(fallback="points", d_norm_after=fitted_agreement[1])
                return fitted, info
        if cfg["reject_d_norm"] is not None and d_norm == d_norm and d_norm > cfg["reject_d_norm"]:
            info["rejected"] = "d_norm"
            return None, info
        if cfg["reject_inlier_frac"] is not None and inlier_frac == inlier_frac \
                and inlier_frac < cfg["reject_inlier_frac"]:
            info["rejected"] = "inlier_frac"
            return None, info

    if cfg["reject_conf"] is not None and info["confidence"] < cfg["reject_conf"]:
        info["rejected"] = "confidence"
        return None, info
    return box, info


def _fit_from_points(points, cfg, label=None):
    """The mask-point box fit, reused as the G3 fallback so both paths agree.
    Nov 12 options (off by default; cfg["points_fit_extra"]):
      largest_component_eps: fit only the largest connected piece of the 3 cm voxels (linked within eps m), so detached
                             floaters (e.g. see-through background of a doorway mask) do not stretch the box
      class_clip: {label: [long, short, height]} (m): each extent is clipped to the class's limit (e.g. the 95th percentile
                  of the class's accepted BoxerNet boxes) and the box re-centred on the points inside it (mean shift)"""

    ex = cfg.get("points_fit_extra") or {}
    pts = points.cpu().float()
    eps = ex.get("largest_component_eps")
    if eps:
        import numpy as np
        from sklearn.cluster import DBSCAN
        vs = float(cfg["points_fit"].get("voxel_size", 0.03))
        v = torch.unique(torch.floor(pts / vs), dim=0) * vs + vs / 2
        if len(v) >= 4:
            lab = DBSCAN(eps=float(eps), min_samples=3).fit_predict(v.numpy())
            if (lab >= 0).any():
                big = np.bincount(lab[lab >= 0]).argmax()
                keep = torch.as_tensor(lab == big)
                if int(keep.sum()) >= 4:
                    vk = torch.floor(v[keep] / vs)
                    key = lambda a: (a[:, 0] * 73856093) ^ (a[:, 1] * 19349663) ^ (a[:, 2] * 83492791)
                    inside = torch.isin(key(torch.floor(pts / vs).long()), key(vk.long()))
                    if int(inside.sum()) >= 4:
                        pts = pts[inside]
    try:
        box = robust_3dbox_from_pts_7dof_minimal(pts, **cfg["points_fit"])
    except ValueError as e:
        logger.debug(f"fuse_boxes: points fallback fit failed ({e})")
        return None
    lim = (ex.get("class_clip") or {}).get(label) if label is not None else None
    if lim is not None and box is not None:
        import numpy as np
        e = np.asarray(box["extents"], float).copy(); R = np.asarray(box["axes"], float)
        h = np.argsort(-e[:2]); new = e.copy()
        new[h[0]], new[h[1]], new[2] = min(e[h[0]], lim[0]), min(e[h[1]], lim[1]), min(e[2], lim[2])
        if (new < e).any():
            P = pts.numpy().astype(float); c = np.median(P, 0)
            for _ in range(10):
                loc = (P - c) @ R.T; inside = (np.abs(loc) <= new / 2).all(1)
                if inside.sum() < 10:
                    break
                c = P[inside].mean(0)
            box = {**box, "centroid": c, "extents": new}
    return box


DEFAULTS = {
    "translation": "mean",
    "extents": "mean",
    "outlier_reduce": "mean",
    "weight_fn": "huber",
    "threshold": 2.5,
    "r90_reference": "confidence",
    "geom_tau": None,
    "geom_margin": 0.05,
    "reject_d_norm": None,
    "reject_inlier_frac": None,
    "reject_conf": None,
    "fallback_d_norm": None,
    "refit_margin": None,         # F7: gate points to the fused box (metres) and refit
    "refit_min_points": 50,
    "consensus_soft_p": None,     # soft consensus: w *= support_fraction ** p
    "consensus": None,            # None | maxsupport | component
    "consensus_theta": 0.2,
    "consensus_samples": 16,
    "consensus_fallback": "best_conf",   # points | best_conf | reject
    "reject_consensus_frac": None,
    "points_fit": {"voxel_size": 0.03, "mad_k": 3.5, "extent_pct": [1, 99]},
    "points_fit_extra": None,     # Nov 12: {largest_component_eps, class_clip} for the points fallback (off = table)
}


def cfg_from(node):
    """Config dict from an OmegaConf node, filling anything unset from DEFAULTS."""
    cfg = dict(DEFAULTS)
    if node is not None:
        for k in DEFAULTS:
            if k in node:
                v = node[k]
                cfg[k] = dict(v) if k == "points_fit" else v
    cfg["points_fit"] = {k: (list(v) if k == "extent_pct" else v)
                         for k, v in dict(cfg["points_fit"]).items()}
    return cfg


# ---- point fit (the 7-DoF box fitted to an object.s points) ----
def estimate_robust_bbox(
    pts: torch.Tensor, voxel_size: float = 0.1, thresh: float = 3.5):
    """
    Estimates a robust bounding box for a noisy, unevenly distributed point cloud.
    
    Parameters:
    -----------
    pts : torch.Tensor
        Input point cloud of shape (N, 3). Can be on CPU or GPU.
    voxel_size : float
        The size of the grid voxels. Adjust based on your data's scale.
    thresh : float
        The MAD threshold multiplier. Higher values keep more outliers; 
        3.0 to 3.5 is standard for identifying extreme anomalies.
        
    Returns:
    --------
    bbox_min : torch.Tensor
        The (3,) minimum coordinates of the robust bounding box.
    bbox_max : torch.Tensor
        The (3,) maximum coordinates of the robust bounding box.
    """
    if pts.shape[0] == 0:
        raise ValueError("Input point cloud is empty.")
        
    # Step 1: Quantize points into integer voxel coordinates
    # This acts as our "hash map" without needing explicit dictionary overhead.
    voxel_indices = torch.floor(pts / voxel_size).to(torch.long)
    
    # Step 2: Extract unique voxels (Density Normalization)
    # This collapses thousands of points in a dense cluster into a single voxel coordinate,
    # ensuring dense and sparse regions carry equal weight in our global statistics.
    unique_voxels = torch.unique(voxel_indices, dim=0).float()
    
    # Step 3: Compute Median Absolute Deviation (MAD) on the unique voxels
    # We calculate medians along each axis (X, Y, Z) independently.
    medians = torch.median(unique_voxels, dim=0).values
    
    # Absolute deviations from the median
    abs_deviations = torch.abs(unique_voxels - medians)
    
    # Median of the absolute deviations (MAD)
    mads = torch.median(abs_deviations, dim=0).values
    
    # Add a tiny epsilon to prevent division by zero in case of perfectly flat data
    mads = torch.clamp(mads, min=1e-6)
    
    # Step 4: Filter out outlier voxels using the modified Z-score logic
    # Standard constant 0.6745 scales MAD to resemble standard deviation
    z_scores = 0.6745 * abs_deviations / mads
    inlier_mask = torch.all(z_scores <= thresh, dim=1)
    
    inlier_voxels = unique_voxels[inlier_mask]
    
    # Fallback: If everything was aggressively filtered, revert to unfiltered unique voxels
    if inlier_voxels.shape[0] == 0:
        inlier_voxels = unique_voxels
        
    # Step 5: Convert the bounding voxels back to world coordinates
    # We add 1 to the max voxel because floor truncation cuts off the upper boundary.
    min_voxel = torch.min(inlier_voxels, dim=0).values
    max_voxel = torch.max(inlier_voxels, dim=0).values + 1.0
    
    bbox_min = min_voxel * voxel_size
    bbox_max = max_voxel * voxel_size
    
    return bbox_min, bbox_max, inlier_voxels*voxel_size


def robust_3dbox_from_pts_7dof_minimal(pts, voxel_size=0.03, mad_k=3.5, extent_pct=(1, 99)):
    #First filter out all NAN points
    pts = pts[~torch.isnan(pts).any(dim=1)]
    if pts.shape[0] < 4:
        raise ValueError("Not enough valid points to estimate a bounding box.")
    _, _, inlier_voxels = estimate_robust_bbox(pts, voxel_size=voxel_size, thresh=mad_k)
    pc = inlier_voxels.cpu().numpy()  # (N, 3)
    xy = pc[:, :2]
    xy_mean = xy.mean(axis=0)
    xy_c = xy - xy_mean
    z_vals = pc[:, 2]

    # ── Step 2: Extract Candidate Angles via 2D Convex Hull ─────────────────
    # A minimum area enclosing box is guaranteed to align with an edge of the convex hull.
    try:
        hull = ConvexHull(xy_c)
        hull_pts = xy_c[hull.vertices]

        # Compute the vectors along the hull edges
        edges = hull_pts[1:] - hull_pts[:-1]
        edges = np.vstack([edges, hull_pts[0] - hull_pts[-1]]) # Close the loop

        # Get unique candidate angles relative to the X-axis
        candidate_angles = np.arctan2(edges[:, 1], edges[:, 0])
        candidate_angles = np.unique(candidate_angles % (np.pi / 2))
    except QhullError:
        # xy_c's inlier voxels are collinear or coincide in the xy-plane (e.g. a thin sliver of
        # an object, or too few surviving voxels) -- no 2D hull exists, so there's no edge angle
        # to align to. Fall back to a single axis-aligned candidate.
        candidate_angles = np.array([0.0])

    # ── Step 3: Find the Angle Minimizing the Bounding Area ─────────────────
    lo, hi = extent_pct
    best_yaw = 0.0
    min_area = float('inf')
    best_metrics = None

    for alpha in candidate_angles:
        # Rotation matrix: world coordinates -> yaw-aligned box coordinates
        cos_a, sin_a = np.cos(-alpha), np.sin(-alpha)
        R_cand = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        
        # Rotate the 2D point cloud distribution
        ext_xy_cand = (R_cand @ xy_c.T).T
        
        # Calculate localized boundaries using specified percentiles
        x_lo, x_hi = np.percentile(ext_xy_cand[:, 0], lo), np.percentile(ext_xy_cand[:, 0], hi)
        y_lo, y_hi = np.percentile(ext_xy_cand[:, 1], lo), np.percentile(ext_xy_cand[:, 1], hi)
        
        area = (x_hi - x_lo) * (y_hi - y_lo)
        
        if area < min_area:
            min_area = area
            best_yaw = alpha
            best_metrics = (x_lo, x_hi, y_lo, y_hi)

    yaw = float(best_yaw)
    x_lo, x_hi, y_lo, y_hi = best_metrics

    # ── Step 4: Resolve Final 3D Dimensions and Central Geometries ──────────
    z_lo, z_hi = np.percentile(z_vals, lo), np.percentile(z_vals, hi)

    l = float(x_hi - x_lo)
    w = float(y_hi - y_lo)
    h = float(z_hi - z_lo)
    extents = np.array([l, w, h], dtype=np.float32)

    # Reconstruct the 2D box center and rotate back to world space
    cos_y, sin_y = np.cos(-yaw), np.sin(-yaw)
    R_world_to_aligned = np.array([[cos_y, -sin_y], [sin_y, cos_y]])
    
    center_xy_local = np.array([(x_lo + x_hi) / 2, (y_lo + y_hi) / 2])
    center_xy_world = R_world_to_aligned.T @ center_xy_local + xy_mean
    
    centroid = np.array([center_xy_world[0], center_xy_world[1], (z_lo + z_hi) / 2], dtype=np.float32)

    # ── Step 5: Construct Unified Output Matrix ─────────────────────────────
    # Standard 7-DoF system axes definitions
    axes = np.array([
        [ np.cos(yaw), np.sin(yaw), 0.],   # Row 0: Length directional vector
        [-np.sin(yaw), np.cos(yaw), 0.],   # Row 1: Width directional vector
        [0.,           0.,          1.],   # Row 2: Vertical Height vector (Z-up)
    ], dtype=np.float32)

    # Synthesize bounding box corner configurations
    signs = np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                      [ 1,-1,-1],[ 1,-1,1],[ 1,1,-1],[ 1,1,1]], dtype=np.float32)
    corners = centroid + (signs * (extents / 2)) @ axes

    return {
        'centroid': centroid,
        'axes':     axes,
        'extents':  extents,
        'corners':  corners,
        # 'yaw':      yaw,
        'min':      corners.min(axis=0),
        'max':      corners.max(axis=0),
    }
