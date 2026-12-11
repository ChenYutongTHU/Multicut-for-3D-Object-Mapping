"""Stage 1: frames -> camera poses + a dense point map per frame, in metric scale, gravity up.

    VGGT-Omega (windows of 160 frames, Sim(3)-stitched)  ->  GeoCalib gravity  ->  RoMa matches + bundle adjustment
      ->  Pi3X conditioned on the BA cameras  ->  the Pi3X grid (518 px wide) the association network expects

Every frame is a keyframe (no keyframe selection: in-the-wild inputs are short clips / photo sets).
The `recon` dict format:
    points (N,H,W,3) world points, points_conf (N,H,W) = 1 + exp(logit), images (N,H,W,3) in [0,1], frame_indices (N,),
    cameras {H, W, intrinsics (N,3,3), w2c (N,3,4), c2w (N,4,4)}, frame_valid (N,) bool (False = BA camera unreliable).
"""
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

from .geometry import (build_pred_gravity_aligned_sim3, closed_form_inverse_se3, transform_extrinsics_sim3d,
                       transform_points_sim3d, umeyama_alignment, unproject_depth_map_to_point_map_torch)

logger = logging.getLogger(__name__)


# ============================================================================================================ backbones
class Backbone(torch.nn.Module):
    """VGGT-Omega or Pi3X (input frames in [0, 1], outputs as the `recon` dict expects)."""

    def __init__(self, model, ckpt, input_poses=False):
        super().__init__()
        self.kind, self.input_poses = model, input_poses
        if model == 'vggt-omega':
            from vggt_omega.models import VGGTOmega
            self.model = VGGTOmega().eval()
            self.model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
        elif model == 'pi3x':
            from pi3.models.pi3x import Pi3X
            from safetensors.torch import load_file
            self.model = Pi3X()
            self.model.load_state_dict(load_file(ckpt), strict=False)
        else:
            raise ValueError(model)
        self.model.eval()

    @staticmethod
    def preprocess_pi3x(images, output_width=518):
        """(N,H,W,3) in [0,1] -> 518 wide, height a multiple of 14 (aspect kept)."""
        _, h, w, _ = images.shape
        if w == output_width and h % 14 == 0:
            return images
        out_h = round(output_width * h / w / 14) * 14
        return F.interpolate(images.permute(0, 3, 1, 2), size=(out_h, output_width), mode='bilinear',
                             align_corners=False).permute(0, 2, 3, 1)

    @staticmethod
    def preprocess_vggt_omega(images):
        from vggt_omega.utils.load_fn import _balanced_target_shape
        _, h, w, _ = images.shape
        th, tw = _balanced_target_shape(h / w, 512, 16)
        return F.interpolate(images.permute(0, 3, 1, 2), size=(th, tw), mode='bicubic', align_corners=False
                             ).clamp(0, 1).permute(0, 2, 3, 1)

    def forward(self, images, preprocessed=False, gt_dict=None):
        out = {}
        device = images.device
        if self.kind == 'vggt-omega':
            images_ff = images if preprocessed else self.preprocess_vggt_omega(images)
            out['images_ff'] = images_ff
            with torch.no_grad():   # not inference_mode: the stitching modifies the outputs in place
                pred = self.model(images_ff.permute(0, 3, 1, 2).to(device))
            from vggt_omega.utils.pose_enc import encoding_to_camera
            extr, intr = encoding_to_camera(pred['pose_enc'], pred['images'].shape[-2:])
            out['extrinsics'] = extr[0].float()
            out['intrinsics'] = intr[0].float().clone()
            # VGGT-Omega's principal point is (W/2, H/2) (pixel centre at 0.5); ours has pixel centres at integers
            out['intrinsics'][..., 0, 2] -= 0.5
            out['intrinsics'][..., 1, 2] -= 0.5
            depth = pred['depth']
            B, N, H, W = depth.shape[:4]
            out['points'] = unproject_depth_map_to_point_map_torch(
                depth_map=depth.view(-1, H, W), extrinsics_cam=out['extrinsics'].view(-1, 3, 4),
                intrinsics_cam=out['intrinsics'].view(-1, 3, 3)).view(B, N, H, W, 3)[0]
            out['points_conf'] = pred['depth_conf'][0]
            return out
        # Pi3X
        images_ff = images if preprocessed else self.preprocess_pi3x(images).to(device)
        out['images_ff'] = images_ff
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        K_in = P_in = None
        if self.input_poses:   # condition on given cameras (COLMAP-style principal point for Pi3X's input)
            K_in = gt_dict['intrinsics'].clone()
            K_in[..., 1, 2] += 0.5
            K_in[..., 0, 2] += 0.5
            K_in = K_in.unsqueeze(0)
            P_in = torch.eye(4, device=device)[None].repeat(images_ff.shape[0], 1, 1)
            P_in[:, :3, :4] = closed_form_inverse_se3(gt_dict['extrinsics'].clone())[:, :3, :4]   # c2w
            P_in = P_in.unsqueeze(0)
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=dtype):
            res = self.model(imgs=images_ff.permute(0, 3, 1, 2).unsqueeze(0), intrinsics=K_in, poses=P_in)
        from moge.utils.geometry_torch import recover_focal_shift
        hh, ww = res['local_points'].shape[-3:-1]
        focal, _ = recover_focal_shift(points=res['local_points'], mask=torch.sigmoid(res['conf'][..., 0]) > 0.1)
        f = (focal / 2 * (1 + (ww / hh) ** 2) ** 0.5) * hh
        K = torch.eye(3, device=device)[None].repeat(res['camera_poses'].shape[1], 1, 1)
        K[:, 0, 0] = f[0]
        K[:, 1, 1] = f[0]
        K[:, 0, 2] = (ww - 1) / 2
        K[:, 1, 2] = (hh - 1) / 2
        extr = closed_form_inverse_se3(res['camera_poses'].view(-1, 4, 4)).view(*res['camera_poses'].shape)
        out['extrinsics'], out['intrinsics'] = extr[0], K
        out['points'] = res['points'][0]
        out['points_conf'] = res['conf'][0, ..., 0].exp() + 1
        if 'metric' in res:
            out['metric'] = res['metric'][0]
        return out


# ===================================================================================================== 1a. feedforward
def split_to_overlapping_windows(N, window_size, overlap):
    windows = []
    for i in range(0, N, window_size - overlap):
        windows.append(np.arange(i, min(i + window_size, N)))
        if min(i + window_size, N) >= N:
            break
    return windows


def feedforward_recon(frames, cfg, device):
    """VGGT-Omega on all frames in overlapping windows; each window Sim(3)-aligned to the previous one on their overlap.
    frames: list of RGB uint8 arrays. -> recon dict (module docstring), frame_indices = 0..N-1."""
    model = Backbone('vggt-omega', cfg.vggt_omega_ckpt).to(device)
    frame_indices = torch.arange(len(frames)).to(device)
    frames0 = torch.stack([torch.from_numpy(f) / 255. for f in frames], 0).to(device)
    # cap the window's pixel count (32-bit index overflow in the heads beyond ~32.5M pixels per window)
    H0, W0 = frames0.shape[1:3]
    ff_pixels = 518 * round(518 * H0 / W0 / 14) * 14
    max_window = max(int(cfg.max_window_pixels // ff_pixels), 2)
    window_size, overlap = cfg.window_size, cfg.window_overlap
    if window_size > max_window:
        window_size, overlap = max_window, min(overlap, max_window // 3)
    windows = split_to_overlapping_windows(len(frame_indices), window_size, overlap)
    logger.info('feedforward: %d frames, %d windows of %d (overlap %d)', len(frames), len(windows), window_size, overlap)
    acc = {k: [] for k in ('points', 'points_conf', 'images', 'extrinsics', 'intrinsics', 'frame_indices')}
    anchored = None   # the previous window's last `overlap` frames, which the next window is aligned to
    for ii, win in enumerate(windows):
        res = model(images=frames0[win], preprocessed=False)
        if ii == 0:
            pts, extr, taken = res['points'], res['extrinsics'], torch.arange(len(win))
        else:
            # scale-free inlier tolerance: stitch_rel_max_error x the overlap's extent
            a_fit = anchored.reshape(-1, 3)
            max_error = cfg.stitch_rel_max_error * (a_fit - a_fit.median(0).values).norm(dim=-1).median().item()
            _, sim3 = umeyama_alignment(B=anchored.reshape(-1, 3), A=res['points'][:overlap].reshape(-1, 3), max_error=max_error)
            pts = transform_points_sim3d(sim3, res['points'].reshape(-1, 3)).reshape(res['points'].shape)
            extr = transform_extrinsics_sim3d(sim3, res['extrinsics'])
            taken = torch.arange(overlap, len(win))
        acc['images'].append(res['images_ff'][taken])
        acc['extrinsics'].append(extr[taken][:, :3, :4])
        acc['points'].append(pts[taken])
        acc['points_conf'].append(res['points_conf'][taken])
        acc['intrinsics'].append(res['intrinsics'][taken])
        acc['frame_indices'].append(frame_indices[win[taken]].reshape(-1))
        anchored = pts[-overlap:]   # the last `overlap` frames anchor the next window
    recon = {k: torch.cat(v, 0) for k, v in acc.items()}
    del model, frames0
    torch.cuda.empty_cache()
    recon['cameras'] = {'H': recon['images'].shape[1], 'W': recon['images'].shape[2], 'intrinsics': recon.pop('intrinsics'),
                        'w2c': recon['extrinsics'], 'c2w': closed_form_inverse_se3(recon.pop('extrinsics'))}
    return recon


def _robust_direction_mean(directions, n_iter=5):
    """Iteratively reweighted mean of unit vectors (outliers down-weighted by cos^2 of their angle to the mean)."""
    dirs = F.normalize(directions, dim=-1)
    mean = dirs.mean(dim=0)
    norm = mean.norm()
    mean = mean / norm if norm > 1e-8 else dirs[0].clone()
    for _ in range(n_iter):
        w = (dirs @ mean).clamp(min=0.0) ** 2
        if w.sum() < 1e-8:
            break
        mean = (dirs * w.unsqueeze(-1)).sum(dim=0) / w.sum()
        norm = mean.norm()
        if norm < 1e-8:
            break
        mean = mean / norm
    return mean


def gravity_align(recon, cfg):
    """GeoCalib on `cfg.num_images` evenly spaced frames -> up direction; rotate the scene so up = +z, centred on the mean
    camera position. In place. If GeoCalib fails, the scene is left as is and a warning says so."""
    from geocalib import GeoCalib
    images = recon['images']
    N = images.shape[0]
    frame_ids = np.linspace(0, N - 1, min(cfg.num_images, N), dtype=int).tolist()
    try:
        model = GeoCalib(weights=cfg.weights).to(images.device)
        ups = []
        with torch.no_grad():
            for i in frame_ids:
                out = model.calibrate(images[i].permute(2, 0, 1).float(), shared_intrinsics=False)
                ups.append(recon['cameras']['c2w'][i].cpu()[:3, :3] @ out['gravity'].vec3d.reshape(3).cpu())
        del model
        torch.cuda.empty_cache()
        up = _robust_direction_mean(torch.stack(ups, 0))
        sim3 = torch.from_numpy(build_pred_gravity_aligned_sim3((up * -1).numpy())).to(images.device)
        sim3[:3, 3] += -recon['cameras']['c2w'][:, :3, 3].mean(dim=0)
        recon['cameras']['w2c'] = transform_extrinsics_sim3d(sim3, recon['cameras']['w2c'])
        recon['cameras']['c2w'] = closed_form_inverse_se3(recon['cameras']['w2c'])
        recon['points'] = transform_points_sim3d(sim3, recon['points'])
        logger.info('gravity: up %s from %d frames', np.round(up.tolist(), 3).tolist(), len(ups))
    except Exception as e:   # continue without alignment; say so loudly
        logger.warning('GeoCalib gravity alignment FAILED (%s): the scene keeps the backbone frame (z is not up)', e)
    return recon


# ============================================================================================================== 1b. BA
def _apply_nms(score, size):
    """One True per non-overlapping size x size block, at the block's max score."""
    H, W = score.shape
    padded = F.pad(score, (0, (-W) % size, 0, (-H) % size), value=-torch.inf)
    Hp, Wp = padded.shape
    _, idx = F.max_pool2d(padded[None, None], kernel_size=size, stride=size, return_indices=True)
    sel = torch.zeros(Hp * Wp, dtype=torch.bool, device=score.device)
    sel[idx.reshape(-1)] = True
    return sel.reshape(Hp, Wp)[:H, :W]


def _sample_submask(A, M):
    """M random True entries of mask A (without replacement)."""
    true_idx = A.flatten().nonzero().flatten()
    pick = true_idx[torch.randperm(len(true_idx))[:min(M, len(true_idx))]]
    B = torch.zeros_like(A, dtype=torch.bool)
    B.view(-1)[pick] = True
    return B


class _PerImageCache:
    """Encode each image once with RoMa's per-image feature module instead of once per pair (bit-identical results)."""

    def __init__(self, module):
        self.module, self.forward, self.cache, self.queue = module, module.forward, {}, []
        self.module.forward = self

    def __call__(self, x):
        ids = self.queue.pop(0)
        keys = [(k, tuple(x.shape[-2:])) for k in ids]
        new = {k: i for i, k in enumerate(keys) if k not in self.cache}
        if new:
            out = self.forward(x[list(new.values())])
            for j, k in enumerate(new):
                self.cache[k] = {n: t[j:j + 1] for n, t in out.items()} if isinstance(out, dict) else [t[j:j + 1] for t in out]
        first = self.cache[keys[0]]
        if isinstance(first, dict):
            return {n: torch.cat([self.cache[k][n] for k in keys]) for n in first}
        return [torch.cat([self.cache[k][n] for k in keys]) for n in range(len(first))]

    def remove(self):
        del self.module.forward


def dense_matches(model, images, pairs, batch_size, output_resolution='matcher'):
    """RoMa dense matches for every pair. -> per pair {'matches', 'confidences', 'cycle_error'}, each [2, ...]:
    [0] = A->B, [1] = B->A, at the matcher's resolution ('native': the images' resolution), on the CPU."""
    from .matcher import match_dense
    keys = ('matches', 'confidences', 'cycle_error')
    results = [None] * len(pairs)
    cache = _PerImageCache(model.f)
    for b in range(0, len(pairs), batch_size):
        pb = pairs[b:b + batch_size]
        im1 = images[pb[:, 0]].permute(0, 3, 1, 2).to(model.device)
        im2 = images[pb[:, 1]].permute(0, 3, 1, 2).to(model.device)
        cache.queue = [pb[:, 0].tolist(), pb[:, 1].tolist()]
        with torch.no_grad():
            new = match_dense(model, im1, im2, batch_size=len(pb), output_resolution=output_resolution)
        for ii in range(len(pb)):
            results[b + ii] = {k: new[k][ii][[1, 0], [0, 1]].to('cpu') for k in keys}
    cache.remove()
    return results


def bundle_adjust(frames, recon, cfg, device, out_dir):
    """Exhaustive RoMa matching, star-shaped tracks (cycle-consistent, confident, non-sky), COLMAP bundle adjustment of the
    poses (focal fixed). -> {'cameras': {w2c, c2w, fovX, fovY}, 'frame_indices', 'num_obs' (per frame: BA observations)},
    or None when too few frames have tracks. COLMAP pre / post-BA models are written to out_dir/colmap/{pre_ba,post_ba}."""
    import pycolmap
    from .matcher import init_roma_matcher
    from .colmap_io import batch_torch_matrix_to_pycolmap
    bc = cfg.ba
    N = len(frames)
    frame_indices = recon['frame_indices'].tolist()
    images = (torch.from_numpy(np.stack(frames, 0)).float() / 255.0).to(device)
    pairs = torch.tensor([(i, j) for i in range(N) for j in range(i + 1, N)], dtype=torch.long, device=device)
    matcher = init_roma_matcher(device=device, setting=cfg.matcher_setting, channels_last=True, bn_fold=False)
    matches = dense_matches(matcher, images, pairs, cfg.match_batch_size)
    del matcher
    m_h, m_w = matches[0]['matches'].shape[-3:-1]

    torch.manual_seed(cfg.seed)   # _sample_submask picks tracks at random
    pts_m = F.interpolate(recon['points'].permute(0, 3, 1, 2), size=(m_h, m_w), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
    rgb_m = F.interpolate(images.permute(0, 3, 1, 2), size=(m_h, m_w), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
    # no track rooted at a sky pixel: far points fix no camera position (conf = 1 + exp(logit))
    logit_m = F.interpolate(torch.log((recon['points_conf'].float() - 1).clamp_min(1e-6))[:, None], size=(m_h, m_w),
                            mode='bilinear', align_corners=False)[:, 0].to(device)
    nonsky = logit_m >= cfg.sky_logit_thr
    tracks, pts3d, rgbs, n_tracks = [], [], [], [0] * N
    for f in range(N):
        inv = torch.nonzero((pairs == f).max(dim=1).values).reshape(-1)
        if len(inv) == 0:
            continue
        inv_pairs = pairs[(pairs == f).max(axis=1).values]
        others = inv_pairs[inv_pairs != f]
        is_src = inv_pairs[:, 0] == f
        u2 = (is_src == False).int().cpu()   # noqa: E712  (slot of the matches from f's side)
        xy = torch.stack([matches[g]['matches'][s] for g, s in zip(inv, u2)], 0).to(device)
        cyc = torch.stack([matches[g]['cycle_error'][s] for g, s in zip(inv, u2)], 0).to(device)
        cnf = torch.stack([matches[g]['confidences'][s] for g, s in zip(inv, u2)], 0).to(device)
        ok = (cyc < bc.cycle_err_thresh) & (cnf > bc.score_thresh) & nonsky[f][None]
        tlen = ok.sum(dim=0)
        tcyc = (cyc * ok.float()).sum(dim=0)
        ok = ok & (tlen[None] >= bc.min_track_len)
        cand = _apply_nms(tlen * 100000 - tcyc, bc.nms_size) & ok.max(dim=0).values
        sel = _sample_submask(cand, bc.num_tracks_per_edge)
        if sel.sum() == 0:
            continue
        ys, xs = sel.nonzero().T
        p_f, c_f = pts_m[f, ys, xs].cpu().numpy(), (rgb_m[f, ys, xs].cpu().numpy() * 255).astype(np.uint8)
        v_f, xy_f, o_np = ok[:, ys, xs].cpu().numpy(), xy[:, ys, xs].cpu().numpy(), others.cpu().numpy()
        for k, (y, x) in enumerate(zip(ys.tolist(), xs.tolist())):
            track = [np.array([x + 0.5, y + 0.5, f])]
            pts3d.append(p_f[k])
            rgbs.append(c_f[k])
            for p in np.nonzero(v_f[:, k])[0]:
                track.append(np.array([float(xy_f[p, k, 0]) + 0.5, float(xy_f[p, k, 1]) + 0.5, int(o_np[p])]))
            tracks.append(track)
        n_tracks[f] = int(sel.sum())
    if (torch.tensor(n_tracks) > bc.min_valid_imgs_ratio).float().mean().item() < bc.min_valid_imgs_ratio:
        logger.warning('BA skipped: too few frames have tracks (%s)', n_tracks)
        return None

    K0 = recon['cameras']['intrinsics'].clone()
    K0[:, 0, :] *= m_w / recon['cameras']['W']
    K0[:, 1, :] *= m_h / recon['cameras']['H']
    rec = batch_torch_matrix_to_pycolmap(points3d=pts3d, tracks=tracks, extrinsics=recon['cameras']['w2c'].clone()[:, :3, :4],
                                         intrinsics=K0, image_size=[m_w, m_h], rgbs=rgbs, frame_names=[f'{i:06d}' for i in frame_indices],
                                         camera_type='PINHOLE', shared_camera=bc.get('shared_camera', False))
    pre, post = os.path.join(out_dir, 'colmap', 'pre_ba'), os.path.join(out_dir, 'colmap', 'post_ba')
    os.makedirs(pre, exist_ok=True)
    os.makedirs(post, exist_ok=True)
    rec.write(pre)
    opts = pycolmap.BundleAdjustmentOptions(loss_function_type=pycolmap.LossFunctionType.CAUCHY,
                                            loss_function_scale=bc.loss_function_scale, refine_focal_length=False)
    ba_cfg = pycolmap.BundleAdjustmentConfig()
    for img_id in rec.images.keys():
        ba_cfg.add_image(img_id)
    pycolmap.create_default_bundle_adjuster(opts, ba_cfg, rec).solve()
    rec.write(post)

    out = {'cameras': {'w2c': torch.zeros_like(recon['cameras']['w2c'])[:, :3, :4], 'c2w': torch.zeros_like(recon['cameras']['w2c']),
                       'fovX': torch.zeros((N,), device=device), 'fovY': torch.zeros((N,), device=device)},
           'frame_indices': recon['frame_indices']}
    for i in range(1, N + 1):
        cam = rec.cameras[rec.images[i].camera_id]
        fx, fy = cam.params[:2]
        out['cameras']['fovX'][i - 1] = 2 * np.arctan(cam.width / (2 * fx))
        out['cameras']['fovY'][i - 1] = 2 * np.arctan(cam.height / (2 * fy))
        w2c = torch.from_numpy(rec.images[i].cam_from_world().matrix()).to(device).float()[:3, :4]
        out['cameras']['w2c'][i - 1] = w2c
        out['cameras']['c2w'][i - 1] = closed_form_inverse_se3(w2c)[:3, :4]
    out['num_obs'] = [int(rec.images[i].num_points3D) for i in range(1, N + 1)]
    return out


# ================================================================================================ 1c. BA-conditioned Pi3X
def _c2w_of(w2c):
    """(N,3|4,4) world-to-camera -> (N,4,4) camera-to-world, float64 numpy."""
    c2w = closed_form_inverse_se3(torch.as_tensor(w2c).detach().cpu().double()[:, :3, :4]).numpy()
    if c2w.shape[-2] == 3:
        c2w = np.concatenate([c2w, np.tile([[[0, 0, 0, 1.]]], (len(c2w), 1, 1))], 1)
    return c2w


def _umeyama(src, dst):
    """Least-squares similarity dst ~ s R src + t. src, dst (N, 3) -> (s, R, t)."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / xs.var(0).sum())
    return s, R, mu_d - s * R @ mu_s


def _ransac_sim3(src, dst, tol=0.05, iters=2000, seed=0):
    """dst ~ s R src + t from camera centres: RANSAC over 3-point samples, refit on the inliers."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(iters):
        idx = rng.choice(len(src), 3, replace=False)
        s, R, t = _umeyama(src[idx], dst[idx])
        inl = np.linalg.norm(s * src @ R.T + t - dst, axis=1) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best.sum() < 3:
        best = np.ones(len(src), bool)
    s, R, t = _umeyama(src[best], dst[best])
    return s, R, t


def _subset(rec, keep):
    idx = torch.from_numpy(np.nonzero(keep)[0])
    pick = lambda v: v[idx.to(v.device)] if torch.is_tensor(v) and v.ndim and len(v) == len(keep) else v
    out = {k: pick(v) for k, v in rec.items() if k != 'cameras'}
    out['cameras'] = {k: pick(v) for k, v in rec['cameras'].items()}
    return out


def conditioned_pi3x(kf, ba, cfg, device):
    """Pi3X on the frames of `kf` given the BA cameras of `ba`, in windows of cfg.window (seed fixed per window: Pi3X draws a
    random pose-scale augmentation at inference). Its depth is placed with the BA cameras, scale from one Sim(3) per window."""
    imgs = kf['images'].detach().cpu().float()
    imgs = imgs / 255. if imgs.max() > 1.5 else imgs
    N, H, W = imgs.shape[:3]
    K = kf['cameras']['intrinsics'].detach().cpu().double().clone()   # principal point of the backbone (BA keeps it)
    K[:, 0, 0] = W / (2 * torch.tan(torch.as_tensor(ba['cameras']['fovX']).detach().cpu().double() / 2))
    K[:, 1, 1] = H / (2 * torch.tan(torch.as_tensor(ba['cameras']['fovY']).detach().cpu().double() / 2))
    w2c_ba = torch.as_tensor(ba['cameras']['w2c']).detach().cpu().double()[:, :3, :4]
    c2w_ba = _c2w_of(w2c_ba)
    # VGGT-Omega frames (multiples of 16): Pi3X runs at its own size (518 wide, multiples of 14), intrinsics scaled
    H2, W2 = H, W
    if H % 14 or W % 14:
        W2 = 518
        H2 = round(518 * H / W / 14) * 14
    K2 = K.clone()
    K2[:, 0, 0] *= W2 / W
    K2[:, 1, 1] *= H2 / H
    K2[:, 0, 2] = (K[:, 0, 2] + 0.5) * W2 / W - 0.5
    K2[:, 1, 2] = (K[:, 1, 2] + 0.5) * H2 / H - 0.5
    resize = lambda x, mode: F.interpolate(x, size=(H2, W2) if x.shape[-1] == W else (H, W), mode=mode,
                                           align_corners=False if mode != 'nearest' else None)
    starts = list(range(0, N, cfg.window))
    if len(starts) > 1 and N - starts[-1] < 2:   # Pi3X needs >= 2 posed frames per window
        starts.pop()
    bounds = [(a, starts[i + 1] if i + 1 < len(starts) else N) for i, a in enumerate(starts)]
    pts, conf, scales = torch.zeros((N, H, W, 3)), torch.zeros((N, H, W)), []
    model = Backbone('pi3x', cfg.pi3x_ckpt, input_poses=True).to(device)
    for a, b in bounds:
        torch.manual_seed(cfg.seed)
        im = imgs[a:b] if (H2, W2) == (H, W) else resize(imgs[a:b].permute(0, 3, 1, 2), 'bilinear').permute(0, 2, 3, 1)
        res = model(im.to(device), preprocessed=True,
                    gt_dict={'extrinsics': w2c_ba[a:b].float().to(device), 'intrinsics': K2[a:b].float().to(device)})
        if (H2, W2) != (H, W):
            res['points'] = resize(res['points'].detach().float().cpu().permute(0, 3, 1, 2), 'bilinear').permute(0, 2, 3, 1)
            res['points_conf'] = resize(res['points_conf'].detach().float().cpu()[:, None], 'bilinear')[:, 0]
        c_out = _c2w_of(res['extrinsics'].detach().cpu())
        s, R, t = _umeyama(c_out[:, :3, 3], c2w_ba[a:b, :3, 3])
        scales.append(float(s))   # BA units per Pi3X (metric) unit in this window
        P = res['points'].detach().double().cpu().numpy()
        loc = np.einsum('nji,nhwj->nhwi', c_out[:, :3, :3], P - c_out[:, None, None, :3, 3])
        pts[a:b] = torch.from_numpy(s * np.einsum('nij,nhwj->nhwi', c2w_ba[a:b, :3, :3], loc) + c2w_ba[a:b, None, None, :3, 3]).float()
        conf[a:b] = res['points_conf'].detach().float().cpu()
    del model
    torch.cuda.empty_cache()
    return {'points': pts, 'points_conf': conf, 'c2w': c2w_ba, 'K': K.float(), 'window_scale': scales}


def _assemble(kf, c2w_ba, valid, cond):
    """All frames: valid = conditioned Pi3X + BA cameras; invalid = points_conf 0 + the backbone camera moved into the BA frame."""
    c_pi = _c2w_of(kf['cameras']['w2c'])
    s, R, t = _ransac_sim3(c_pi[valid, :3, 3], c2w_ba[valid, :3, 3])
    c2w = c_pi.copy()
    c2w[:, :3, :3] = R @ c_pi[:, :3, :3]
    c2w[:, :3, 3] = s * c_pi[:, :3, 3] @ R.T + t
    points = torch.from_numpy((s * kf['points'].detach().cpu().double().numpy() @ R.T + t).astype(np.float32))
    S, H, W = points.shape[:3]
    conf = torch.zeros((S, H, W))
    K = kf['cameras']['intrinsics'].detach().cpu().float().clone()
    vi = torch.from_numpy(np.nonzero(valid)[0])
    points[vi], conf[vi] = cond['points'], cond['points_conf']
    c2w[valid], K[vi] = cond['c2w'], cond['K']
    c2w_t = torch.from_numpy(c2w).float()
    return {'points': points, 'points_conf': conf, 'images': kf['images'].detach().cpu(),
            'frame_indices': kf['frame_indices'].detach().cpu().reshape(-1),
            'cameras': {'H': H, 'W': W, 'intrinsics': K, 'c2w': c2w_t, 'w2c': torch.linalg.inv(c2w_t)[:, :3, :4]},
            'frame_valid': torch.from_numpy(np.asarray(valid, bool))}


def ba_conditioned(frames, kf, cfg, device, out_dir):
    """BA -> frames whose BA camera rests on < cfg.flag_min_obs observations are invalid -> Pi3X conditioned on the valid BA
    cameras -> the scene rescaled to Pi3X's metric scale. Falls back to the plain backbone recon (all valid) when BA fails."""
    recon_dev = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in kf.items() if k != 'cameras'}
    recon_dev['cameras'] = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in kf['cameras'].items()}
    N = len(kf['frame_indices'])
    if cfg.ba.get('enabled', True):
        ba = bundle_adjust(frames, recon_dev, cfg, device, out_dir)
    else:   # Dec 1: no BA, Pi3X conditioned on the VGGT-Omega cameras (BA broke the Panoptic dome cameras)
        logger.info('BA off (recon.ba.enabled = false): Pi3X conditioned on the VGGT-Omega cameras')
        Hk, Wk = kf['images'].shape[1:3]
        Kk = kf['cameras']['intrinsics'].double()
        ba = {'cameras': {'w2c': kf['cameras']['w2c'], 'fovX': 2 * torch.atan(Wk / (2 * Kk[:, 0, 0])),
                          'fovY': 2 * torch.atan(Hk / (2 * Kk[:, 1, 1]))},
              'num_obs': [cfg.flag_min_obs] * N}
    info = {'n_frames': N}
    if ba is None:
        logger.warning('BA failed (too few tracks): keeping the plain VGGT-Omega reconstruction')
        return {**kf, 'frame_valid': torch.ones(N, dtype=torch.bool)}, {**info, 'ba': 'skipped'}
    ba = {'cameras': {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in ba['cameras'].items()},
          'frame_indices': kf['frame_indices'], 'num_obs': ba['num_obs']}
    c2w_ba = _c2w_of(ba['cameras']['w2c'])
    valid = ~(np.asarray(ba['num_obs']) < cfg.flag_min_obs)
    if valid.sum() < 3:
        logger.warning('BA: only %d frames with enough observations: keeping the plain VGGT-Omega reconstruction', valid.sum())
        return {**kf, 'frame_valid': torch.ones(N, dtype=torch.bool)}, {**info, 'ba': 'rejected'}
    cond = conditioned_pi3x(_subset(kf, valid), _subset(ba, valid), cfg, device)
    final = _assemble(kf, c2w_ba, valid, cond)
    to_pi3x = 1.0 / float(np.median(cond['window_scale']))   # VGGT-Omega units -> Pi3X's metric scale
    final['points'] = final['points'] * to_pi3x
    c2w_f = final['cameras']['c2w'].clone()
    c2w_f[:, :3, 3] *= to_pi3x
    final['cameras']['c2w'], final['cameras']['w2c'] = c2w_f, torch.linalg.inv(c2w_f)[:, :3, :4]
    info.update(ba='ok', num_obs=[int(x) for x in ba['num_obs']], invalid_frames=[int(i) for i in np.nonzero(~valid)[0]],
                scale_to_pi3x=to_pi3x)
    logger.info('BA-conditioned Pi3X: %d / %d frames valid, x%.4g to metric', int(valid.sum()), N, to_pi3x)
    return final, info


# ======================================================================================================= 1d. Pi3X grid
def to_pi3x_grid(r):
    """The recon on the association network's grid: 518 wide, height round(518 H/W / 14) * 14 (VGGT-Omega 448x592 ->
    392x518). points / conf nearest-exact (every stored point is a predicted one), images bilinear, intrinsics per axis."""
    cams = r['cameras']
    H0, W0 = cams['H'], cams['W']
    W1, H1 = 518, max(14, round(518 * H0 / W0 / 14) * 14)
    K = cams['intrinsics'].clone()
    K[:, 0] *= W1 / W0
    K[:, 1] *= H1 / H0
    return {'points': F.interpolate(r['points'].permute(0, 3, 1, 2), size=(H1, W1), mode='nearest-exact').permute(0, 2, 3, 1).contiguous(),
            'points_conf': F.interpolate(r['points_conf'][:, None], size=(H1, W1), mode='nearest-exact')[:, 0].contiguous(),
            'images': F.interpolate(r['images'].permute(0, 3, 1, 2), size=(H1, W1), mode='bilinear', antialias=True,
                                    align_corners=False).clamp(0, 1).permute(0, 2, 3, 1).contiguous(),
            'frame_indices': r['frame_indices'], 'cameras': {**cams, 'H': H1, 'W': W1, 'intrinsics': K},
            **({'frame_valid': r['frame_valid']} if 'frame_valid' in r else {})}


def write_halfres(recon, out_dir, stride=2):
    """Every 2nd pixel of points / conf as float16 .npy + meta.pt (the association network's geometry input)."""
    points, conf, cams = recon['points'], recon['points_conf'], recon['cameras']
    T, H, W, _ = points.shape
    os.makedirs(out_dir, exist_ok=True)
    for name, x in (('points', points[:, ::stride, ::stride]), ('conf', conf[:, ::stride, ::stride])):
        np.save(os.path.join(out_dir, f'{name}.npy'), x.numpy().astype(np.float16))
    c2w = cams['c2w'].float()
    if c2w.shape[-2] == 3:
        c2w = torch.cat([c2w, torch.tensor([0, 0, 0, 1.0]).expand(T, 1, 4)], dim=1)
    K_norm = torch.diag(torch.tensor([1 / cams['W'], 1 / cams['H'], 1.0])) @ cams['intrinsics'].float()
    torch.save({'frame_indices': recon['frame_indices'].long(), 'c2w': c2w, 'K_norm': K_norm,
                'H': H // stride + (H % stride > 0), 'W': W // stride + (W % stride > 0), 'stride': stride},
               os.path.join(out_dir, 'meta.pt'))


def plane_level(recon, cfg):
    """recon.gravity = plane: up = the normal of the dominant plane of the scene's own points (a table seen from above, a
    floor), for scenes where GeoCalib has no vertical cues (top-down views). RANSAC over cfg.num_samples confident points
    (conf > 1.05, fixed seed), inlier distance cfg.inlier_rel x the points' median spread, normal refit on the inliers and
    oriented towards the cameras; the scene is rotated about the origin so that normal becomes +z (the smallest rotation,
    so GeoCalib's heading is kept). In place; recon['plane_up_R'] = the rotation. -> (recon, info dict)."""
    rng = np.random.default_rng(cfg.seed)
    P = recon['points'].reshape(-1, 3).numpy(); C = recon['points_conf'].reshape(-1).numpy()
    P = P[C > 1.05]
    P = P[rng.choice(len(P), min(cfg.num_samples, len(P)), replace=False)]
    thr = cfg.inlier_rel * np.median(np.linalg.norm(P - np.median(P, 0), axis=1))
    best = (0, None)
    for _ in range(cfg.ransac_iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a); nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn; inl = np.abs((P - a) @ n) < thr
        if inl.sum() > best[0]:
            best = (inl.sum(), (n, inl))
    n, inl = best[1]
    n = np.linalg.svd(P[inl] - P[inl].mean(0), full_matrices=False)[2][-1]          # refit on the inliers
    cams = recon['cameras']['c2w'][:, :3, 3].numpy()
    if np.median((cams - P[inl].mean(0)) @ n) < 0:                                   # the cameras are above the plane
        n = -n
    z = np.array([0, 0, 1.]); v = np.cross(n, z); s, c = np.linalg.norm(v), n @ z
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + K + K @ K * ((1 - c) / s ** 2) if s > 1e-8 else np.eye(3)
    Rt = torch.from_numpy(R).float()
    recon['points'] = recon['points'] @ Rt.T
    c2w = recon['cameras']['c2w'].clone(); c2w[:, :3, :] = Rt @ c2w[:, :3, :]
    recon['cameras']['c2w'] = c2w; recon['cameras']['w2c'] = torch.linalg.inv(c2w)[:, :3, :]
    recon['plane_up_R'] = Rt
    info = {'inlier_share': round(float(inl.mean()), 4), 'up_before': np.round(n, 4).tolist(),
            'angle_deg': round(float(np.degrees(np.arccos(min(1.0, abs(n[2]))))), 2)}
    logger.info('gravity (plane): dominant plane holds %.0f%% of the points, up tilted by %.1f deg from GeoCalib\'s',
                100 * info['inlier_share'], info['angle_deg'])
    return recon, info


# ============================================================================================================= LoopMap
def loopmap_recon(paths, cfg, device):
    """recon.method = loopmap: LoopMap (facebookresearch/loopmap; adaptive stopping, all frames in one pass) gives the
    cameras and a z-depth per frame at an arbitrary scale. Plain Pi3X (no input cameras, windows of recon.window) on
    LoopMap's images gives the metric scale, one number per scene = median(Pi3X depth / LoopMap depth) over the pixels
    whose Pi3X conf > recon.loopmap.scale_conf, and the points' conf (LoopMap has none). Then GeoCalib gravity.
    No bundle adjustment, so no pycolmap / RoMa. -> (recon on LoopMap's grid, info)."""
    import time
    from loopmap import LoopMapper, load_image_sequence
    lcfg = cfg.loopmap
    seq = load_image_sequence(paths, long_side=lcfg.long_side)
    mapper = LoopMapper.from_checkpoint(lcfg.ckpt, device=device)
    t0 = time.time()
    out = mapper.loop(seq.images.to(device), **({} if lcfg.max_steps is None else {'max_steps': lcfg.max_steps}))
    torch.cuda.synchronize()
    seconds = time.time() - t0
    res = out.stop_result if out.stop_result is not None else out.primary
    images = seq.images.permute(0, 2, 3, 1).float().cpu()                         # (V, h, w, 3) in [0, 1]
    c2w, K, depth = res.camera_to_world.float().cpu(), res.intrinsics.float().cpu(), res.depth.float().cpu()
    stop_step = int(out.stop_step)
    del mapper, out, res
    torch.cuda.empty_cache()
    logger.info('LoopMap: %d frames, stopped after %d iterations, %.1f s', len(paths), stop_step, seconds)

    # plain Pi3X on the same images: metric z-depth and conf (1 + exp(logit))
    model = Backbone('pi3x', cfg.pi3x_ckpt).to(device)
    ims = Backbone.preprocess_pi3x(images)
    V = ims.shape[0]
    starts = list(range(0, V, cfg.window))
    if len(starts) > 1 and V - starts[-1] < 2:
        starts.pop()
    d_pi, c_pi = [], []
    for i, a in enumerate(starts):
        b = starts[i + 1] if i + 1 < len(starts) else V
        torch.manual_seed(cfg.seed)
        r = model(ims[a:b].to(device), preprocessed=True)
        w2c = r['extrinsics'][:, :3, :4].float()
        z = torch.einsum('nj,nhwj->nhw', w2c[:, 2, :3], r['points'].float()) + w2c[:, 2, 3][:, None, None]
        d_pi.append(z.cpu())
        c_pi.append(r['points_conf'].float().cpu())
    del model
    torch.cuda.empty_cache()
    d_pi, c_pi = torch.cat(d_pi), torch.cat(c_pi)

    h, w = depth.shape[1:]
    conf = F.interpolate(c_pi[:, None], size=(h, w), mode='bilinear', align_corners=False)[:, 0]
    d_pi = F.interpolate(d_pi[:, None], size=(h, w), mode='nearest-exact')[:, 0]
    ok = (conf > lcfg.scale_conf) & (depth > 0) & (d_pi > 0)
    scale = float(torch.median(d_pi[ok] / depth[ok]))
    c2w[:, :3, 3] *= scale
    w2c = closed_form_inverse_se3(c2w)[:, :3, :4]
    points = unproject_depth_map_to_point_map_torch(depth_map=depth * scale, extrinsics_cam=w2c, intrinsics_cam=K)
    rec = {'points': points.float().to(device), 'points_conf': conf.to(device), 'images': images.to(device),
           'frame_indices': torch.arange(V, device=device),
           'cameras': {'H': h, 'W': w, 'intrinsics': K.to(device), 'w2c': w2c.to(device), 'c2w': c2w.to(device)},
           'frame_valid': torch.ones(V, dtype=torch.bool, device=device)}
    rec = gravity_align(rec, cfg.geocalib)
    rec = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in rec.items() if k != 'cameras'} | \
          {'cameras': {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in rec['cameras'].items()}}
    info = {'method': 'loopmap', 'n_frames': V, 'loopmap_grid_hw': [h, w], 'loopmap_iterations': stop_step,
            'loopmap_seconds': round(seconds, 2), 'scale_to_pi3x': scale,
            'scale_pixels_share': round(float(ok.float().mean()), 4)}
    logger.info('LoopMap: metric scale %.4f from Pi3X (%.0f%% of the pixels)', scale, 100 * info['scale_pixels_share'])
    return rec, info


# ============================================================================================================== driver
def _finish(final, info, cfg, device, out_dir):
    """recon.gravity = plane (re-level by the dominant plane), recon.triangulate (optional; the untriangulated recon is
    kept as recon_pre_tri.bin), then write recon.bin, recon_info.json and halfres/."""
    import json
    if cfg.get('gravity', 'geocalib') == 'plane' and 'plane_up_R' not in final:
        final, info['gravity_plane'] = plane_level(final, cfg.plane)
    if cfg.get('triangulate') is not None and cfg.triangulate.enabled and 'triangulation' not in final:
        from . import triangulate
        torch.save(final, os.path.join(out_dir, 'recon_pre_tri.bin'))
        final, info['triangulation'] = triangulate.run(final, cfg.triangulate, cfg.matcher_setting, device)
    torch.save(final, os.path.join(out_dir, 'recon.bin'))
    json.dump(info, open(os.path.join(out_dir, 'recon_info.json'), 'w'), indent=1)
    write_halfres(final, os.path.join(out_dir, 'halfres'))
    return final


def needs_finish(rec, cfg):
    """An existing recon.bin lacks a step the config now asks for (recon.gravity = plane, recon.triangulate)."""
    return (cfg.get('gravity', 'geocalib') == 'plane' and 'plane_up_R' not in rec) or \
        (cfg.get('triangulate') is not None and cfg.triangulate.enabled and 'triangulation' not in rec)


def refinish(cfg, device, out_dir):
    """The missing steps of needs_finish on an existing stage-1 output (e.g. recon.gravity=plane or
    recon.triangulate.enabled=true on a run without them): VGGT-Omega, BA and the conditioned Pi3X are not redone.
    -> the new recon."""
    import json
    final = torch.load(os.path.join(out_dir, 'recon.bin'), map_location='cpu', weights_only=False)
    info_path = os.path.join(out_dir, 'recon_info.json')
    info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    return _finish(final, info, cfg, device, out_dir)


def run(frames, cfg, device, out_dir, paths=None):
    """Stage 1 end to end. Writes out_dir/{recon.bin, recon_info.json, halfres/} and returns the final recon (Pi3X
    grid, metric, gravity up; re-triangulated with recon.triangulate). recon.method = loopmap: LoopMap on the frame
    files `paths` (loopmap_recon). recon.method = ours (the paper's): VGGT-Omega (kept as recon_vggt_omega.bin), BA,
    BA-conditioned Pi3X."""
    os.makedirs(out_dir, exist_ok=True)
    method = cfg.get('method', 'ours')
    if method == 'loopmap':
        final, info = loopmap_recon(paths, cfg, device)
        return _finish(to_pi3x_grid(final), info, cfg, device, out_dir)
    if method != 'ours':
        raise ValueError(f'recon.method must be loopmap or ours, not {method}')
    kf = feedforward_recon(frames, cfg, device)
    kf = gravity_align(kf, cfg.geocalib)
    kf = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in kf.items() if k != 'cameras'} | \
         {'cameras': {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in kf['cameras'].items()}}
    torch.save(kf, os.path.join(out_dir, 'recon_vggt_omega.bin'))
    final, info = ba_conditioned(frames, kf, cfg, device, out_dir)
    return _finish(to_pi3x_grid(final), info, cfg, device, out_dir)
