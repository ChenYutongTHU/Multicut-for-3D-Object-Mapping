"""RoMaV2 dense matching (upstream Parskatt/RoMaV2, weights v2.0.1) for the bundle adjustment and the re-triangulation.

The RoMaV2 path of our RoMaV2-MVS wrapper (`init_roma_matcher`, `match_dense`), on upstream RoMaV2's API: its matches are
bit-identical to the wrapper's on our earlier, locally modified RoMaV2 checkout (21 pairs of the Dumplings example).
"""
import torch
import torch.nn.functional as F


def _refiners_channels_last(model):
    # RoMaV2's own refiner option (cfg is a frozen dataclass); ~20% faster matching, matches move by ~0.015 px
    for r in model.refiners.values():
        object.__setattr__(r.cfg, 'channels_last', True)
        r.to(memory_format=torch.channels_last)


def _refiners_bn_fold(model):
    # fold eval-mode BatchNorm into the preceding depthwise conv of every refiner block; matches move by ~0.045 px
    from romav2.refiner import Block
    for m in model.refiners.modules():
        if isinstance(m, Block) and isinstance(m.norm, torch.nn.BatchNorm2d):
            conv, bn = m.conv_depthwise, m.norm
            scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            with torch.no_grad():
                conv.weight.mul_(scale.reshape(-1, 1, 1, 1))
                bias = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
                new_bias = (bias - bn.running_mean) * scale + bn.bias
                if conv.bias is None:
                    conv.bias = torch.nn.Parameter(new_bias)
                else:
                    conv.bias.copy_(new_bias)
            m.norm = torch.nn.Identity()


def init_roma_matcher(device, setting='base', channels_last=False, bn_fold=False):
    """RoMaV2 (its weights are downloaded to the torch hub cache on first use: $TORCH_HOME/hub/checkpoints/romav2.0.1.pt).
    setting: precise | subprecise | base | fast (recon.matcher_setting)."""
    from romav2 import RoMaV2
    torch.set_float32_matmul_precision('highest')   # RoMaV2 requires it (its match() raises otherwise)
    model = RoMaV2().eval()
    model.device = torch.device(device)
    if bn_fold:
        _refiners_bn_fold(model)
    if channels_last:
        _refiners_channels_last(model)
    if setting == 'subprecise':
        model.H_hr = 800
        model.W_hr = 800
    elif setting in ('base', 'fast'):
        model.apply_setting(setting)
        model.bidirectional = True
    elif setting != 'precise':
        raise ValueError(f'recon.matcher_setting: {setting}')
    return model.to(device).eval()


def match_dense(model, images1, images2, batch_size, output_resolution='native'):
    """Dense matches of images1[i] <-> images2[i] (N,3,H,W in [0, 1]), both directions.
    -> {'matches': [N, 2 (target view), 2 (source view), h, w, 2] pixel coordinates (OpenCV convention: pixel centres
    at integers) in the target view, 'confidences', 'cycle_error': [N, 2, 2, h, w]}; [:, v, v] is the identity.
    output_resolution: 'native' (the input's) or 'matcher' (RoMaV2's output resolution)."""
    device = images1.device
    N, _, h_input, w_input = images1.shape
    assert output_resolution in ('native', 'matcher')
    h_output, w_output = (h_input, w_input) if output_resolution == 'native' else (None, None)
    model.eval()
    for b in range(0, N, batch_size):
        im_A = images1[b:min(b + batch_size, N)]
        im_B = images2[b:min(b + batch_size, N)]
        with torch.no_grad():
            res = model.match(im_A, im_B)
            warp_AB, warp_BA = res['warp_AB'], res['warp_BA']   # B,H,W,2 in [-1, 1]
            certainty_AB = res['overlap_AB'][..., 0]
            over_BA = res.get('overlap_BA')
            certainty_BA = over_BA[..., 0] if over_BA is not None else torch.zeros_like(certainty_AB)
            if output_resolution == 'native':
                up = lambda x: F.interpolate(x, size=(h_output, w_output), mode='bilinear', align_corners=False)
                warp_AB = up(warp_AB.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                warp_BA = up(warp_BA.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
                certainty_AB = up(certainty_AB.unsqueeze(1)).squeeze(1)
                certainty_BA = up(certainty_BA.unsqueeze(1)).squeeze(1)
            else:
                h_output, w_output = warp_AB.shape[1], warp_AB.shape[2]
            A_to_B = (warp_AB + 1) / 2   # [-1, 1] -> [0, 1]
            B_to_A = (warp_BA + 1) / 2
            A_to_B[..., 0] = A_to_B[..., 0] * w_output - 0.5   # [0, W] -> [-0.5, W - 0.5] (OpenCV convention)
            A_to_B[..., 1] = A_to_B[..., 1] * h_output - 0.5
            B_to_A[..., 0] = B_to_A[..., 0] * w_output - 0.5
            B_to_A[..., 1] = B_to_A[..., 1] * h_output - 0.5
            # matches that leave the image get confidence 0
            certainty_AB = certainty_AB * ((A_to_B[..., 0] >= 0) & (A_to_B[..., 0] < w_output) &
                                           (A_to_B[..., 1] >= 0) & (A_to_B[..., 1] < h_output)).float()
            certainty_BA = certainty_BA * ((B_to_A[..., 0] >= 0) & (B_to_A[..., 0] < w_output) &
                                           (B_to_A[..., 1] >= 0) & (B_to_A[..., 1] < h_output)).float()
        if b == 0:
            h, w = warp_AB.shape[-3], warp_AB.shape[-2]
            xys_all = torch.zeros([N, 2, 2, h, w, 2], device=device)   # [pair, target view, source view, H, W, 2]
            # source-to-source: the pixel grid; RoMa resizes with align_corners=False, so in the OpenCV convention
            # x_new = (x_old + 0.5) * (w / w_input) - 0.5
            id_coordinates = torch.stack(torch.meshgrid(torch.arange(w), torch.arange(h), indexing='xy'), dim=-1
                                         ).float().to(device)
            id_coordinates[..., 0] = (id_coordinates[..., 0] + 0.5) * (w_output / w) - 0.5
            id_coordinates[..., 1] = (id_coordinates[..., 1] + 0.5) * (h_output / h) - 0.5
            xys_all[:, torch.arange(2), torch.arange(2)] = id_coordinates[None, None].expand(N, 2, h, w, 2).float()
            confs_all = torch.ones([N, 2, 2, h, w], device=device)
            cycle_error_all = torch.zeros([N, 2, 2, h, w], device=device)
        xys_all[b:b + batch_size, 1, 0] = A_to_B
        xys_all[b:b + batch_size, 0, 1] = B_to_A
        confs_all[b:b + batch_size, 1, 0] = certainty_AB
        confs_all[b:b + batch_size, 0, 1] = certainty_BA

        def cycle_error(A_to_B, B_to_A):   # glue-factory's utils/image.py; A_to_B, B_to_A: b,h,w,2 (OpenCV convention)
            n = A_to_B.clone()
            n[..., 0] = 2 * n[..., 0] / w_output - 1 + 1 / w_output
            n[..., 1] = 2 * n[..., 1] / h_output - 1 + 1 / h_output
            back = F.grid_sample(B_to_A.permute(0, 3, 1, 2), n, mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
            return torch.linalg.norm(back - id_coordinates[None], dim=-1)
        cycle_error_all[b:b + batch_size, 1, 0] = cycle_error(A_to_B, B_to_A)
        cycle_error_all[b:b + batch_size, 0, 1] = cycle_error(B_to_A, A_to_B)
    return {'matches': xys_all, 'confidences': confs_all, 'cycle_error': cycle_error_all}
