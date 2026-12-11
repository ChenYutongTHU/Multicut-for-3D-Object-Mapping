"""Mask pixel helpers (normalised (x, y) mask points -> integer pixels of a grid, deduplicated)."""
import torch

def unnormalize_mask_batch(xy, H, W, interger=True, deduplicate=False, remove_oo=True, clamp=True):
    """
    xy: (...,N,2) normalized to [0,1]
    return: (...,N,2) in pixel coordinates
    """
    xy_pixel = xy.clone()
    xy_pixel[..., 0] = xy_pixel[..., 0] * W
    xy_pixel[..., 1] = xy_pixel[..., 1] * H
    if interger:
        xy_pixel = xy_pixel.round().long()
    if deduplicate:
        #xy_pixel = torch.unique(xy_pixel, dim=0)
        #We use 1D-unique (radix-sort faster)
        xy_pixel_1d = xy_pixel[..., 0] + xy_pixel[..., 1] * W
        xy_pixel_1d = torch.unique(xy_pixel_1d)
        xy_pixel = torch.stack([xy_pixel_1d % W, xy_pixel_1d // W], dim=-1)
    if remove_oo:
        valid_mask = (xy_pixel[..., 0] >= 0) & (xy_pixel[..., 0] < W) & (xy_pixel[..., 1] >= 0) & (xy_pixel[..., 1] < H)
        xy_pixel = xy_pixel[valid_mask]
    if clamp:
        xy_pixel[..., 0] = xy_pixel[..., 0].clamp(0, W - 1)
        xy_pixel[..., 1] = xy_pixel[..., 1].clamp(0, H - 1)
    return xy_pixel


def deduplicate_masks_list(
    mask_xys_float,
    target_h, target_w,
    device
):
    """
    mask_xys_float: List of (N,2) float32 tensors in [0,1] normalized coordinates
    return: List of (N,2) int tensors in pixel coordinates, deduplicated across the list
    """
    if not mask_xys_float:
        return []  # torch.cat below would raise on an empty TensorList
    mask_xys_intdup = unnormalize_mask_batch(torch.cat(mask_xys_float, dim=0), target_h, target_w, interger=True, deduplicate=False, remove_oo=False, clamp=True)
    mask_xys_intdup = mask_xys_intdup.int() if len(mask_xys_intdup) < 2**31 else mask_xys_intdup.long()
    owner = torch.repeat_interleave(torch.arange(len(mask_xys_float), device=device), torch.tensor([len(m) for m in mask_xys_float], device=device))
    # Flat index packs (owner, y, x) into one scalar: owner*(H*W) + y*W + x -- high bits hold
    # owner, so torch.unique's ascending output stays grouped by owner (see bincount+split below).
    mask_flat = owner * (target_h * target_w) + mask_xys_intdup[:, 1] * target_w + mask_xys_intdup[:, 0]
    mask_flat_unique = torch.unique(mask_flat)
    owner_unique = mask_flat_unique // (target_h * target_w)
    sizes = torch.bincount(owner_unique, minlength=len(mask_xys_float)).tolist()
    mask_xys_int = torch.stack([mask_flat_unique % target_w, (mask_flat_unique // target_w) % target_h], dim=1)
    mask_xys_int = torch.split(mask_xys_int, sizes)
    return mask_xys_int

