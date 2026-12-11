"""IDFormer inference: one scene -> pairwise identity logits between its 2D observations, per category.

    DINOv2 patch + register tokens per frame  ++  the 7x7 Pi3X points under each token cell
    -> one node per observation (its mask's crop tokens + its frame's registers)
    -> per category: IDFormer over chunks of <= 256 nodes; every pair of nodes shares at least one chunk
       (node_cover), chunk logits averaged -> C (n_obs, n_obs), C > 0 = same object
"""
import logging
import os
import itertools
import random
from types import SimpleNamespace

import torch
import torch.nn as nn
from omegaconf import OmegaConf

from . import visibility
from .model import IDFormer
from .nodes import PackedBatch, scene_nodes
from .scene import GEO_CHANNELS, median_depth, point_cells, reference_frame


class DINOv2(nn.Module):
    """Frozen DINOv2 (ViT-S/14 with registers) read out at block `layer` through its final LayerNorm, on frames resized to
    width 518 (the Pi3X token grid). -> patch tokens (B, N, h, w, D) and [CLS + 4 registers] (B, N, 5, D)."""

    def __init__(self, model_name, layer, device, hub_dir=None, ckpt_path=None, include_register_tokens=True, **_):
        super().__init__()
        # cuDNN's SDPA re-plans for every new frame count; the checkpoint was trained / evaluated with it off
        torch.backends.cuda.enable_cudnn_sdp(False)
        if hub_dir and ckpt_path and os.path.exists(hub_dir) and os.path.exists(ckpt_path):   # a local copy
            model = torch.hub.load(hub_dir, model_name, source='local', pretrained=False)
            model.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
        else:   # downloaded once into $TORCH_HOME
            model = torch.hub.load('facebookresearch/dinov2', model_name, pretrained=True)
        model.blocks = nn.ModuleList(model.blocks[:layer + 1])
        self.device, self.include_register_tokens = device, include_register_tokens
        self.feature_dim, self.patch_size = model.embed_dim, model.patch_size
        self.dino = model.eval().to(device)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.to(device)

    @torch.no_grad()
    def extract_features(self, x):
        """x: (B, N, H, W, 3) in [0, 1]."""
        from ..recon import Backbone
        B, N = x.shape[:2]
        imgs = Backbone.preprocess_pi3x(x.reshape(B * N, *x.shape[2:]), output_width=518).to(self.device)
        imgs = (imgs.permute(0, 3, 1, 2) - self.mean) / self.std
        h, w = imgs.shape[-2] // self.patch_size, imgs.shape[-1] // self.patch_size
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.amp.autocast('cuda', dtype=dtype):
            out = self.dino.forward_features(imgs)
        patch = out['x_norm_patchtokens'].float().reshape(B, N, h, w, -1)
        reg = torch.cat([out['x_norm_clstoken'][:, None], out['x_norm_regtokens']], dim=1)
        return {'patch_tokens': patch, 'register_tokens': reg.float().reshape(B, N, reg.shape[1], -1)}


class ZeroAppearance(nn.Module):
    """Stands in for DINOv2 when the checkpoint was trained without appearance (model.appearance = false): IDFormer then
    replaces every token's appearance channels by zeros before its first layer, so only the token shapes matter. The
    same shapes as DINOv2's (patch grid of the 518-wide image, CLS + 4 registers), all zero: identical affinities, and
    no DINOv2 to download."""

    def __init__(self, feature_dim, device, patch_size=14, n_registers=5):
        super().__init__()
        torch.backends.cuda.enable_cudnn_sdp(False)   # as DINOv2 above: a global switch the later attention relies on
        self.feature_dim, self.patch_size, self.n_registers, self.device = feature_dim, patch_size, n_registers, device

    @torch.no_grad()
    def extract_features(self, x):
        B, N, H, W = x.shape[:4]
        h = round(518 * H / W / 14) * 14 // self.patch_size if W != 518 or H % 14 else H // self.patch_size
        w = 518 // self.patch_size
        return {'patch_tokens': torch.zeros(B, N, h, w, self.feature_dim, device=self.device),
                'register_tokens': torch.zeros(B, N, self.n_registers, self.feature_dim, device=self.device)}


DINOV2_DIM = {'dinov2_vits14_reg': 384, 'dinov2_vitb14_reg': 768, 'dinov2_vitl14_reg': 1024, 'dinov2_vitg14_reg': 1536,
              'dinov2_vits14': 384, 'dinov2_vitb14': 768, 'dinov2_vitl14': 1024, 'dinov2_vitg14': 1536}


def load_idformer(ckpt_path, device):
    """The checkpoint's own architecture config (ck['cfg']) -> (dino, model, cfg). cfg.nodes / cfg.model as trained."""
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = OmegaConf.create(ck['cfg'])
    bb = OmegaConf.to_container(cfg.backbone, resolve=True)
    bb.pop('_target_', None)
    if cfg.model.get('appearance', True):
        dino = DINOv2(device=device, **bb)
    else:
        dino = ZeroAppearance(DINOV2_DIM[bb["model_name"]], device)   # DINOv2.extract_features: always CLS + 4 registers
    model = IDFormer(in_dim=dino.feature_dim, r=cfg.nodes.r, **cfg.model).to(device).eval()
    model.load_state_dict(ck['model'])
    logging.getLogger(__name__).info('IDFormer: %s (step %s, DINOv2 appearance %s)', ckpt_path, ck.get('step'),
                                     cfg.model.get('appearance', True))
    return dino, model, SimpleNamespace(nodes=OmegaConf.to_container(cfg.nodes, resolve=True), conf_min=cfg.model.xyz_conf_min)


def node_cover(n, chunk_size, seed=0):
    """Index sets of size <= chunk_size whose pairwise unions cover every pair of range(n): the nodes shuffled (fixed
    seed) into groups of chunk_size / 2, one set per pair of groups."""
    if n <= chunk_size:
        return [list(range(n))]
    perm = list(range(n))
    random.Random(seed).shuffle(perm)
    half = chunk_size // 2
    groups = [perm[i:i + half] for i in range(0, n, half)]
    return [groups[i] + groups[j] for i, j in itertools.combinations(range(len(groups)), 2)]


@torch.no_grad()
def edge_costs(scene, dino, model, cfg, device):
    """-> ({category: C (n_obs, n_obs) float32 CPU, diag 0, -inf rows / cols for observations without a node},
           {category: ids of the observations without a node (empty masks)})."""
    node_cfg, conf_min = cfg.nodes, cfg.conf_min
    chunk_size = node_cfg['max_nodes_per_chunk']
    out = dino.extract_features(scene['images'][None])
    patch, reg = out['patch_tokens'][0], out['register_tokens'][0]
    geo = scene['geometry']
    pts, conf, c2w = geo['points'].to(device), geo['conf'].to(device), geo['c2w'].to(device)
    feat = torch.cat([patch, point_cells(pts, conf, patch.shape[1:3])], dim=-1)
    reg = torch.cat([reg, reg.new_zeros(*reg.shape[:2], GEO_CHANNELS)], dim=-1)
    nodes = scene_nodes(feat, reg, scene, margin=node_cfg['margin'], max_crop_tokens=node_cfg['max_crop_tokens'],
                        region=node_cfg['region'])
    w2c, depth = torch.linalg.inv(c2w.float()), median_depth(pts, conf, c2w, conf_min)
    vcfg = visibility.config(node_cfg)
    vis_ctx = visibility.scene_context(pts, conf, c2w, geo['K_norm'], conf_min) if vcfg['enable'] else None
    C_by_category, empty_by_category = {}, {}
    for category, obs_list in scene['proposals2d_by_category'].items():
        n_obs = len(obs_list)
        C = torch.full((n_obs, n_obs), float('-inf'))
        C.fill_diagonal_(0.0)
        cat_nodes = nodes.get(category, [])
        if len(cat_nodes) >= 2:
            m = len(cat_nodes)
            acc, cnt = torch.zeros(m, m), torch.zeros(m, m)
            union = visibility.category_union(cat_nodes, vis_ctx, vcfg) if vis_ctx is not None else None
            for idx in node_cover(m, chunk_size):
                sub_nodes = [cat_nodes[i] for i in idx]
                ref = min(n['frame'] for n in sub_nodes)   # the chunk's coordinate frame: its earliest keyframe
                ref_w2c, ref_scale = reference_frame(sub_nodes, ref, w2c, depth, node_cfg, conf_min, seed=0)
                group = {'scene': '', 'category': category, 'nodes': sub_nodes, 'ref_frame': ref,
                         'ref_w2c': ref_w2c, 'ref_scale': ref_scale}
                if vis_ctx is not None:
                    group['pair_feats'] = visibility.pair_features(sub_nodes, cat_nodes, vis_ctx, vcfg, union=union)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    (_, L), = model(PackedBatch([group], node_cfg['r']))
                ii = torch.tensor(idx)
                acc[ii[:, None], ii[None, :]] += L.float().cpu()
                cnt[ii[:, None], ii[None, :]] += 1
            assert (cnt > 0).all(), 'node cover missed a pair'
            sub = acc / cnt
            sub.fill_diagonal_(0.0)
            ids = torch.tensor([n['obs_id'] for n in cat_nodes])
            C[ids[:, None], ids[None, :]] = sub
        node_ids = {n['obs_id'] for n in cat_nodes}
        if len(cat_nodes) < 2:   # a lone node has no pair: it stays valid (a singleton cluster)
            node_ids = {o['obs_id_in_category'] for o in obs_list if len(o.get('cells', o.get('mask_xys', []))) > 0}
        empty_by_category[category] = sorted(set(range(n_obs)) - node_ids)
        C_by_category[category] = C
    return C_by_category, empty_by_category
