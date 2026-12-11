"""IDFormer: one forward pass over all (sub-sampled) observations of a category -> logits for all N(N-1)/2 pairs.

Input: a PackedBatch (nodes.py). Per token:
    x = in_proj(features)                       backbone features (e.g. Pi3X ++ DINOv2, per-source LayerNorm'd)
        node-register slots replaced by r learnable tokens (shared by every node)
      + type_embedding[type]                    CROP / IMAGE_REGISTER / NODE_REGISTER, zero-initialized
      + alpha_embedding[alpha] on CROP tokens   mask cell vs context cell
2D RoPE (absolute frame position) on crop tokens in intra-node attention; blocks alternate intra-node and
within-category attention (attention.py, flash-attn varlen).
Readout: node vector = mean of its r node registers after a final LayerNorm; pair logit = MLP([a+b, a*b, |a-b|]),
symmetric in the two nodes by construction.

Geometry (xyz=True; features then carry data.GEO_CHANNELS more channels: each crop cell's 7x7 Pi3X points + conf):
per crop token, its 49 points in its category's REFERENCE camera frame / that frame's median depth (data.attach_reference),
invalid points (conf < conf_min, non-finite) masked, [p, sin/cos(2^k pi p), valid] -> Linear -> LayerNorm, added to the
token. Active from step 0 (default init, LayerNorm-bounded): geometry is a primary input here, not an add-on to a
strong backbone. ref_embedding (zero-init) marks tokens of nodes from the reference frame (VGGT-Omega's 2 token sets).

Cross-view visibility (batch.pair_feats, visibility.py):
  pair_bias=True    -- after every block, a node attention: the node-register tokens of a category chunk attend to each
                       other (dense, <= max_nodes_per_chunk nodes) with a per-head additive bias b_h(f_ab) from the pair
                       features (MLP, last layer zero-init: starts as plain attention). The registers feed the crop tokens
                       in the next block's intra-node attention, so the evidence spreads through the context (A~B, B~C
                       -> A~C) instead of only overriding the final classifier.
  pair_head_vis=True -- the pair head also gets the pair's features, symmetrized ([min, max] of the two directions).
"""
import math

import torch
import torch.nn.functional as F

from .attention import IDFormerBlock, rope_2d
from .nodes import CROP
from .scene import GEO_CHANNELS, POINT_PATCH
from .visibility import PAIR_DIM, FEATS_PER_DIR


class XYZTokens(torch.nn.Module):
    """Crop cells' point blocks -> one geometry token each (see the module docstring)."""

    def __init__(self, dim, n_freq=6, conf_min=1.05):
        super().__init__()
        self.conf_min = conf_min
        self.register_buffer('freqs', (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        n_points = POINT_PATCH * POINT_PATCH
        self.proj = torch.nn.Linear(n_points * (3 + 6 * n_freq + 1), dim)
        self.norm = torch.nn.LayerNorm(dim)

    def forward(self, geo, w2c, scale):
        """geo (M, 49 * 4) [xyz, conf] world; w2c (M, 4, 4), scale (M,) of each token's reference frame -> (M, dim)"""
        g = geo.float().view(len(geo), -1, 4)
        pts, conf = g[..., :3], g[..., 3]
        valid = (conf >= self.conf_min) & torch.isfinite(pts).all(-1)
        p = torch.einsum('mij,mpj->mpi', w2c[:, :3, :3].float(), torch.nan_to_num(pts)) + w2c[:, None, :3, 3].float()
        p = torch.where(valid[..., None], p / scale[:, None, None].float(), torch.zeros_like(p))
        ang = p[..., None] * self.freqs
        f = torch.cat([p, ang.sin().flatten(-2), ang.cos().flatten(-2), valid[..., None].float()], dim=-1)
        f = f * valid[..., None]
        return self.norm(self.proj(f.flatten(1).to(self.proj.weight.dtype)))


class PairBiasedNodeAttention(torch.nn.Module):
    """Pre-LN attention among the node registers of each packed category chunk, logits + b_h(pair features); the
    output is added to the register tokens only (residual)."""

    def __init__(self, dim, num_heads, pair_dim=PAIR_DIM, hidden=64, use_bias=True):
        """use_bias False (Nov 15, no-geometry ablation): plain attention among the registers, no pair features."""
        super().__init__()
        self.h, self.use_bias = num_heads, use_bias
        self.norm = torch.nn.LayerNorm(dim)
        self.qkv = torch.nn.Linear(dim, 3 * dim)
        self.proj = torch.nn.Linear(dim, dim)
        self.bias = torch.nn.Sequential(torch.nn.Linear(pair_dim, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, num_heads)) \
            if use_bias else None
        if use_bias:
            torch.nn.init.zeros_(self.bias[-1].weight)
            torch.nn.init.zeros_(self.bias[-1].bias)

    @staticmethod
    def layout(batch):
        """(cached on the batch) padded layout of the node registers: slot (G * L,) of each register token
        (node-major, as batch.register_index), L = max nodes * r, key validity (G, L)."""
        if getattr(batch, '_node_pad', None) is None:
            r = batch.register_index.shape[1]
            sizes = torch.tensor(batch.group_sizes, device=batch.register_index.device)
            G, nmax = len(sizes), int(sizes.max())
            group = torch.repeat_interleave(torch.arange(G, device=sizes.device), sizes)
            local = torch.arange(len(group), device=sizes.device) - torch.repeat_interleave(torch.cumsum(sizes, 0) - sizes, sizes)
            slot = ((group * nmax + local)[:, None] * r + torch.arange(r, device=sizes.device)).flatten()
            valid = torch.zeros(G * nmax * r, dtype=torch.bool, device=sizes.device)
            valid[slot] = True
            feats = torch.zeros(G, nmax, nmax, PAIR_DIM, device=sizes.device)
            for g, (f, n) in enumerate(zip(batch.pair_feats, batch.group_sizes)):
                if f is None and not getattr(batch, '_node_pad_nobias', False):
                    assert f is not None, "pair_bias needs the batch's pair features (nodes.visibility.enable=true)"
                if f is not None:
                    feats[g, :n, :n] = f
            batch._node_pad = (slot, valid.view(G, nmax * r), feats, r, G, nmax)
        return batch._node_pad

    def forward(self, x, batch):
        if not self.use_bias:
            batch._node_pad_nobias = True
        slot, valid, feats, r, G, nmax = self.layout(batch)
        idx = batch.register_index.flatten()
        D, L = x.shape[1], nmax * r
        h = self.norm(x[idx])
        pad = h.new_zeros(G * L, D).index_copy(0, slot, h).view(G, L, D)
        q, k, v = self.qkv(pad).view(G, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)    # (G, H, L, Dh) each
        b = self.bias(feats.to(h.dtype)).permute(0, 3, 1, 2) if self.use_bias else \
            feats.new_zeros(G, self.h, nmax, nmax)                                             # (G, H, nmax, nmax)
        if r > 1:
            b = b.repeat_interleave(r, 2).repeat_interleave(r, 3)
        b = b.masked_fill(~valid[:, None, None, :], -1e4).to(q.dtype)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=b).transpose(1, 2).reshape(G * L, D)
        return x.index_add(0, idx, self.proj(o[slot]).to(x.dtype))


class IDFormer(torch.nn.Module):
    def __init__(self, in_dim, dim=1024, depth=4, num_heads=8, ffn_dim=2048, r=1, rope_base=100.0,
                 alpha_init_std=0.02, backend='varlen', xyz=False, xyz_n_freq=6, xyz_conf_min=1.05, ref_embedding=False,
                 pair_bias=False, pair_head_vis=False, node_pool='mean', appearance=True, intra_attn=True,
                 global_attn=True, pair_bias_vis=True):
        """in_dim: APPEARANCE channels (e.g. DINOv2 1024); with xyz the features carry GEO_CHANNELS more after them.
        node_pool: how a node's r register outputs reach the pair head:
          'mean'    -- pool, then compare: the registers' mean is the node vector (r = 1: all three are identical);
          'compare' -- compare, then pool: [a_k + b_k, a_k * b_k, |a_k - b_k|] per register k, averaged over k
                       (no cross-register products; pair-head input stays 3 * dim for any r);
          'cat'     -- the registers concatenated: the same per-register comparisons, all kept (input 3 * r * dim).
        Ablations (defaults = the recipe):
          appearance=False   -- no backbone (DINOv2) features enter: every token starts from zero (+ type / mask /
                                geometry embeddings); the backbone still runs (its channels are ignored)
          intra_attn=False   -- no within-node attention;  global_attn=False -- no within-category (global) attention
          pair_bias_vis=False -- the register (node) attention without the visibility pair bias"""
        super().__init__()
        assert node_pool in ('mean', 'compare', 'cat'), node_pool
        self.node_pool = node_pool
        self.r, self.backend, self.rope_base, self.head_dim = r, backend, rope_base, dim // num_heads
        self.in_dim, self.appearance = in_dim, appearance
        self.xyz = XYZTokens(dim, xyz_n_freq, xyz_conf_min) if xyz else None
        self.ref_embedding = torch.nn.Embedding(2, dim) if ref_embedding else None
        if self.ref_embedding is not None:
            torch.nn.init.zeros_(self.ref_embedding.weight)
        self.in_proj = torch.nn.Linear(in_dim, dim)
        self.node_registers = torch.nn.Parameter(torch.randn(r, dim) * 0.02)
        self.type_embedding = torch.nn.Embedding(3, dim)
        torch.nn.init.zeros_(self.type_embedding.weight)  # decided: zero-init, can only help
        self.alpha_embedding = torch.nn.Embedding(2, dim)
        torch.nn.init.normal_(self.alpha_embedding.weight, std=alpha_init_std)  # the mask signal: NOT zero
        self.blocks = torch.nn.ModuleList([IDFormerBlock(dim, num_heads, ffn_dim, intra_attn, global_attn) for _ in range(depth)])
        self.node_attn = torch.nn.ModuleList([PairBiasedNodeAttention(dim, num_heads, use_bias=pair_bias_vis) for _ in range(depth)]) \
            if pair_bias else None
        self.pair_head_vis = pair_head_vis
        self.final_norm = torch.nn.LayerNorm(dim)
        head_in = 3 * dim * (r if node_pool == 'cat' else 1) + (PAIR_DIM if pair_head_vis else 0)
        self.pair_head = torch.nn.Sequential(torch.nn.Linear(head_in, dim),
                                             torch.nn.GELU(), torch.nn.Linear(dim, 1))

    def node_vectors(self, batch):
        feats = batch.features
        expected = self.in_dim + (GEO_CHANNELS if self.xyz is not None else 0)
        # without xyz the loader's geometry channels (always appended) are ignored
        assert feats.shape[-1] == expected or (self.xyz is None and feats.shape[-1] == expected + GEO_CHANNELS), \
            f"features have {feats.shape[-1]} channels, model expects {expected}"
        x = self.in_proj(feats[:, :self.in_dim]) if self.appearance else None
        if not self.appearance:  # in_proj of zeros = its bias only (weights get zero gradients: DDP-safe)
            x = self.in_proj(torch.zeros_like(feats[:, :self.in_dim]))
        # node-register slots (zero features from the packer) <- the learnable node registers, out of place
        regs = self.node_registers.to(x.dtype).repeat(len(batch.register_index), 1)  # (N*r, dim), node-major
        x = x.index_copy(0, batch.register_index.flatten(), regs)
        x = x + self.type_embedding(batch.type_id)
        is_crop = batch.type_id == CROP
        x = x + self.alpha_embedding(batch.alpha) * is_crop[:, None]
        if self.xyz is not None:
            idx = is_crop.nonzero().squeeze(1)
            group = batch.layout.category_id[idx]  # packed-category index of each crop token
            x = x.index_add(0, idx, self.xyz(feats[idx, self.in_dim:], batch.ref_w2c[group], batch.ref_scale[group]).to(x.dtype))
        if self.ref_embedding is not None:
            x = x + self.ref_embedding(batch.is_ref)
        rope = rope_2d(batch.pos, self.head_dim, self.rope_base)
        for i, blk in enumerate(self.blocks):
            x = blk(x, batch.layout, self.backend, rope)
            if self.node_attn is not None:
                x = self.node_attn[i](x, batch)
        regs = self.final_norm(x)[batch.register_index]               # (N, r, dim)
        return regs.mean(dim=1) if self.node_pool == 'mean' else regs.flatten(1)  # (N, dim) | (N, r * dim)

    def pair_logits(self, a, b, f=None):
        """f: (P, PAIR_DIM) the pairs' visibility features (pair_head_vis), symmetrized here."""
        if self.node_pool == 'compare':  # per-register comparisons, averaged (accumulated: memory independent of r)
            a, b = a.reshape(len(a), self.r, -1), b.reshape(len(b), self.r, -1)
            acc = None
            for k in range(self.r):
                ak, bk = a[:, k], b[:, k]
                fk = torch.cat([ak + bk, ak * bk, (ak - bk).abs()], dim=-1)
                acc = fk if acc is None else acc + fk
            x = [acc / self.r]
        else:  # 'mean' (pooled node vectors) or 'cat' (flattened registers: elementwise = per register)
            x = [a + b, a * b, (a - b).abs()]
        if self.pair_head_vis:
            ab, ba = f[:, :FEATS_PER_DIR], f[:, FEATS_PER_DIR:]
            x += [torch.minimum(ab, ba).to(a.dtype), torch.maximum(ab, ba).to(a.dtype)]
        return self.pair_head(torch.cat(x, dim=-1)).squeeze(-1)

    def forward(self, batch):
        """return [(category, logits (n, n) symmetric with a zero diagonal)] per packed category"""
        v = self.node_vectors(batch)
        out, start = [], 0
        for g_info, n, pf in zip(batch.groups, batch.group_sizes, batch.pair_feats):
            category = g_info['category']
            g = v[start:start + n]
            iu = torch.triu_indices(n, n, 1, device=g.device)
            if self.pair_head_vis:
                assert pf is not None, "pair_head_vis needs the batch's pair features (nodes.visibility.enable=true)"
            logit = self.pair_logits(g[iu[0]], g[iu[1]], pf[iu[0], iu[1]] if self.pair_head_vis else None)
            L = g.new_zeros(n, n, dtype=logit.dtype)
            L[iu[0], iu[1]] = logit
            out.append((category, L + L.T))
            start += n
        return out
