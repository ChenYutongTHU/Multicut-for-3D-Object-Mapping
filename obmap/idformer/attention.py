"""IDFormer attention over a PACKED sequence of variable-length nodes.

All tokens of all nodes live in one tensor (T, D), nodes contiguous, nodes of one category contiguous. Two attention
kinds alternate, both exact and without padding:
    intra-node -- each token attends to the tokens of its own node        (block-diagonal over nodes)
    global     -- each token attends to every token of its own category   (block-diagonal over categories)
There is no attention across categories: packing several categories is only batching.

Backends (same math, chosen by `backend`):
    'varlen' -- flash_attn_varlen_func with cu_seqlens = node / category boundaries: no mask is ever built and the
                off-diagonal blocks are never computed.
    'flex'   -- torch FlexAttention with block masks (node_id[q] == node_id[kv], resp. category_id): block-sparse.
    'pad'    -- reference/baseline: pad to the longest segment, dense key-padding mask, plain SDPA.
"""


import torch


import torch.nn.functional as F


class PackedLayout:
    """Token-level bookkeeping of a packed batch. node_lengths: (N,) tokens per node; node_category: (N,) category
    index per node, non-decreasing (nodes of a category contiguous)."""

    def __init__(self, node_lengths, node_category):
        node_lengths = torch.as_tensor(node_lengths, dtype=torch.int32)
        node_category = torch.as_tensor(node_category, dtype=torch.int64)
        assert (node_category[1:] >= node_category[:-1]).all(), "nodes of one category must be contiguous"
        device = node_lengths.device
        self.node_lengths = node_lengths
        self.total = int(node_lengths.sum())
        self.node_id = torch.repeat_interleave(torch.arange(len(node_lengths), device=device), node_lengths.long())
        self.category_id = node_category[self.node_id]
        _, cat_lengths = torch.unique_consecutive(node_category, return_counts=True)
        cat_tokens = torch.zeros(len(cat_lengths), dtype=torch.int64, device=device)
        cat_tokens.scatter_add_(0, torch.repeat_interleave(torch.arange(len(cat_lengths), device=device), cat_lengths),
                                node_lengths.long())
        self.segments = {'node': node_lengths.long(), 'category': cat_tokens}
        self.ids = {'node': self.node_id, 'category': self.category_id}
        self._block_masks = {}

    def to(self, device):
        for d in (self.segments, self.ids):
            for k in d:
                d[k] = d[k].to(device)
        self.node_id, self.category_id = self.ids['node'], self.ids['category']
        self._block_masks = {}
        return self

    def cu_seqlens(self, level):
        lengths = self.segments[level]
        return F.pad(torch.cumsum(lengths, 0), (1, 0)).to(torch.int32), int(lengths.max())

    def block_mask(self, level):
        if level not in self._block_masks:
            from torch.nn.attention.flex_attention import create_block_mask
            # create_block_mask evaluates mask_mod on whole 128-token tiles, i.e. on indices up to the next multiple
            # of 128 past the sequence end: pad the ids so those lookups stay in bounds (padded slots are never real)
            ids = F.pad(self.ids[level], (0, (-self.total) % 128), value=-1)
            self._block_masks[level] = create_block_mask(lambda b, h, q, kv: ids[q] == ids[kv], B=None, H=None,
                                                         Q_LEN=self.total, KV_LEN=self.total, device=ids.device)
        return self._block_masks[level]


def segment_attention(q, k, v, layout, level, backend):
    """q, k, v: (T, H, Dh) packed. Attention within each segment of `level` ('node' | 'category'). Returns (T, H, Dh)."""
    if backend == 'varlen':
        from flash_attn import flash_attn_varlen_func
        cu, max_len = layout.cu_seqlens(level)
        return flash_attn_varlen_func(q, k, v, cu, cu, max_len, max_len)
    if backend == 'pad':
        lengths = layout.segments[level]
        S, Lmax = len(lengths), int(lengths.max())
        pos = torch.arange(Lmax, device=q.device)
        valid = pos[None] < lengths[:, None]                                  # (S, Lmax)
        def pad(x):
            out = x.new_zeros(S, Lmax, *x.shape[1:])
            out[valid] = x
            return out.transpose(1, 2)                                        # (S, H, Lmax, Dh)
        o = F.scaled_dot_product_attention(pad(q), pad(k), pad(v), attn_mask=valid[:, None, None, :])
        return o.transpose(1, 2)[valid]
    raise ValueError(backend)




def rope_2d(pos, head_dim, base=100.0):
    """2D RoPE tables for token positions pos (T, 2) = (row, col); NaN rows (tokens without a position) get the
    identity rotation, as VGGT-Omega leaves its camera/register tokens unrotated. Half of the head dims rotate with
    the row, half with the col. Returns (cos, sin), each (T, 1, head_dim)."""
    assert head_dim % 4 == 0, head_dim
    quarter = head_dim // 4
    inv_freq = base ** (-torch.arange(quarter, device=pos.device, dtype=torch.float32) / quarter)
    has_pos = ~torch.isnan(pos).any(dim=-1)
    angles = torch.nan_to_num(pos.float(), nan=0.0)[..., None] * inv_freq            # (T, 2, quarter)
    angles = angles.repeat_interleave(2, dim=-1).flatten(1)                            # (T, head_dim): row | col
    angles = angles * has_pos[:, None]
    return angles.cos()[:, None], angles.sin()[:, None]


def apply_rope(x, cos, sin):
    """x (T, H, Dh): rotate consecutive (even, odd) pairs by the tabulated angles."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    rotated = torch.stack([-x2, x1], dim=-1).flatten(-2)
    return x * cos + rotated * sin


class PackedAttention(torch.nn.Module):
    def __init__(self, dim, num_heads):
        super().__init__()
        self.h = num_heads
        self.qkv = torch.nn.Linear(dim, 3 * dim)
        self.proj = torch.nn.Linear(dim, dim)

    def forward(self, x, layout, level, backend, rope=None):
        T, D = x.shape
        q, k, v = self.qkv(x).view(T, 3, self.h, D // self.h).unbind(1)
        if rope is not None:
            cos, sin = rope
            q, k = apply_rope(q, cos, sin).to(v.dtype), apply_rope(k, cos, sin).to(v.dtype)
        return self.proj(segment_attention(q, k, v, layout, level, backend).reshape(T, D))


class IDFormerBlock(torch.nn.Module):
    """Pre-LN: intra-node attention, then global (within-category) attention, then FFN -- one alternation."""

    def __init__(self, dim, num_heads, ffn_dim, intra=True, glob=True):
        """intra / glob False (ablations): that attention layer is removed (no parameters, identity)."""
        super().__init__()
        self.n1, self.intra = (torch.nn.LayerNorm(dim), PackedAttention(dim, num_heads)) if intra else (None, None)
        self.n2, self.glob = (torch.nn.LayerNorm(dim), PackedAttention(dim, num_heads)) if glob else (None, None)
        self.n3 = torch.nn.LayerNorm(dim)
        self.ffn = torch.nn.Sequential(torch.nn.Linear(dim, ffn_dim), torch.nn.GELU(), torch.nn.Linear(ffn_dim, dim))

    def forward(self, x, layout, backend='varlen', rope=None):
        # 2D RoPE only within a node (positions are per-frame image coordinates); global attention is
        # position-free across nodes, as VGGT-Omega's global blocks are
        if self.intra is not None:
            x = x + self.intra(self.n1(x), layout, 'node', backend, rope)
        if self.glob is not None:
            x = x + self.glob(self.n2(x), layout, 'category', backend)
        return x + self.ffn(self.n3(x))
