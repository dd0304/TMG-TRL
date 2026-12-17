"""Shared-input generic interaction baseline (no logical evidence constraints)."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class CrossAttentionScorer(nn.Module):
    """Text-global + phrase sequence attends to clean trajectory tokens.

    Uses positional encodings and learned cross-attention. This is a project
    phrase-interface baseline, not a claimed reproduction of an external method.
    """
    def __init__(self, dim):
        super().__init__()
        heads = next(h for h in (4, 2, 1) if dim % h == 0)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.readout = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1), nn.Tanh())

    def forward(self, tokens, mask, text_global, query_atoms, chunk_size=16):
        if not mask.any(1).all():
            raise ValueError('empty attention evidence')
        sequences = [torch.cat([text_global[i:i+1]] + cs, 0) for i, cs in enumerate(query_atoms)]
        longest = max(len(s) for s in sequences)
        q = torch.stack([F.pad(s, (0, 0, 0, longest - len(s))) for s in sequences])
        qm = torch.arange(longest, device=q.device)[None] < q.new_tensor([len(s) for s in sequences])[:, None]
        pos = torch.arange(longest, device=q.device, dtype=q.dtype)[:, None]
        freq = torch.exp(torch.arange(q.shape[-1], device=q.device, dtype=q.dtype) * (-math.log(10000.) / q.shape[-1]))
        q = q + torch.sin(pos * freq[None])[None]
        outputs = []
        n_queries = len(q)
        for start in range(0, len(tokens) * n_queries, chunk_size):
            pairs = torch.arange(start, min(start + chunk_size, len(tokens) * n_queries), device=q.device)
            ti, qi = pairs // n_queries, pairs % n_queries
            attended, _ = self.attention(q[qi], tokens[ti], tokens[ti], key_padding_mask=~mask[ti], need_weights=False)
            h = self.norm(q[qi] + attended)
            pooled = (h * qm[qi, :, None]).sum(1) / qm[qi].sum(1)[:, None]
            outputs.append(self.readout(pooled).squeeze(-1))
        return torch.cat(outputs).reshape(len(tokens), n_queries)
