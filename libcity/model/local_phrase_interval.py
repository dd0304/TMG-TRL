"""Shared phrase-to-trajectory-interval scoring head for local alignment.

The module is deliberately independent of LibCity batches so data preparation,
training, and evaluation can share exactly the same interval scoring code.
Intervals use half-open token indices [start, end), excluding the CLS token.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class LocalPhraseIntervalHead(nn.Module):
    def __init__(self, trajectory_dim: int, text_dim: int, hidden_dim: int = 256,
                 temperature: float = 0.07):
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.trajectory_proj = nn.Linear(trajectory_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.match = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_temperature = nn.Parameter(torch.tensor(float(temperature)).log())

    def score(self, trajectory_tokens: torch.Tensor, text_phrase: torch.Tensor,
              intervals: torch.Tensor, interval_mask: torch.Tensor | None = None):
        """Score candidate intervals.

        Args:
            trajectory_tokens: (B,T,Dt) contextualized road tokens.
            text_phrase: (B,Dt_text) query or phrase representation.
            intervals: (B,C,2) half-open start/end token indices.
            interval_mask: optional (B,C), True for real candidates.
        """
        if trajectory_tokens.ndim != 3 or text_phrase.ndim != 2 or intervals.ndim != 3:
            raise ValueError("expected trajectory (B,T,D), text (B,D), intervals (B,C,2)")
        if intervals.shape[0] != trajectory_tokens.shape[0] or intervals.shape[-1] != 2:
            raise ValueError("batch or interval shape mismatch")
        bsz, seq_len, _ = trajectory_tokens.shape
        start, end = intervals[..., 0].long(), intervals[..., 1].long()
        if torch.any(start < 0) or torch.any(end > seq_len) or torch.any(end <= start):
            raise ValueError("each interval must satisfy 0 <= start < end <= T")

        projected = self.trajectory_proj(trajectory_tokens)
        prefix = F.pad(projected.cumsum(dim=1), (0, 0, 1, 0))
        batch = torch.arange(bsz, device=projected.device)[:, None]
        pooled = (prefix[batch, end] - prefix[batch, start]) / (end - start).unsqueeze(-1)
        query = self.text_proj(text_phrase)[:, None, :].expand_as(pooled)
        norm_interval = F.normalize(pooled, dim=-1)
        norm_query = F.normalize(query, dim=-1)
        features = torch.cat((pooled, query, pooled * query, (pooled-query).abs()), dim=-1)
        scores = self.match(features).squeeze(-1)
        scores = scores + (norm_interval * norm_query).sum(-1) / self.log_temperature.exp().clamp(0.01, 100)
        if interval_mask is not None:
            if interval_mask.shape != scores.shape:
                raise ValueError("interval_mask must have shape (B,C)")
            scores = scores.masked_fill(~interval_mask.bool(), torch.finfo(scores.dtype).min)
        return scores


def multi_positive_interval_loss(scores: torch.Tensor, positive_mask: torch.Tensor,
                                 query_mask: torch.Tensor | None = None):
    """Negative log probability mass assigned to all valid positive intervals."""
    if scores.shape != positive_mask.shape:
        raise ValueError("scores and positive_mask must have identical shape")
    valid = positive_mask.any(dim=-1)
    if query_mask is not None:
        if query_mask.shape != valid.shape:
            raise ValueError("query_mask must have shape (B,)")
        valid &= query_mask.bool()
    if not valid.any():
        return scores.sum() * 0.0
    denom = torch.logsumexp(scores[valid], dim=-1)
    numer = torch.logsumexp(scores[valid].masked_fill(~positive_mask[valid].bool(),
                                                        torch.finfo(scores.dtype).min), dim=-1)
    return (denom - numer).mean()


def swapped_time_matching_loss(scores_a_for_a: torch.Tensor,
                               scores_a_for_b: torch.Tensor,
                               scores_b_for_a: torch.Tensor,
                               scores_b_for_b: torch.Tensor):
    """Two-trajectory/two-description loss; diagonal assignments are correct."""
    values = (scores_a_for_a, scores_a_for_b, scores_b_for_a, scores_b_for_b)
    if any(x.ndim != 1 for x in values) or len({x.shape for x in values}) != 1:
        raise ValueError("all four score tensors must have the same one-dimensional shape")
    logits = torch.stack((torch.stack((scores_a_for_a, scores_a_for_b), dim=-1),
                          torch.stack((scores_b_for_a, scores_b_for_b), dim=-1)), dim=1)
    targets = torch.tensor([0, 1], dtype=torch.long, device=logits.device)
    targets = targets.expand(logits.shape[0], -1)
    # Both trajectory->text and text->trajectory directions share the same matrix.
    row_loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    col_loss = F.cross_entropy(logits.transpose(1, 2).flatten(0, 1), targets.flatten())
    return 0.5 * (row_loss + col_loss)


def symmetric_global_contrastive_loss(trajectory: torch.Tensor, text: torch.Tensor,
                                     temperature: float = 0.07):
    """Batch-matched symmetric InfoNCE used by both experimental arms."""
    if trajectory.ndim != 2 or trajectory.shape != text.shape:
        raise ValueError("global trajectory/text embeddings must be equal-shaped (B,D) tensors")
    if trajectory.shape[0] < 2:
        raise ValueError("global contrastive batch must contain at least two pairs")
    logits = F.normalize(trajectory, dim=-1) @ F.normalize(text, dim=-1).T
    logits = logits / temperature
    labels = torch.arange(logits.shape[0], device=logits.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
