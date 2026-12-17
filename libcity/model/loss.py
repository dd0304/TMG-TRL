import torch
import torch.nn as nn
from torch.nn import functional as F
import numpy as np
from sklearn.metrics import r2_score, explained_variance_score


def adaptive_hard_negative_contrastive_loss(z_traj, z_text, spatial_dist_mat=None,
                                             temperature=0.05, hard_ratio=0.5,
                                             top_k_neighbors=10, logit_scale=None,
                                             logit_scale_t2t=None, logit_scale_r2t=None,
                                             bidirectional=True):
    """
    Bidirectional adaptive hard-negative contrastive loss.

    v8 used a unidirectional form (CE on rows of sim_matrix only), which
    pushed Recall@1 traj->text to 7.66% but left text->traj at 2.18% — the
    model never received gradient asking it to discriminate texts when given
    a trajectory anchor on one side and trajectories on the other. This
    rewrite computes both directions and averages the loss when
    bidirectional=True.

    bidirectional MUST be False when the negative pool is augmented
    asymmetrically (e.g. MoCo-style queue on the text side): in that case
    sim is (B, B+Q) and sim.T is (B+Q, B), so the reverse CE has no valid
    target labels at the diagonal positions of the queue rows.

    Args:
        z_traj: (B, D) normalized trajectory embeddings
        z_text: (B_text, D) normalized text embeddings (B_text == B for the
            symmetric case; B_text > B when a momentum queue is concatenated)
        spatial_dist_mat: (B, B) pairwise spatial distances (optional)
        temperature: fallback scalar temperature
        hard_ratio: weight for hard negative loss vs random negative loss
        top_k_neighbors: number of spatial neighbors to consider for hard negs
        logit_scale: legacy single learnable temperature (used for both
            directions if logit_scale_t2t/r2t aren't provided).
        logit_scale_t2t: (#N4) learnable temperature for traj->text scoring.
        logit_scale_r2t: (#N4) learnable temperature for text->traj scoring.
        bidirectional: if True, average CE in both directions; if False,
            only the traj->text direction (legacy).

    Returns:
        scalar loss
    """
    B = z_traj.shape[0]
    z_traj = F.normalize(z_traj, dim=-1)
    z_text = F.normalize(z_text, dim=-1)

    raw_sim = torch.matmul(z_traj, z_text.T)  # (B, B_text)
    # CLIP-standard temperature ceiling: cap the exp'd scale at 100. Note this
    # is redundant with the model's own log-space clamp (they compose to the
    # same effective ceiling); kept here so the loss is self-contained even if
    # a caller passes an unclamped scale. Temperature saturating at 100 is a
    # SYMPTOM of weak alignment, not a bug to widen away.
    if logit_scale_t2t is not None:
        scale_t2t = logit_scale_t2t.clamp(max=100.0)
    elif logit_scale is not None:
        scale_t2t = logit_scale.clamp(max=100.0)
    else:
        scale_t2t = 1.0 / temperature
    if logit_scale_r2t is not None:
        scale_r2t = logit_scale_r2t.clamp(max=100.0)
    elif logit_scale is not None:
        scale_r2t = logit_scale.clamp(max=100.0)
    else:
        scale_r2t = 1.0 / temperature

    sim_t2t = raw_sim * scale_t2t
    labels = torch.arange(B, device=z_traj.device)
    random_loss_t2t = F.cross_entropy(sim_t2t, labels)

    if bidirectional:
        # Reverse CE only valid when z_text and z_traj have the same B.
        sim_r2t = raw_sim.T * scale_r2t
        random_loss_r2t = F.cross_entropy(sim_r2t, labels)
        random_loss = 0.5 * (random_loss_t2t + random_loss_r2t)
    else:
        sim_r2t = None
        random_loss = random_loss_t2t

    if spatial_dist_mat is None or hard_ratio == 0.0:
        return random_loss

    with torch.no_grad():
        k = min(top_k_neighbors, B - 1)
        _, neighbor_idx = torch.topk(-spatial_dist_mat, k=k + 1, dim=-1)
        neighbor_idx = neighbor_idx[:, 1:]

        semantic_sim = raw_sim.detach()
        hard_mask_t2t = torch.zeros(B, raw_sim.shape[1], dtype=torch.bool, device=z_traj.device)
        for i in range(B):
            nbrs = neighbor_idx[i]
            row_sims = semantic_sim[i, nbrs]
            _, hard_idx_row = torch.topk(-row_sims, k=min(k // 2, len(nbrs)))
            hard_mask_t2t[i, nbrs[hard_idx_row]] = True

        if bidirectional:
            hard_mask_r2t = torch.zeros(B, B, dtype=torch.bool, device=z_traj.device)
            for i in range(B):
                nbrs = neighbor_idx[i]
                col_sims = semantic_sim[nbrs, i]
                _, hard_idx_col = torch.topk(-col_sims, k=min(k // 2, len(nbrs)))
                hard_mask_r2t[i, nbrs[hard_idx_col]] = True

    diag_t2t = torch.zeros(B, raw_sim.shape[1], dtype=torch.bool, device=z_traj.device)
    diag_t2t[torch.arange(B), torch.arange(B)] = True
    hard_mask_t2t = hard_mask_t2t & ~diag_t2t

    def _hard_ce(sim_mat, hard_mask, diag_mask):
        masked = sim_mat.clone()
        masked[~hard_mask & ~diag_mask] = float('-inf')
        masked[diag_mask] = sim_mat[diag_mask]
        valid_rows = hard_mask.any(dim=-1)
        if valid_rows.sum() == 0:
            return None
        return F.cross_entropy(masked[valid_rows], labels[valid_rows])

    hard_loss_t2t = _hard_ce(sim_t2t, hard_mask_t2t, diag_t2t)

    if bidirectional:
        diag_r2t = torch.eye(B, dtype=torch.bool, device=z_traj.device)
        hard_mask_r2t = hard_mask_r2t & ~diag_r2t
        hard_loss_r2t = _hard_ce(sim_r2t, hard_mask_r2t, diag_r2t)
    else:
        hard_loss_r2t = None

    parts = [l for l in (hard_loss_t2t, hard_loss_r2t) if l is not None]
    if not parts:
        return random_loss
    hard_loss = sum(parts) / len(parts)

    return hard_ratio * hard_loss + (1.0 - hard_ratio) * random_loss


def cross_modal_contrastive_loss(z_traj, z_text, temperature=0.05, logit_scale=None):
    """
    Symmetric cross-modal contrastive loss (trajectory <-> text).

    Args:
        z_traj: (B, D) trajectory embeddings
        z_text: (B, D) text embeddings
        temperature: fallback scalar temperature (used when logit_scale is None)
        logit_scale: learnable scalar (exp of log-temperature), overrides temperature

    Returns:
        scalar loss
    """
    z_traj = F.normalize(z_traj, dim=-1)
    z_text = F.normalize(z_text, dim=-1)

    if logit_scale is not None:
        scale = logit_scale.clamp(max=100.0)
        sim = torch.matmul(z_traj, z_text.T) * scale
    else:
        sim = torch.matmul(z_traj, z_text.T) / temperature

    labels = torch.arange(sim.shape[0], device=z_traj.device)
    loss_t2t = F.cross_entropy(sim, labels)
    loss_t2r = F.cross_entropy(sim.T, labels)
    return (loss_t2t + loss_t2r) / 2.0


def text_to_traj_maxsim_matrix(traj_tok, traj_mask, text_tok, text_mask,
                                chunk_size=32):
    """Unordered local-matching score: one-directional MaxSim, NOT a
    bidirectional Chamfer distance (see local_unordered alignment design,
    user correction point 3 -- a Chamfer baseline would additionally take
    a max over text tokens for each trajectory token and average those;
    this function only does the traj-token-per-text-token direction).
    Wrapping this in a bidirectional cross-entropy pairing loss (see
    local_unordered_contrastive_loss below) does not change that fact.

    For one (trajectory, text) pair: for every valid text content token,
    take the max cosine-ish dot-product similarity over all valid
    trajectory tokens, then average over valid text tokens. This is
    permutation-invariant in both token sets (order never enters the
    computation), which is the property this baseline exists to isolate.

    Args:
        traj_tok: (Bt, T, D) already-projected trajectory token embeddings.
        traj_mask: (Bt, T) bool, True at valid (non-pad, non-CLS) positions.
        text_tok: (Bx, L, D) already-projected text token embeddings.
        text_mask: (Bx, L) bool, True at valid (non-pad, non-special) tokens.
        chunk_size: number of trajectory rows processed per chunk, so the
            full (Bt, T, Bx, L) similarity tensor is never materialized at
            once -- only (chunk, T, Bx, L) is, bounding peak memory
            regardless of batch size.

    Returns:
        (Bt, Bx) float tensor, row=trajectory, column=text (fixed axis
        convention per user correction point 3). sim[i, j] = MaxSim score
        matching text j's content tokens against trajectory i's tokens.

    Raises:
        ValueError: if any row of traj_mask or text_mask has zero valid
            positions -- an empty valid set must never silently enter the
            max/mean (user correction point 4: no infinities reach the
            caller's cross-entropy, and zero-padding must never be used as
            a stand-in for "no valid tokens" since 0 can beat a legitimate
            negative cosine similarity).
    """
    if not traj_mask.any(dim=1).all():
        raise ValueError(
            "text_to_traj_maxsim_matrix: at least one trajectory row has "
            "zero valid (non-pad, non-CLS) tokens -- cannot compute MaxSim "
            "for it. Caller must filter or handle these rows explicitly, "
            "not rely on this function to fall back silently.")
    if not text_mask.any(dim=1).all():
        raise ValueError(
            "text_to_traj_maxsim_matrix: at least one text row has zero "
            "valid (non-pad, non-special) content tokens -- cannot "
            "compute MaxSim for it. Caller must filter or handle these "
            "rows explicitly (e.g. missing-text rows), not rely on this "
            "function to fall back silently.")

    traj_tok = F.normalize(traj_tok, dim=-1)
    text_tok = F.normalize(text_tok, dim=-1)
    Bt = traj_tok.shape[0]

    # Mask out invalid trajectory positions BEFORE the max, with -inf (not
    # zero -- zero can beat a legitimate negative cosine similarity and
    # would silently corrupt the max for rows with mostly-negative sims).
    neg_inf = torch.finfo(traj_tok.dtype).min

    rows = []
    for start in range(0, Bt, chunk_size):
        end = min(start + chunk_size, Bt)
        t_chunk = traj_tok[start:end]          # (c, T, D)
        t_mask_chunk = traj_mask[start:end]     # (c, T)
        # (c, T, D) x (D, Bx*L) -> (c, T, Bx, L)
        sim = torch.einsum('ctd,xld->ctxl', t_chunk, text_tok)
        sim = sim.masked_fill(~t_mask_chunk[:, :, None, None], neg_inf)
        max_over_traj = sim.max(dim=1).values          # (c, Bx, L)
        text_mask_f = text_mask.to(max_over_traj.dtype)  # (Bx, L)
        summed = (max_over_traj * text_mask_f[None]).sum(dim=-1)     # (c, Bx)
        denom = text_mask_f.sum(dim=-1).clamp(min=1.0)[None]          # (1, Bx)
        rows.append(summed / denom)
    return torch.cat(rows, dim=0)  # (Bt, Bx)


def local_unordered_contrastive_loss(traj_tok, traj_mask, text_tok, text_mask,
                                      temperature=0.05, logit_scale=None,
                                      chunk_size=32):
    """Single-positive (diagonal) pairing loss for the local_unordered
    alignment baseline, built on text_to_traj_maxsim_matrix.

    Uses the SAME single-positive-per-anchor pairing, temperature/
    logit_scale handling, and symmetric-mean aggregation as
    cross_modal_contrastive_loss -- the only thing that changes relative to
    M0 is the similarity function (pooled-vector dot product -> unordered
    token-set MaxSim). This is the exact pairing cross_modal_contrastive_loss
    uses; local_unordered must NOT combine this with multi_positive_contrastive_loss
    (enforced by the model/executor's mutual-exclusion checks, not here).

    Scoring the text->trajectory direction via sim.T (where sim is
    trajectory-rows/text-columns) means the text->trajectory MaxSim still
    maximizes over trajectory tokens, i.e. BOTH directions of this pairing
    loss use the same underlying trajectory-tokens-are-the-candidate-set
    MaxSim -- this is still a single directional similarity function, not a
    bidirectional Chamfer score (user correction point 3).

    Returns:
        scalar loss.
    """
    sim = text_to_traj_maxsim_matrix(
        traj_tok, traj_mask, text_tok, text_mask, chunk_size=chunk_size)
    if logit_scale is not None:
        scale = logit_scale.clamp(max=100.0)
    else:
        scale = 1.0 / temperature
    sim = sim * scale

    labels = torch.arange(sim.shape[0], device=sim.device)
    loss_r2t = F.cross_entropy(sim, labels)
    loss_t2r = F.cross_entropy(sim.T, labels)
    return (loss_r2t + loss_t2r) / 2.0


def _signature_pos_matrix(sig_ids, device):
    ids = list(sig_ids)
    return torch.tensor(
        [[1.0 if ids[i] == ids[j] else 0.0 for j in range(len(ids))]
         for i in range(len(ids))],
        dtype=torch.float32, device=device)


def multi_positive_contrastive_loss(z_traj, z_text, sig_ids=None,
                                     pos_matrix=None, anchor_weight=None,
                                     temperature=0.05, logit_scale=None,
                                     weight_normalize=True):
    """One-to-many supervised contrastive loss.

    For each trajectory anchor i, positives are every text j with
    pos_matrix[i, j] == 1 (default: every j whose semantic signature equals
    sig_ids[i], including i itself). The loss is the symmetric supervised
    contrastive objective in both trajectory->text and text->trajectory
    directions, so a coarse semantic description does not punish other
    legitimate trajectories sharing the same signature.

    Exactly one of `sig_ids` or `pos_matrix` must be given.

    Args:
        z_traj: (B, D)
        z_text: (B, D)
        sig_ids: list[str] length B, produced by parse_semantic_signature.
            Kept for backward compatibility; internally converted to the
            symmetric equality matrix _signature_pos_matrix() builds, which
            is numerically identical to this function's original (pre-
            relation-matrix) behavior.
        pos_matrix: (B, B) float tensor. pos_matrix[i, j] == 1 means text j
            is a positive for trajectory-anchor i (the traj->text
            direction). The text->traj direction uses pos_matrix.T, NOT a
            separately symmetrized matrix -- callers that need an
            asymmetric relation (e.g. after removing a one-directional
            road-order conflict) must pass that asymmetry in directly.
        anchor_weight: (B,) float tensor or None. Per-anchor loss weight,
            applied identically in both directions (row i of the
            traj->text loss and row i of the text->traj loss both use
            anchor_weight[i]). None is equivalent to all-ones, which
            reduces this function to a plain, unweighted .mean() over
            anchors -- byte-identical to the pre-weighting behavior.
        weight_normalize: if True (default), aggregate each direction's
            per-anchor loss as (w * per_anchor).sum() / w.sum() -- a
            weighted MEAN, so only the batch-RELATIVE weights matter. This
            is the existing A/B/C/D behavior (B/D's inverse_group_size mode
            relies on this default; do not change it for that path). If
            False, aggregate as (w * per_anchor).sum() with no division by
            w.sum() or batch size -- used by the B_fixed_coeff intervention
            (方向调整提案_ABCD实现进度.md "下一步" 第3点), where each
            anchor_weight[i] is a precomputed constant meant to hold row i's
            long-run average contribution fixed; re-dividing by the CURRENT
            batch's w.sum() would reintroduce the batch-composition-
            dependent jitter this intervention exists to remove. The
            num/denom clamp(min=1e-8) guards above are unaffected either
            way -- they are the function's only "no valid positive" /
            numerical-stability safeguard (there is no separate anchor
            mask), and both aggregation branches keep them.
    """
    assert (sig_ids is None) != (pos_matrix is None), (
        "pass exactly one of sig_ids or pos_matrix")
    z_traj = F.normalize(z_traj, dim=-1)
    z_text = F.normalize(z_text, dim=-1)
    if logit_scale is not None:
        scale = logit_scale.clamp(max=100.0)
    else:
        scale = 1.0 / temperature

    if pos_matrix is None:
        pos_matrix = _signature_pos_matrix(sig_ids, z_traj.device)

    if anchor_weight is None:
        w = torch.ones(pos_matrix.size(0), dtype=torch.float32,
                        device=z_traj.device)
    else:
        w = anchor_weight

    losses = []
    for q, k, pos in [(z_traj, z_text, pos_matrix),
                       (z_text, z_traj, pos_matrix.T)]:
        sim = q @ k.T * scale
        max_sim = sim.max(dim=1, keepdim=True).values.detach()
        exp_sim = (sim - max_sim).exp()
        denom = exp_sim.sum(dim=1).clamp(min=1e-8)
        num = (exp_sim * pos).sum(dim=1).clamp(min=1e-8)
        per_anchor = -(num.log() - denom.log())
        if weight_normalize:
            losses.append((w * per_anchor).sum() / w.sum().clamp(min=1e-8))
        else:
            losses.append((w * per_anchor).sum())
    return (losses[0] + losses[1]) / 2.0


def margin_contrastive_loss(z_traj, z_text, logit_scale=None, temperature=0.05, margin=0.2):
    """
    Margin-based contrastive loss to improve Recall@1.
    Penalizes cases where the hardest negative is closer than the positive by less than margin.

    Args:
        z_traj: (B, D) trajectory embeddings
        z_text: (B, D) text embeddings
        logit_scale: learnable scalar (exp of log-temperature), overrides temperature
        temperature: fallback scalar temperature
        margin: minimum gap between positive and hardest negative similarity

    Returns:
        scalar loss
    """
    z_traj = F.normalize(z_traj, dim=-1)
    z_text = F.normalize(z_text, dim=-1)

    B = z_traj.shape[0]
    # raw cosine similarities (no temperature scaling for margin computation)
    sim_matrix = torch.matmul(z_traj, z_text.T)  # (B, B)

    # positive similarity: diagonal
    pos_sim = sim_matrix.diagonal()  # (B,)

    # hardest negative per row (traj->text direction)
    neg_mask = ~torch.eye(B, dtype=torch.bool, device=z_traj.device)
    neg_sim_t2t = (sim_matrix * neg_mask.float() + (~neg_mask).float() * -1e9).max(dim=1).values

    # hardest negative per column (text->traj direction)
    neg_sim_t2r = (sim_matrix * neg_mask.float() + (~neg_mask).float() * -1e9).max(dim=0).values

    loss_t2t = F.relu(neg_sim_t2t - pos_sim + margin).mean()
    loss_t2r = F.relu(neg_sim_t2r - pos_sim + margin).mean()

    return (loss_t2t + loss_t2r) / 2.0


def anchor_alignment_loss(z_traj, z_text, anchor_emb, tau_a=0.1, eps=1e-8):
    """
    STEP6B / V2 doc Section 5.2: Semantic Anchor Alignment loss.

    Projects trajectory and text embeddings onto a shared, FROZEN-per-step
    bank of K city-agnostic semantic anchors (config/semantic_anchors.json),
    turning each embedding into a K-way categorical distribution over anchor
    affinity. Aligning these two distributions (instead of aligning z_traj
    and z_text directly, which cross_modal_contrastive_loss already does)
    gives the model an explicit, interpretable "functional semantics" channel
    that is NOT city-specific: the anchor descriptions never mention BJ /
    Porto / SF, so this loss cannot reward memorizing a per-city shortcut.

    p_T = softmax([cos(z_traj, a_1), ..., cos(z_traj, a_K)] / tau_a)
    p_W = softmax([cos(z_text, a_1), ..., cos(z_text, a_K)] / tau_a)
    L_anchor = JS(p_T || p_W)

    Args:
        z_traj: (B, D) trajectory embeddings (same proj_dim space as anchors)
        z_text: (B, D) text embeddings (same proj_dim space as anchors)
        anchor_emb: (K, D) anchor embeddings, K = number of semantic anchors.
            NOT a persistent nn.Parameter -- recomputed each forward pass from
            the live (still-training) text encoder + text_proj, so anchors
            track the current embedding space rather than a stale snapshot.
        tau_a: temperature for the anchor-affinity softmax. Lower = sharper
            (more confident) anchor assignment.
        eps: numerical floor to keep log() finite when a probability is ~0.

    Returns:
        scalar loss (JS divergence, in nats, >= 0)
    """
    z_traj = F.normalize(z_traj, dim=-1)
    z_text = F.normalize(z_text, dim=-1)
    anchor_emb = F.normalize(anchor_emb, dim=-1)

    logits_t = torch.matmul(z_traj, anchor_emb.T) / tau_a   # (B, K)
    logits_w = torch.matmul(z_text, anchor_emb.T) / tau_a   # (B, K)

    p_t = F.softmax(logits_t, dim=-1)
    p_w = F.softmax(logits_w, dim=-1)

    m = 0.5 * (p_t + p_w)
    # KL(p || m) with an eps floor -- standard numerically-safe JS decomposition.
    kl_t_m = (p_t * (torch.log(p_t + eps) - torch.log(m + eps))).sum(dim=-1)
    kl_w_m = (p_w * (torch.log(p_w + eps) - torch.log(m + eps))).sum(dim=-1)
    js = 0.5 * kl_t_m + 0.5 * kl_w_m   # (B,)
    return js.mean()


def get_loss_module(config):

    task = config['task']

    if (task == "imputation") or (task == "transduction"):
        return MaskedMSELoss(reduction='none')  # outputs loss for each batch element

    if task == "classification":
        return NoFussCrossEntropyLoss(reduction='none')  # outputs loss for each batch sample

    if task == "regression":
        return nn.MSELoss(reduction='none')  # outputs loss for each batch sample

    else:
        raise ValueError("Loss module for task '{}' does not exist".format(task))


def l2_reg_loss(model):
    """Returns the squared L2 norm of output layer of given model"""

    for name, param in model.named_parameters():
        if name == 'linear.weight':
            return torch.sum(torch.square(param))


class NoFussCrossEntropyLoss(nn.CrossEntropyLoss):
    """
    pytorch's CrossEntropyLoss is fussy: 1) needs Long (int64) targets only, and 2) only 1D.
    This function satisfies these requirements
    """

    def forward(self, inp, target):
        return F.cross_entropy(inp, target.long().squeeze(), weight=self.weight,
                               ignore_index=self.ignore_index, reduction=self.reduction)


class MaskedMSELoss(nn.Module):
    """ Masked MSE Loss
    """

    def __init__(self, reduction: str = 'mean'):

        super().__init__()

        self.reduction = reduction
        self.mse_loss = nn.MSELoss(reduction=self.reduction)

    def forward(self,
                y_pred: torch.Tensor, y_true: torch.Tensor, mask: torch.BoolTensor) -> torch.Tensor:
        """Compute the loss between a target value and a prediction.

        Args:
            y_pred: Estimated values
            y_true: Target values
            mask: boolean tensor with 0s at places where values should be ignored and 1s where they should be considered

        Returns
        -------
        if reduction == 'none':
            (num_active,) Loss for each active batch element as a tensor with gradient attached.
        if reduction == 'mean':
            scalar mean loss over batch as a tensor with gradient attached.
        """
        # for this particular loss, one may also elementwise multiply y_pred and y_true with the inverted mask
        masked_pred = torch.masked_select(y_pred, mask)
        masked_true = torch.masked_select(y_true, mask)
        return self.mse_loss(masked_pred, masked_true)


def masked_mae_loss(y_pred, y_true):
    mask = (y_true != 0).float()
    mask /= mask.mean()
    loss = torch.abs(y_pred - y_true)
    loss = loss * mask
    # trick for nans:
    # https://discuss.pytorch.org/t/how-to-set-nan-in-tensor-to-0/3918/3
    loss[loss != loss] = 0
    return loss.mean()


def masked_mae_torch(preds, labels, null_val=np.nan):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(torch.sub(preds, labels))
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def log_cosh_loss(preds, labels):
    loss = torch.log(torch.cosh(preds - labels))
    return torch.mean(loss)


def huber_loss(preds, labels, delta=1.0):
    residual = torch.abs(preds - labels)
    condition = torch.le(residual, delta)
    small_res = 0.5 * torch.square(residual)
    large_res = delta * residual - 0.5 * delta * delta
    return torch.mean(torch.where(condition, small_res, large_res))
    # lo = torch.nn.SmoothL1Loss()
    # return lo(preds, labels)


def quantile_loss(preds, labels, delta=0.25):
    condition = torch.ge(labels, preds)
    large_res = delta * (labels - preds)
    small_res = (1 - delta) * (preds - labels)
    return torch.mean(torch.where(condition, large_res, small_res))


def masked_mape_torch(preds, labels, null_val=np.nan):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs((preds - labels) / labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_mse_torch(preds, labels, null_val=np.nan):
    labels[torch.abs(labels) < 1e-4] = 0
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels.ne(null_val)
    mask = mask.float()
    mask /= torch.mean(mask)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.square(torch.sub(preds, labels))
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_rmse_torch(preds, labels, null_val=np.nan):
    labels[torch.abs(labels) < 1e-4] = 0
    return torch.sqrt(masked_mse_torch(preds=preds, labels=labels,
                                       null_val=null_val))


def r2_score_torch(preds, labels):
    preds = preds.cpu().flatten()
    labels = labels.cpu().flatten()
    return r2_score(labels, preds)


def explained_variance_score_torch(preds, labels):
    preds = preds.cpu().flatten()
    labels = labels.cpu().flatten()
    return explained_variance_score(labels, preds)


def masked_rmse_np(preds, labels, null_val=np.nan):
    return np.sqrt(masked_mse_np(preds=preds, labels=labels,
                   null_val=null_val))


def masked_mse_np(preds, labels, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        rmse = np.square(np.subtract(preds, labels)).astype('float32')
        rmse = np.nan_to_num(rmse * mask)
        return np.mean(rmse)


def masked_mae_np(preds, labels, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(preds, labels)).astype('float32')
        mae = np.nan_to_num(mae * mask)
        return np.mean(mae)


def masked_mape_np(preds, labels, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(labels)
        else:
            mask = np.not_equal(labels, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(
            preds, labels).astype('float32'), labels))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape)


def r2_score_np(preds, labels):
    preds = preds.flatten()
    labels = labels.flatten()
    return r2_score(labels, preds)


def explained_variance_score_np(preds, labels):
    preds = preds.flatten()
    labels = labels.flatten()
    return explained_variance_score(labels, preds)
