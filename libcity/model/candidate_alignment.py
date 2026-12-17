"""Differentiable evidence scorer and losses shared by train/eval/diagnostics.

No map facts or rule verdicts enter score_matrix. Axes: trajectory x query.
The road prototype uses fixed multi-scale contiguous spans (not truth classes).
"""
import torch
import torch.nn.functional as F


def validate_candidate_config(config):
    forbidden = ('multi_positive', 'margin_ratio', 'hard_neg_ratio', 'queue_size',
                 'aux_ratio_anchor', 'aux_ratio_dual_align', 'aux_ratio',
                 'aux_ratio_dest_region', 'aux_ratio_duration', 'aux_ratio_user')
    active = [key for key in forbidden if config.get(key, 0)]
    if config.get('anchor_reweight_mode', 'none') != 'none':
        active.append('anchor_reweight_mode')
    if active:
        raise ValueError('candidate_full cannot mix legacy supervision: ' + ', '.join(active))
    w = float(config.get('candidate_local_weight', 0.5))
    if not 0 <= w <= 1:
        raise ValueError('candidate_local_weight must be in [0,1]')
    if config.get('candidate_backend', 'structured') == 'structured' and not config.get('use_L', True) and not config.get('use_R', True) and w != 0:
        raise ValueError('global-only candidate control requires local_weight=0')


def known_bce(scores, states, scale, bias):
    """Balanced P/N loss; U entries have exactly zero gradient."""
    if scores.shape != states.shape:
        raise ValueError('score/state axes do not match')
    parts = []
    for state in (1, -1):
        mask = states == state
        if mask.any():
            logits = (scores[mask] - bias) * scale
            parts.append(F.binary_cross_entropy_with_logits(
                logits, torch.full_like(logits, float(state == 1))))
    return torch.stack(parts).mean() if parts else scores.sum() * 0


def masked_set_loss(scores, states, scale):
    """P-vs-(P+N) contrastive loss, never include U in either denominator."""
    losses = []
    logits = scores * scale
    for x, labels in ((logits, states), (logits.T, states.T)):
        valid = (labels == 1).any(-1) & (labels == -1).any(-1)
        if valid.any():
            x, labels = x[valid], labels[valid]
            pos = x.masked_fill(labels != 1, -torch.inf).logsumexp(-1)
            den = x.masked_fill(labels == 0, -torch.inf).logsumexp(-1)
            losses.append((den - pos).mean())
    return torch.stack(losses).mean() if losses else scores.sum() * 0


def _span_embeddings(tokens, widths):
    n = tokens.shape[1]
    starts, ends = [], []
    for w in widths:
        if w <= n:
            s = torch.arange(0, n - w + 1, max(1, w // 2), device=tokens.device)
            starts.append(s)
            ends.append(s + w - 1)
    starts, ends = torch.cat(starts), torch.cat(ends)
    prefix = F.pad(tokens.cumsum(1), (0, 0, 1, 0))
    spans = (prefix[:, ends + 1] - prefix[:, starts]) / (ends - starts + 1)[None, :, None]
    return F.normalize(spans, dim=-1), starts, ends


def score_matrix(traj_global, text_global, tokens, token_mask, query_atoms,
                 queries, use_L=True, use_R=True, local_weight=0.5,
                 widths=(1, 4, 16), chunk_size=16):
    """query_atoms[q][c] is (n_attributes,D); returns global/local/structured/full.

    L requires attributes to share one span. R uses max-min DP with strictly
    nonoverlapping spans for ordered conditions, plus exact endpoint roles.
    This is a soft neural compatibility, not a claimed hard logical gate.
    -L uses singleton evidence (R remains legal); -R removes role/order and
    uses mean aggregation. An unparsed query uses its global fallback, and
    receives no fabricated positive label.
    """
    if chunk_size < 1 or not widths or 1 not in widths:
        raise ValueError('positive chunk_size and singleton span required')
    if not token_mask.any(1).all():
        raise ValueError('empty trajectory evidence')
    # The clean data path has CLS removed and right padding only.
    expected = torch.arange(token_mask.shape[1], device=token_mask.device)[None] < token_mask.sum(1)[:, None]
    if not torch.equal(token_mask.bool(), expected):
        raise ValueError('candidate evidence must be contiguous, right-padded, and CLS-free')
    global_score = F.normalize(traj_global, dim=-1) @ F.normalize(text_global, dim=-1).T
    if not use_L and not use_R and local_weight == 0:
        zero = global_score * 0
        return {'global': global_score, 'local': zero, 'relation': zero,
                'full': global_score, 'conditions': [[] for q in queries]}
    query_blocks = []
    for qfirst in range(0, len(queries), 32):
        qs = queries[qfirst:qfirst + 32]
        qa = query_atoms[qfirst:qfirst + 32]
        nc = max(1, max(len(q['conditions']) for q in qs))
        na = max([1] + [len(a) for cs in qa for a in cs])
        atom_tensor, masks, roles = [], [], []
        for q, cs in zip(qs, qa):
            padded = [F.pad(a, (0, 0, 0, na - len(a))) for a in cs]
            padded += [tokens.new_zeros(na, tokens.shape[-1])] * (nc - len(cs))
            atom_tensor.append(torch.stack(padded))
            masks.append([[j < len(a) for j in range(na)] for a in cs]
                         + [[False] * na] * (nc - len(cs)))
            roles.append([{'order': 1, 'start': 2, 'end': 3, 'any': 4}[c['role']]
                          for c in q['conditions']] + [0] * (nc - len(cs)))
        at = F.normalize(torch.stack(atom_tensor), dim=-1)
        am = torch.tensor(masks, dtype=torch.bool, device=tokens.device)
        roles = torch.tensor(roles, device=tokens.device)
        cm = roles != 0
        query_blocks.append((qs, nc, at, am, roles, cm))
    local_rows, relation_rows = [], []
    # Pair chunks on both axes; no per-query neural kernel loop.
    for first in range(0, len(tokens), chunk_size):
        t = tokens[first:first + chunk_size]
        lengths = token_mask[first:first + chunk_size].sum(1)
        spans, starts, ends = _span_embeddings(t, widths if use_L else (1,))
        valid = ends[None] < lengths[:, None]
        local_columns, relation_columns, condition_columns = [], [], []
        for qs, nc, at, am, roles, cm in query_blocks:
            sim = torch.einsum('bsd,qcad->bqcas', spans, at)
            if use_L:
                match = sim.masked_fill(~am[None, :, :, :, None], 2.).amin(3)
                unord = match.masked_fill(~valid[:, None, None, :], -2.).amax(-1)
            else:
                independent = sim.masked_fill(~valid[:, None, None, None, :], -2.).amax(-1)
                independent = (independent * am[None]).sum(-1) / am.sum(-1).clamp(min=1)[None]
                match = ((sim * am[None, :, :, :, None]).sum(3)
                         / am.sum(-1).clamp(min=1)[None, :, :, None] + independent[..., None]) / 2
                unord = independent
            local_columns.append((unord * cm[None]).sum(-1) / cm.sum(-1).clamp(min=1)[None])
            condition_columns.extend([unord[:, qi, :len(q['conditions'])] for qi, q in enumerate(qs)])
            legal = valid[:, None, None, :].expand(-1, len(qs), nc, -1)
            start_mask = (starts == 0) & (ends == 0)
            end_mask = starts[None] == lengths[:, None] - 1
            legal = legal & torch.where((roles == 2)[None, :, :, None], start_mask[None, None, None, :], True)
            legal = legal & torch.where((roles == 3)[None, :, :, None], end_mask[:, None, None, :], True)
            evidence = match.masked_fill(~legal, -2.)
            best = evidence.amax(-1)
            endpoint = best.masked_fill(~((roles == 2) | (roles == 3) | (roles == 4))[None], 2.).amin(-1)
            dp = t.new_full((len(t), len(qs), len(starts)), -2.)
            seen = torch.zeros(len(qs), dtype=torch.bool, device=t.device)
            for ci in range(nc):
                active = roles[:, ci] == 1
                by_end = dp.new_full((len(t), len(qs), t.shape[1]), -2.)
                by_end = by_end.scatter_reduce(2, ends[None, None].expand(len(t), len(qs), -1),
                                              dp, reduce='amax', include_self=True)
                prefix = F.pad(by_end.cummax(-1).values, (1, 0), value=-2.)
                step = torch.minimum(prefix[:, :, starts], evidence[:, :, ci])
                step = torch.where(seen[None, :, None], step, evidence[:, :, ci])
                dp = torch.where(active[None, :, None], step, dp)
                seen = seen | active
            ordered = torch.where(seen[None], dp.amax(-1), 2.)
            relation_columns.append(torch.minimum(ordered, endpoint))
        local_rows.append(torch.cat(local_columns, 1))
        relation_rows.append(torch.cat(relation_columns, 1))
        if first == 0:
            condition_rows = [[[] for c in q['conditions']] for q in queries]
        for qi, per_cond in enumerate(condition_columns):
            for ci in range(per_cond.shape[1]):
                condition_rows[qi][ci].append(per_cond[:, ci])
    local, relation = torch.cat(local_rows), torch.cat(relation_rows)
    structural = relation if use_R else local
    supported = global_score.new_tensor([bool(q['conditions']) for q in queries])[None]
    full = (1 - local_weight) * global_score + local_weight * structural
    full = torch.where(supported.bool(), full, global_score)
    conditions = [[torch.cat(chunks) for chunks in cs] for cs in condition_rows]
    return {'global': global_score, 'local': local, 'relation': relation, 'full': full,
            'conditions': conditions}


def candidate_objective(scores, states, scale, bias, use_G=True, use_L=True,
                        use_R=True, refinements=(), weights=(1., 0.5, 0.5, 0.5),
                        primary_count=None, local_states=None, include_full=None, edits=(),
                        collect_diagnostics=True):
    """All supervised score branches share the same P/N/U mask when G is on."""
    n = primary_count or scores['full'].shape[0]
    if not use_G:
        # Explicit training ablation: original diagonal single-positive objective.
        def paired(s):
            s = s[:, :n] * scale
            labels = torch.arange(n, device=s.device)
            return (F.cross_entropy(s, labels) + F.cross_entropy(s.T, labels)) / 2
        terms = {'global': paired(scores['global']), 'full': paired(scores['full'])}
        if use_L:
            terms['local'] = paired(scores['local'])
        if use_R:
            terms['relation'] = paired(scores['relation'])
    else:
        terms = {'global': known_bce(scores['global'], states, scale, bias),
                 'full': known_bce(scores['full'], states, scale, bias)}
        # Full-query P/N labels are NOT a valid target for each unordered
        # local score: an order violation may contain all the local attributes.
        # Local score is trained through Full and R; no false local negatives.
        if use_R:
            terms['relation'] = known_bce(scores['relation'], states, scale, bias)
        terms['set'] = masked_set_loss(scores['full'], states, scale)
        if use_L and local_states is not None:
            pairs = [(s, labels) for qs, qlabels in zip(scores['conditions'], local_states)
                     for s, labels in zip(qs, qlabels)]
            if pairs:
                terms['local'] = known_bce(torch.cat([s for s, _ in pairs]),
                                           torch.cat([labels for _, labels in pairs]), scale, bias)
        prob = torch.sigmoid((scores['full'] - bias) * scale)
        if refinements:
            indices = torch.tensor(refinements, device=states.device)
            fine, coarse = indices[:, 0], indices[:, 1]
            valid = (states[:, fine] != 0) & (states[:, coarse] != 0)
            counts = valid.sum(0)
            penalties = F.relu(prob[:, fine] - prob[:, coarse]).square()
            per_pair = (penalties * valid).sum(0) / counts.clamp(min=1)
            terms['set'] = terms['set'] + per_pair.sum() / (counts > 0).sum().clamp(min=1)
    # R's verified minimal-edit supervision survives -G. G controls the
    # query-adaptive cross-pair sets/refinements, not the existence of R loss.
    if use_R:
        if edits:
            owners = torch.tensor([e[0] for e in edits], device=states.device)
            edited = torch.tensor([e[1] for e in edits], device=states.device)
            valid = (states[owners, owners] == 1) & (states[owners, edited] == -1)
            if valid.any():
                owners, edited = owners[valid], edited[valid]
                edit_loss = F.softplus((scores['relation'][owners, edited]
                                       - scores['relation'][owners, owners] + .1) * scale).mean()
                terms['relation'] = terms.get('relation', scores['relation'].sum() * 0) + edit_loss
    wg, wl, wr, ws = weights
    total = wg * terms['global']
    train_full = (use_L or use_R) if include_full is None else include_full
    if train_full:
        total = total + terms['full']
    total = total + wl * terms.get('local', total * 0) + wr * terms.get('relation', total * 0)
    total = total + ws * terms.get('set', total * 0)
    # Converting CUDA tensors to Python scalars synchronizes the device.
    return total, ({k: float(v.detach()) for k, v in terms.items()}
                   if collect_diagnostics else {})
