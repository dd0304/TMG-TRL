"""Optional spatial and local-time supervision for the M0 cross-modal runner."""
from __future__ import annotations

import json
import math
import random
import csv
from decimal import Decimal, InvalidOperation
from pathlib import Path

import torch

from libcity.model.local_phrase_interval import (
    multi_positive_interval_loss,
    swapped_time_matching_loss,
)


def _read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def canonical_source_id(value):
    """Normalize integer CSV IDs without floating-point precision loss."""
    value = str(value).strip()
    try:
        number = Decimal(value)
    except InvalidOperation:
        return value
    if number.is_finite() and number == number.to_integral_value():
        return str(int(number))
    return value


class LocalAlignmentHook:
    """Computes local losses using already-encoded global-batch tokens.

    Temporal examples are sampled from the frozen exact-route pair list at a
    fixed interval. Their repetition and update counts are exposed in state.
    """

    def __init__(self, city, spatial_path, time_path, train_dataset,
                 active=True, temporal_every=16, spatial_weight=0.5,
                 temporal_weight=1.0, seed=0, collate_fn=None):
        self.city = city
        self.active = bool(active)
        self.temporal_every = max(1, int(temporal_every))
        self.spatial_weight = float(spatial_weight)
        self.temporal_weight = float(temporal_weight)
        self.train_dataset = train_dataset
        if collate_fn is None:
            raise ValueError('LocalAlignmentHook requires the owning DataLoader.collate_fn')
        self.collate_fn = collate_fn
        # Labels store the original CSV `id`, while LibCity batches expose
        # zero-based positions. Build and validate the explicit conversion.
        with Path(train_dataset.data_path).open(encoding='utf-8', newline='') as f:
            source_ids = [canonical_source_id(r['id']) for r in csv.DictReader(f, delimiter=';')]
        if len(source_ids) < len(train_dataset):
            raise ValueError('raw train CSV has fewer rows than the LibCity dataset')
        self.source_id_by_position = source_ids[:len(train_dataset)]
        self.position_by_source_id = {value: i for i, value in enumerate(self.source_id_by_position)}
        if len(self.position_by_source_id) != len(self.source_id_by_position):
            raise ValueError('duplicate source ids in raw train CSV')
        self.spatial_by_row = {}
        self.spatial_input_questions = 0
        self.spatial_unmapped_questions = 0
        for row in _read_jsonl(spatial_path):
            if row.get('city') != city:
                continue
            self.spatial_input_questions += 1
            source_id = canonical_source_id(row['row_id'])
            if source_id not in self.position_by_source_id:
                self.spatial_unmapped_questions += 1
                continue
            self.spatial_by_row.setdefault(source_id, []).append(row)
        self.time_rows = [r for r in _read_jsonl(time_path) if r.get('city') == city]
        missing_time_ids = sorted({canonical_source_id(r[key])
                                   for r in self.time_rows
                                   for key in ('source_row_a', 'source_row_b')
                                   if canonical_source_id(r[key]) not in self.position_by_source_id})
        if missing_time_ids:
            raise ValueError(f'{city}: time labels reference IDs absent from the loaded split: '
                             f'{missing_time_ids[:20]} (total={len(missing_time_ids)})')
        self.time_cursor = 0
        self.time_pair_uses = {}
        self.time_branch_updates = 0
        self.spatial_queries = 0
        self.rng = random.Random(seed)

    def state_dict(self):
        return {'time_cursor': self.time_cursor,
                'time_pair_uses': dict(self.time_pair_uses),
                'time_branch_updates': self.time_branch_updates,
                'spatial_queries': self.spatial_queries,
                'rng_state': self.rng.getstate()}

    def load_state_dict(self, state):
        self.time_cursor = int(state['time_cursor'])
        self.time_pair_uses = dict(state['time_pair_uses'])
        self.time_branch_updates = int(state['time_branch_updates'])
        self.spatial_queries = int(state['spatial_queries'])
        self.rng.setstate(state['rng_state'])

    def _spatial_loss(self, model, local, row_inds, device):
        if local is None or not hasattr(model, 'local_phrase_interval_head'):
            raise RuntimeError('Joint mode requires local trajectory tokens and local_phrase_interval_head')
        tokens = local['raw_tokens']
        selected = []
        for batch_i, row_id in enumerate(row_inds):
            source_id = self.source_id_by_position[int(row_id)]
            for q in self.spatial_by_row.get(source_id, ()):
                if q.get('label_state') == 'evidence_insufficient':
                    continue
                intervals = q.get('candidate_intervals') or []
                positives = q.get('positive_intervals') or []
                if intervals and positives:
                    selected.append((batch_i, q, intervals, positives))
        if not selected:
            return tokens.sum() * 0.0, 0
        texts = [q['query'] for _, q, _, _ in selected]
        phrases = model.text_encoder(texts)
        losses = []
        for i, (batch_i, _, intervals, positives) in enumerate(selected):
            valid_len = int(local['token_mask'][batch_i].sum().item())
            intervals = [(int(a), int(b)) for a, b in intervals
                         if 0 <= int(a) < int(b) <= valid_len]
            positive_set = {(int(a), int(b)) for a, b in positives}
            positive_mask = [x in positive_set for x in intervals]
            if not intervals or not any(positive_mask):
                continue
            interval_tensor = torch.tensor(intervals, dtype=torch.long, device=device)[None]
            score = model.local_phrase_interval_head.score(
                tokens[batch_i:batch_i + 1], phrases[i:i + 1], interval_tensor)
            mask = torch.tensor([positive_mask], dtype=torch.bool, device=device)
            losses.append(multi_positive_interval_loss(score, mask))
        if not losses:
            return tokens.sum() * 0.0, 0
        self.spatial_queries += len(losses)
        return torch.stack(losses).mean(), len(losses)

    def _time_loss(self, model, graph_dict, device):
        if not self.time_rows:
            return next(model.parameters()).sum() * 0.0, {}
        row = self.time_rows[self.time_cursor % len(self.time_rows)]
        self.time_cursor += 1
        self.time_pair_uses[row['case_id']] = self.time_pair_uses.get(row['case_id'], 0) + 1
        source_ids = [canonical_source_id(row['source_row_a']), canonical_source_id(row['source_row_b'])]
        missing = [x for x in source_ids if x not in self.position_by_source_id]
        if missing:
            raise ValueError(f'time pair references unknown source ids: {missing}')
        indices = [self.position_by_source_id[x] for x in source_ids]
        items = [self.train_dataset[i] for i in indices]
        tb = self.collate_fn(items)
        evidence = tb[13]
        clean = evidence['clean'].to(device)
        mask = evidence['mask'].to(device)
        temporal = evidence['temporal'].to(device)
        _, tokens = model._encode_traj(clean, mask, temporal, [], graph_dict,
                                       output_hidden_states=False, return_tokens=True)
        tokens = tokens[:, 1:]
        lengths = mask[:, 1:].sum(dim=1).long()
        if int(lengths.min().item()) < 2:
            return tokens.sum() * 0.0, {'time_pair': row['case_id'], 'skipped': 'short'}
        # Exact-route pairs share the road sequence and midpoint by construction.
        n = int(lengths.min().item())
        mid = max(1, n // 2)
        interval_front = torch.tensor([[[0, mid]]], dtype=torch.long, device=device)
        interval_back = torch.tensor([[[mid, n]]], dtype=torch.long, device=device)
        values = [float(row['target_a_front_minutes']),
                  float(row['target_a_back_minutes']),
                  float(row['target_b_front_minutes']),
                  float(row['target_b_back_minutes'])]
        phrases = [
            f"The first half took about {values[0]:g} minutes.",
            f"The second half took about {values[1]:g} minutes.",
            f"The first half took about {values[2]:g} minutes.",
            f"The second half took about {values[3]:g} minutes.",
        ]
        text = model.text_encoder(phrases)
        head = model.local_phrase_interval_head

        def pair_score(traj_i, front_i, back_i):
            t = tokens[traj_i:traj_i + 1]
            # Keep the batch dimension: swapped_time_matching_loss expects
            # four one-dimensional score tensors, even for a single pair.
            front = head.score(t, text[front_i:front_i + 1], interval_front).reshape(-1)
            back = head.score(t, text[back_i:back_i + 1], interval_back).reshape(-1)
            return front + back

        aa = pair_score(0, 0, 1)
        ab = pair_score(0, 2, 3)
        ba = pair_score(1, 0, 1)
        bb = pair_score(1, 2, 3)
        loss = swapped_time_matching_loss(aa, ab, ba, bb)
        self.time_branch_updates += 1
        return loss, {'time_pair': row['case_id'], 'time_pair_uses': self.time_pair_uses[row['case_id']]}

    def loss(self, model, row_inds, local_alignment, graph_dict, batch_index):
        local = local_alignment
        device = local['raw_tokens'].device if local is not None else next(model.parameters()).device
        zero = next(model.parameters()).sum() * 0.0
        if not self.active:
            return zero, {'active': False, 'spatial_queries': 0, 'time_update': False}
        spatial_loss, spatial_count = self._spatial_loss(model, local, row_inds, device)
        temporal_loss, temporal_stats = zero, {}
        run_time = (batch_index % self.temporal_every == 0)
        if run_time:
            temporal_loss, temporal_stats = self._time_loss(model, graph_dict, device)
        total = self.spatial_weight * spatial_loss + self.temporal_weight * temporal_loss
        return total, {'active': True, 'spatial_queries': spatial_count,
                       'spatial_loss': float(spatial_loss.detach()),
                       'time_update': run_time,
                       'time_loss': float(temporal_loss.detach()), **temporal_stats}

    @torch.no_grad()
    def evaluate_dev(self, model, graph_dict, batch_size=64, max_examples=0):
        """Evaluate spatial ranking and swapped-time matching on frozen eval data."""
        model.eval()
        device = next(model.parameters()).device
        positions_by_id = self.position_by_source_id
        spatial_rows = [q for rows in self.spatial_by_row.values() for q in rows]
        if max_examples:
            spatial_rows = spatial_rows[:max_examples]
        all_spatial_count = sum(len(rows) for rows in self.spatial_by_row.values())
        spatial_counts = {'total': len(spatial_rows), 'mapped': 0, 'unique': 0,
                          'multiple': 0, 'insufficient': 0, 'hit': 0, 'ties': 0}
        spatial_by_state = {}
        ious = []
        by_position = {}
        for q in spatial_rows:
            if q.get('label_state') == 'evidence_insufficient':
                spatial_counts['insufficient'] += 1
                continue
            source_id = canonical_source_id(q['row_id'])
            pos = positions_by_id.get(source_id)
            if pos is None:
                continue
            spatial_counts['mapped'] += 1
            state = q.get('label_state', 'unique')
            spatial_counts[state] = spatial_counts.get(state, 0) + 1
            spatial_by_state.setdefault(state, {'mapped': 0, 'evaluable': 0, 'hit': 0})
            spatial_by_state[state]['mapped'] += 1
            by_position.setdefault(pos, []).append(q)

        dataset = self.train_dataset
        positions = list(by_position)
        for start in range(0, len(positions), max(1, int(batch_size))):
            batch_positions = positions[start:start + batch_size]
            items = [dataset[p] for p in batch_positions]
            batch = self.collate_fn(items)
            evidence = batch[13]
            _, tokens = model._encode_traj(
                evidence['clean'].to(device), evidence['mask'].to(device),
                evidence['temporal'].to(device), [], graph_dict,
                output_hidden_states=False, return_tokens=True)
            tokens = tokens[:, 1:]
            for local_i, pos in enumerate(batch_positions):
                for q in by_position[pos]:
                    candidates = q.get('candidate_intervals') or []
                    positives = {(int(a), int(b)) for a, b in q.get('positive_intervals', [])}
                    valid_len = int(evidence['mask'][local_i, 1:].sum().item())
                    candidates = [[int(a), int(b)] for a, b in candidates
                                  if 0 <= int(a) < int(b) <= valid_len]
                    if not candidates or not positives:
                        continue
                    state = q.get('label_state', 'unique')
                    spatial_by_state[state]['evaluable'] += 1
                    phrase = model.text_encoder([q['query']])
                    intervals = torch.tensor(candidates, dtype=torch.long,
                                             device=device)[None]
                    scores = model.local_phrase_interval_head.score(
                        tokens[local_i:local_i + 1], phrase, intervals)[0]
                    max_score = scores.max()
                    winners = torch.nonzero(scores >= max_score - 1e-8).flatten().tolist()
                    if len(winners) > 1:
                        spatial_counts['ties'] += 1
                    pred_idx = winners[0]
                    pred = tuple(candidates[pred_idx])
                    if any(tuple(candidates[w]) in positives for w in winners):
                        spatial_counts['hit'] += 1
                        spatial_by_state[state]['hit'] += 1
                    best_iou = 0.0
                    for a, b in positives:
                        inter = max(0, min(pred[1], b) - max(pred[0], a))
                        union = max(pred[1], b) - min(pred[0], a)
                        best_iou = max(best_iou, inter / union if union else 0.0)
                    ious.append(best_iou)

        spatial_counts['evaluable'] = sum(x['evaluable'] for x in spatial_by_state.values())
        if any(q.get('label_state') != 'evidence_insufficient' for q in spatial_rows) and not spatial_counts['evaluable']:
            raise ValueError(f'{self.city}: spatial eval has labeled questions but zero evaluable intervals; '
                             'check source ID normalization and visible interval boundaries')
        spatial_counts['candidate_coverage'] = spatial_counts['evaluable'] / max(1, spatial_counts['mapped'])
        spatial_counts['hit_at_1'] = spatial_counts['hit'] / max(1, spatial_counts['evaluable'])
        spatial_counts['tie_rate'] = spatial_counts['ties'] / max(1, spatial_counts['evaluable'])
        for state, counts in spatial_by_state.items():
            counts['hit_at_1'] = counts['hit'] / max(1, counts['evaluable'])
        spatial_counts['mean_best_iou'] = sum(ious) / max(1, len(ious))

        time_results = []
        time_rows = self.time_rows[:max_examples] if max_examples else self.time_rows
        for row in time_rows:
            ids = [canonical_source_id(row.get('source_row_a', '')),
                   canonical_source_id(row.get('source_row_b', ''))]
            if any(x not in positions_by_id for x in ids):
                continue
            positions = [positions_by_id[x] for x in ids]
            items = [dataset[p] for p in positions]
            batch = self.collate_fn(items)
            evidence = batch[13]
            _, tokens = model._encode_traj(
                evidence['clean'].to(device), evidence['mask'].to(device),
                evidence['temporal'].to(device), [], graph_dict,
                output_hidden_states=False, return_tokens=True)
            tokens = tokens[:, 1:]
            lengths = evidence['mask'][:, 1:].sum(dim=1).long()
            n = int(lengths.min().item())
            if n < 2:
                continue
            mid = max(1, n // 2)
            front = torch.tensor([[[0, mid]]], dtype=torch.long, device=device)
            back = torch.tensor([[[mid, n]]], dtype=torch.long, device=device)
            values = [float(row[f'target_{c}_{part}_minutes'])
                      for c in ('a', 'b') for part in ('front', 'back')]
            phrases = [f"The first half took about {values[0]:g} minutes.",
                       f"The second half took about {values[1]:g} minutes.",
                       f"The first half took about {values[2]:g} minutes.",
                       f"The second half took about {values[3]:g} minutes."]
            text = model.text_encoder(phrases)
            head = model.local_phrase_interval_head

            def score(traj_i, front_i, back_i):
                return (head.score(tokens[traj_i:traj_i + 1], text[front_i:front_i + 1], front).item()
                        + head.score(tokens[traj_i:traj_i + 1], text[back_i:back_i + 1], back).item())

            matrix = [[score(0, 0, 1), score(0, 2, 3)],
                      [score(1, 0, 1), score(1, 2, 3)]]
            row_correct = [matrix[0][0] > matrix[0][1], matrix[1][1] > matrix[1][0]]
            col_correct = [matrix[0][0] > matrix[1][0], matrix[1][1] > matrix[0][1]]
            tied = any(matrix[i][0] == matrix[i][1] for i in range(2)) or any(
                matrix[0][j] == matrix[1][j] for j in range(2))
            time_results.append({'case_id': row.get('case_id'), 'scores': matrix,
                                 'trajectory_to_text_both_correct': all(row_correct),
                                 'text_to_trajectory_both_correct': all(col_correct),
                                 'four_query_all_correct': all(row_correct + col_correct),
                                 'tie': tied})
        temporal = {
            'pairs': len(time_results),
            'trajectory_to_text_both_accuracy': sum(x['trajectory_to_text_both_correct'] for x in time_results) / max(1, len(time_results)),
            'text_to_trajectory_both_accuracy': sum(x['text_to_trajectory_both_correct'] for x in time_results) / max(1, len(time_results)),
            'four_query_all_correct_rate': sum(x['four_query_all_correct'] for x in time_results) / max(1, len(time_results)),
            'ties': sum(x['tie'] for x in time_results),
            'details': time_results,
        }
        spatial_counts['available_total'] = all_spatial_count
        spatial_counts['input_total'] = self.spatial_input_questions
        spatial_counts['source_unmapped_questions'] = self.spatial_unmapped_questions
        return {'spatial': spatial_counts, 'spatial_by_label_state': spatial_by_state,
                'temporal': temporal}
