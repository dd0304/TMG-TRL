"""Historical forward-only tensor and temporal scoring helpers. No CLI."""
import argparse
import ast
import csv
import hashlib
import math
import os
from pathlib import Path
import sys
sys.dont_write_bytecode = True
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('USE_TF', '0')
from common import receipt, source, labels, dump, read, sha, csv_write

CONTROLS = ('original', 'unified_time', 'swapped_time', 'identical_input')


def metrics(m, swapped=False):
    # Swapping timestamp arrays swaps gold trip identities; columns stay fixed.
    if swapped:
        m = [m[1], m[0]]
    a, b = m[0]
    c, d = m[1]
    tq = [a > b, d > c]
    dq = [a > c, d > b]
    margin = a + d - b - c
    return dict(t2d_query=sum(tq) / 2, d2t_query=sum(dq) / 2,
                t2d_both=int(all(tq)), d2t_both=int(all(dq)), all4=int(all(tq + dq)),
                assignment=int(margin > 0), assignment_margin=margin,
                assignment_tie=int(margin == 0))


def selected_rows(path, ids, canonical):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f, delimiter=';'):
            key = canonical(row['id'])
            if key not in ids:
                continue
            if key in result:
                raise ValueError(f'Duplicate selected source id {key}')
            roads = [int(x) for x in ast.literal_eval(row['path'])]
            times = [float(x) for x in ast.literal_eval(row['tlist'])]
            if len(roads) != len(times) or not 8 <= len(roads) <= 127 or not all(map(math.isfinite, times)):
                raise ValueError(f'Invalid selected source {key}')
            if any(a > b for a, b in zip(times, times[1:])):
                raise ValueError('Decreasing timestamps')
            result[key] = dict(roads=roads, times=times, user=canonical(row['usr_id']))
    if set(result) != ids:
        raise ValueError(f'Missing {len(ids - set(result))} source IDs')
    return result


def make_inputs(rows, vocab, seq_len, device, shared, torch):
    items, stats = shared.features(rows, vocab, seq_len)
    if stats['unknown_road_tokens']:
        raise ValueError('Selected route contains unknown roads')
    x = torch.full((2, seq_len, 5), vocab.pad_index, dtype=torch.long, device=device)
    mask = torch.zeros((2, seq_len), dtype=torch.bool, device=device)
    for j, item in enumerate(items):
        x[j, :len(item)] = item.to(device)
        mask[j, :len(item)] = True
    temporal = (x[:, :, 1, None] - x[:, None, :, 1]).abs()
    temporal.masked_fill_(~(mask[:, :, None] & mask[:, None, :]), 0)
    return x, mask, temporal


def evaluate_pair(model, graph, vocab, seq_len, rows, label, control, shared, torch, device):
    rows = [dict(x, times=list(x['times'])) for x in rows]
    if rows[0]['roads'] != rows[1]['roads']:
        raise ValueError('Exact-route control violated')
    if control == 'unified_time':
        rows[1]['times'] = list(rows[0]['times'])
    elif control == 'swapped_time':
        rows[0]['times'], rows[1]['times'] = rows[1]['times'], rows[0]['times']
    elif control == 'identical_input':
        rows[1] = rows[0]
    x, mask, temporal = make_inputs(rows, vocab, seq_len, device, shared, torch)
    _, tokens = model._encode_traj(x, mask, temporal, [], graph,
                                 output_hidden_states=False, return_tokens=True)
    tokens = tokens[:, 1:]
    n = len(rows[0]['roads'])
    mid = n // 2
    intervals = [torch.tensor([[[a, b]]], device=device) for a, b in [(0, mid), (mid, n)]]
    values = [float(label[f'target_{c}_{part}_minutes']) for c in ('a', 'b') for part in ('front', 'back')]
    phrases = [f'The {part} half took about {v:g} minutes.' for part, v in zip(['first', 'second'] * 2, values)]
    text = model.text_encoder(phrases)
    components, matrix = [], []
    for i in range(2):
        row_scores = []
        for j in range(2):
            parts = [model.local_phrase_interval_head.score(tokens[i:i+1], text[2*j+k:2*j+k+1], intervals[k]).item() for k in range(2)]
            components.extend(parts)
            row_scores.append(sum(parts))
        matrix.append(row_scores)
    if not all(math.isfinite(v) for row in matrix for v in row):
        raise ValueError('Nonfinite temporal scores')
    identical = bool(torch.equal(x[0], x[1]) and torch.equal(mask[0], mask[1]) and torch.equal(temporal[0], temporal[1]))
    if control == 'identical_input' and (not identical or max(abs(matrix[0][j] - matrix[1][j]) for j in range(2)) > 1e-5):
        raise ValueError('Identical-input sanity check failed')
    return dict(case_id=label['case_id'], control=control, scores=matrix, components=components,
                identical_inputs=identical, input_sha256=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
                metrics=metrics(matrix, control == 'swapped_time'))


