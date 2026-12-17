"""Downstream adaptation of the 20261119 complete upstream, with historical best recipes."""

import argparse

import ast

from collections import Counter

import csv

import datetime

import hashlib

import json

import math

import os

from pathlib import Path

import random

import sys

os.environ.setdefault('USE_TF', '0')

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))

import numpy as np

import torch

from torch.utils.data import DataLoader, Dataset

EXPERIMENT = 'upstream_joint_downstream_v1_20261121'

TAG = 'local_alignment_scratch_v1_porto_s20261114'

PAPER_COMMIT = '8b44ccf4dbe90e8fd8ceab5fcc2a93ec2b3c38f9'

def integer(value):
    from libcity.data.train_eval_eta import parse_integer_field
    return parse_integer_field(value, 'integer')

class TaskData(Dataset):
    def __init__(self, path, vocab, seq_len, task, limit=None, label_mapping=None, binary=False):
        self.rows, self.rides = [], set()
        self.stats = dict(raw_rows=0, skipped_short=0, unknown_roads=0, road_tokens=0,
                          unknown_users=0, truncated_rows=0, labels={})
        labels = Counter()
        prefix = getattr(vocab, 'city_prefix', None)
        with Path(path).open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f, delimiter=';')
            if not {'path', 'tlist', 'usr_id'}.issubset(reader.fieldnames or []):
                raise ValueError('Missing Porto source columns')
            for i, row in enumerate(reader):
                # Author code applies max_train_size to original ordered rows.
                if limit is not None and i >= limit:
                    break
                self.stats['raw_rows'] += 1
                roads, times = ast.literal_eval(row['path']), ast.literal_eval(row['tlist'])
                if not isinstance(roads, list) or not isinstance(times, list) or len(roads) != len(times):
                    raise ValueError(f'Invalid road/timestamp list at row {i}')
                roads, times = list(map(integer, roads)), list(map(integer, times))
                if any(b < a for a, b in zip(times, times[1:])):
                    raise ValueError('Nonmonotone timestamps')
                minimum = {'cla': 1, 'tte': 2, 'dp': 5}[task]
                if len(roads) < minimum:
                    self.stats['skipped_short'] += 1
                    continue
                self.rides.add(hashlib.sha256(repr((roads, times)).encode()).hexdigest())
                from libcity.data.train_eval_eta import encode_user_id
                user = encode_user_id(row['usr_id'].strip(), vocab)
                if user == vocab.unk_index:
                    self.stats['unknown_users'] += 1
                    if task == 'cla' and label_mapping is None and not binary:
                        raise ValueError('Unknown driver classification target; verify original user vocabulary')
                # Match author: truncate the visible prefix, but DP labels are
                # the ORIGINAL final four roads, including for long trajectories.
                ids = [vocab.loc2index.get(f'{prefix}_{r}' if prefix else r, vocab.unk_index) for r in roads]
                self.stats['unknown_roads'] += sum(x == vocab.unk_index for x in ids)
                self.stats['road_tokens'] += len(ids)
                self.stats['truncated_rows'] += int(len(roads) + 1 > seq_len)
                end = min(len(roads) + 1, seq_len)
                if task == 'tte':
                    target = (times[end - 2] - times[0]) / 60.0
                    visible_roads = end - 2
                elif task == 'dp':
                    target = ids[-4:]
                    visible_roads = end - 5
                else:
                    target = integer(row['vflag']) if binary else (label_mapping[row['usr_id'].strip()] if label_mapping is not None else user)
                    if binary and target not in (0, 1):
                        raise ValueError('BJ vflag must be 0 or 1')
                    visible_roads = end - 1
                    labels[str(target) if binary else row['usr_id'].strip()] += 1
                pad = vocab.pad_index
                flag = integer(row.get('vflag', 0))
                features = [[vocab.sos_index, times[0], pad, pad, user, flag]]
                for loc, timestamp in zip(ids[:visible_roads], times[:visible_roads]):
                    dt = datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc)
                    features.append([loc, timestamp, dt.hour * 60 + dt.minute + 1, dt.weekday() + 1, user, flag])
                x = torch.tensor(features, dtype=torch.long)
                if task == 'cla':
                    x[:, 4] = pad
                    if binary:
                        x[:, 5] = pad
                if task == 'tte':
                    x[2:, 2:4] = pad
                    # Raw intermediate arrival timestamps are unnecessary for
                    # ETA. Only departure calendar fields and zero bias remain.
                    x[:, 1] = times[0]
                self.rows.append((x, target, i))
        self.stats.update(rows=len(self.rows), labels=dict(labels),
                          unknown_road_fraction=self.stats['unknown_roads'] / max(1, self.stats['road_tokens']))
        if not self.rows:
            raise ValueError('Empty downstream split')
        if self.stats['unknown_road_fraction'] > .01:
            raise ValueError('More than 1% unknown road IDs; verify vocabulary alignment')

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

def collate(rows, task, pad_index=0):
    length = max(len(r[0]) for r in rows)
    x = torch.full((len(rows), length, 6), pad_index, dtype=torch.long)
    mask = torch.zeros(len(rows), length, dtype=torch.bool)
    for i, row in enumerate(rows):
        x[i, :len(row[0])] = row[0]
        mask[i, :len(row[0])] = True
    temporal = (x[:, :, 1, None] - x[:, None, :, 1]).abs()
    temporal.masked_fill_(~(mask[:, :, None] & mask[:, None, :]), 0)
    if task == 'tte':
        temporal.zero_()
    targets = torch.tensor([r[1] for r in rows], dtype=torch.float if task == 'tte' else torch.long)
    return x, mask, temporal, targets, [r[2] for r in rows]

def classification_metrics(truth, predictions, top5, classes):
    # Author evaluator explicitly averages over every output class, including
    # classes absent in dev. Do not silently substitute supported-class macroF1.
    truth, predictions = np.asarray(truth), np.asarray(predictions)
    tp = np.bincount(truth[truth == predictions], minlength=classes)
    actual = np.bincount(truth, minlength=classes)
    predicted = np.bincount(predictions, minlength=classes)
    denom = actual + predicted
    f1 = np.divide(2 * tp, denom, out=np.zeros(classes, dtype=float), where=denom > 0)
    return dict(microF1=float(np.mean(truth == predictions)), macroF1=float(f1.mean()),
                **{'Recall@5': float(np.mean(top5))}, evaluated_targets=len(truth),
                output_classes=classes, dev_supported_classes=int((actual > 0).sum()))

class Adaptation(torch.nn.Module):
    def __init__(self, encoder, task, classes):
        super().__init__()
        self.encoder, self.task, self.classes = encoder, task, classes
        encoder.requires_grad_(False)
        encoder.bert.requires_grad_(True)
        encoder.pooler.requires_grad_(True)
        self.head = torch.nn.Linear(encoder.d_model, 1 if task == 'tte' else classes * (4 if task == 'dp' else 1))

    def forward(self, x, mask, temporal, graph):
        pooled = self.encoder._encode_traj(x, mask, temporal, [], graph,
                    self.encoder.pooling in ('avg_first_last', 'avg_top2'))
        logits = self.head(pooled)
        return logits.squeeze(-1) if self.task == 'tte' else logits.reshape(-1, self.classes)

@torch.no_grad()
def evaluate(model, loader, graph, device):
    model.eval()
    truth, predictions, top5, indices, probabilities = [], [], [], [], []
    ce_sum, batch_regression = 0.0, []
    for x, mask, temporal, targets, rowids in loader:
        logits = model(x.to(device), mask.to(device), temporal.to(device), graph).cpu()
        target = targets.reshape(-1)
        truth.extend(target.tolist())
        indices.extend(rowids)
        if model.task == 'tte':
            predictions.extend(logits.tolist())
            error = (logits - target).double()
            positive = target > 0
            batch_regression.append(dict(MAE=float(error.abs().mean()),
                RMSE=float(error.square().mean().sqrt()),
                MAPE=float((error[positive].abs() / target[positive]).mean()) if positive.any() else None))
        else:
            ce_sum += torch.nn.functional.cross_entropy(logits, target, reduction='sum').item()
            predictions.extend(logits.argmax(-1).tolist())
            if getattr(model, 'binary_classification', False):
                probabilities.extend(logits.softmax(-1)[:, 1].tolist())
            top5.extend((logits.topk(min(5, model.classes), dim=-1).indices == target[:, None]).any(-1).tolist())
    if model.task == 'tte':
        y, pred = np.asarray(truth), np.asarray(predictions)
        error = pred - y
        positive = y > 0
        metrics = dict(MAE=float(np.abs(error).mean()), RMSE=float(np.sqrt((error ** 2).mean())),
                       dev_loss=float((error ** 2).mean()),
                       MAPE=float((np.abs(error[positive]) / y[positive]).mean()) if positive.any() else None,
                       zero_duration=int((~positive).sum()), evaluated_targets=len(y), unit='minutes')
        metrics['author_style_batch_mean'] = {k: float(np.mean([r[k] for r in batch_regression if r[k] is not None]))
            if any(r[k] is not None for r in batch_regression) else None for k in ('MAE', 'MAPE', 'RMSE')}
    else:
        metrics = classification_metrics(truth, predictions, top5, model.classes)
        metrics['dev_loss'] = ce_sum / len(truth)
        if model.task == 'dp':
            correct = (np.asarray(truth) == np.asarray(predictions)).reshape(-1, 4)
            metrics['position_accuracy'] = correct.mean(axis=0).tolist()
            metrics['four_roads_all_correct'] = float(correct.all(axis=1).mean())
    if probabilities:
        y, pred = np.asarray(truth), np.asarray(predictions)
        tp = int(((y == 1) & (pred == 1)).sum())
        metrics.update(Accuracy=float((y == pred).mean()), F1=2*tp/max(1,int((y==1).sum()+(pred==1).sum())),
                       AUC=binary_auc(y, probabilities))
    return metrics, dict(row_indices=indices, targets=truth, predictions=predictions,
                         **({'top5_hits': top5} if model.task != 'tte' else {}),
                         **({'positive_probabilities': probabilities} if probabilities else {}))

def binary_auc(y, probabilities):
    y, values = np.asarray(y), np.asarray(probabilities)
    npos = int((y == 1).sum()); nneg = len(y) - npos
    if not npos or not nneg:
        return None
    order = np.argsort(values, kind='stable'); sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_values)) + 1]
    ends = np.r_[starts[1:], len(y)]
    ranks = np.empty(len(y), dtype=float)
    ranks[order] = np.repeat((starts + 1 + ends) / 2., ends - starts)
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2.) / (npos * nneg))

def training_loss(logits, target, task, recipe, train_std):
    if task != 'tte':
        return torch.nn.functional.cross_entropy(logits, target, reduction='sum')
    mse = torch.nn.functional.mse_loss(logits, target, reduction='sum')
    if recipe == 'relative_huber_guard':
        residual = (logits - target) / target.clamp_min(1.)
        relative = torch.nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual), reduction='sum')
        return mse + .2 * train_std ** 2 * relative
    return mse

native_evaluate = evaluate

def evaluate(model, loader, graph, device):
    from score_downstream_predictions_v1 import score_saved
    metrics, predictions = native_evaluate(model, loader, graph, device)
    unified = score_saved(predictions, 'bj' if getattr(model,'binary_classification',False) else 'porto',
                          model.task, model.classes if model.task != 'tte' else None)
    if model.task == 'tte':
        metrics['author_style_batch_mean'] = unified['author_style_batch32']
        metrics['unified_scoring'] = unified
        metrics['comparison_batch_size'] = 32
    else:
        metrics.update(unified)
    return metrics, predictions

