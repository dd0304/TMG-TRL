"""Score retained dev predictions using one explicit BJ/Porto protocol.

No model inference, training, or test data access. Paths in the snapshot are
relative to START. Historical artifacts and checkpoint selection stay intact.
"""

import argparse

import hashlib

import json

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SNAPSHOT = ROOT / 'cache2/downstream_unified_scoring_server_v1_20261119/best_configs_and_results.json'

DEFAULT_OUTPUT = ROOT / 'log2/downstream_unified_scoring_v1_20261119'

PROTOCOL = {
    'version': 'downstream_unified_scoring_v1', 'split': 'dev',
    'tte': {
        'comparison_metrics': 'equal mean of batch MAE/MAPE/RMSE',
        'batch_size': 32, 'order': 'ascending original CSV row_indices',
        'shuffle': False, 'drop_last': False, 'partial_batch_weight': 'one batch',
        'unit': 'minutes', 'numeric_precision': 'float64 saved predictions',
        'mape': 'abs(pred-target)/target, no clipping or duration floor',
        'invalid_duration_policy': 'fail on nonfinite or target < 1e-4; never silently drop',
        'supplementary_metrics': 'global sample-weighted MAE/MAPE/RMSE',
    },
    'bj_cla': {'metrics': ['Accuracy', 'F1', 'AUC'], 'positive_label': 1,
               'decision': 'saved argmax; no threshold retuning',
               'auc': 'positive-class probability, mean ranks for ties'},
    'multiclass': {'metrics': ['microF1', 'macroF1', 'Recall@5'],
                   'macro_labels': 'all output classes, zero F1 for absent classes',
                   'recall5': 'fraction of targets with truth in top5'},
    'dp': {'predict_length': 4, 'aggregation': 'flatten all four roads as targets',
           'supplementary': 'position accuracy and four roads all correct'},
    'recall5_provenance': 'recompute from top5_hits if available; otherwise explicitly reuse run record',
    'selection': 'reuse retained checkpoint; no reselection with new metrics',
    'strict_paper_comparison': False,
    'limitations': ['dev, not formal test', 'data splits and category spaces not verified identical to paper',
                    'upstream and downstream training budgets differ from paper',
                    'author defaults do not establish exact paper runtime settings',
                    'float64 offline scoring can differ slightly from author float32 inference scoring'],
}

def regression_metrics(y, pred, batch_size=32):
    y, pred = np.asarray(y, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    if y.ndim != 1 or y.shape != pred.shape or not len(y):
        raise ValueError('Expected nonempty matching one-dimensional regression arrays')
    if not np.isfinite(y).all() or not np.isfinite(pred).all() or (y < 1e-4).any():
        raise ValueError('Invalid/nonpositive/near-zero duration: inspect labels before comparing MAPE')
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')

    def metrics(a, b):
        e = b - a
        return dict(MAE=float(np.abs(e).mean()), MAPE=float((np.abs(e) / a).mean()),
                    RMSE=float(np.sqrt(np.square(e).mean())))

    batches = [metrics(y[i:i+batch_size], pred[i:i+batch_size])
               for i in range(0, len(y), batch_size)]
    return dict(author_style_batch32={k: float(np.mean([b[k] for b in batches])) for k in batches[0]},
                global_metrics=metrics(y, pred), evaluated_targets=len(y),
                batch_count=len(batches), last_batch_size=(len(y)-1) % batch_size + 1,
                zero_duration=0)

def binary_auc(y, probabilities):
    y, p = np.asarray(y), np.asarray(probabilities, dtype=np.float64)
    if y.shape != p.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid positive-class probabilities')
    n1, n0 = int((y == 1).sum()), int((y == 0).sum())
    if not n1 or not n0:
        raise ValueError('AUC requires both binary classes')
    order = np.argsort(p, kind='stable')
    sorted_p = p[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_p)) + 1]
    ends = np.r_[starts[1:], len(p)]
    ranks = np.repeat((starts + 1 + ends) / 2, ends-starts)
    return float((ranks[y[order] == 1].sum() - n1*(n1+1)/2) / (n1*n0))

def classification_metrics(y, pred, classes):
    y, pred = np.asarray(y), np.asarray(pred)
    if y.ndim != 1 or y.shape != pred.shape or not len(y):
        raise ValueError('Invalid classification arrays')
    if not np.isin(y, np.arange(classes)).all() or not np.isin(pred, np.arange(classes)).all():
        raise ValueError('Target or prediction outside fixed output class universe')
    y, pred = y.astype(np.int64), pred.astype(np.int64)
    actual = np.bincount(y, minlength=classes)
    guessed = np.bincount(pred, minlength=classes)
    tp = np.bincount(y[y == pred], minlength=classes)
    denom = actual + guessed
    f1 = np.divide(2*tp, denom, out=np.zeros(classes, dtype=float), where=denom > 0)
    return dict(microF1=float((y == pred).mean()), macroF1=float(f1.mean()),
                output_classes=classes, supported_classes=int((actual > 0).sum()))

