#!/usr/bin/env python3
"""CPU contract test for spatial/time training, evaluation and hook state."""
from __future__ import annotations

import csv
import json
import sys
import tempfile
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from libcity.executor.local_alignment_hook import LocalAlignmentHook
from libcity.model.local_phrase_interval import LocalPhraseIntervalHead


class TinyDataset:
    seq_len = 5
    vocab = None
    add_cls = True

    def __init__(self, path):
        self.data_path = str(path)

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return index

    @staticmethod
    def collate_fn(items, **_kwargs):
        batch = len(items)
        clean = torch.zeros(batch, 5, dtype=torch.long)
        mask = torch.ones(batch, 5, dtype=torch.bool)
        temporal = torch.zeros(batch, 5, 5)
        evidence = {'clean': clean, 'mask': mask, 'temporal': temporal}
        return (None,) * 13 + (evidence,)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Parameter(torch.randn(1, 5, 8))
        self.phrases = nn.Embedding(4, 8)
        self.local_phrase_interval_head = LocalPhraseIntervalHead(8, 8, hidden_dim=4)

    def text_encoder(self, texts):
        # Deterministic IDs preserve separate phrase vectors and gradients.
        return self.phrases(torch.arange(len(texts), device=self.tokens.device))

    def _encode_traj(self, clean, mask, temporal, _args, _graph,
                     output_hidden_states=False, return_tokens=True):
        tokens = self.tokens.expand(clean.shape[0], -1, -1)
        return tokens[:, 0], tokens


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        source = root / 'train.csv'
        with source.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=['id'], delimiter=';')
            writer.writeheader()
            writer.writerows([{'id': '10.0'}, {'id': '11.0'}])
        spatial = root / 'spatial.jsonl'
        spatial_rows = [
            {'city': 'bj', 'row_id': '10.0', 'query': 'First interval',
             'label_state': 'unique', 'candidate_intervals': [[0, 2], [2, 4]],
             'positive_intervals': [[0, 2]]},
            {'city': 'bj', 'row_id': '11', 'query': 'Both intervals',
             'label_state': 'multiple', 'candidate_intervals': [[0, 1], [1, 2], [2, 4]],
             'positive_intervals': [[0, 1], [1, 2]]},
            {'city': 'bj', 'row_id': '11', 'query': 'Unknown',
             'label_state': 'evidence_insufficient', 'candidate_intervals': [],
             'positive_intervals': []},
        ]
        spatial.write_text('\n'.join(json.dumps(r) for r in spatial_rows) + '\n', encoding='utf-8')
        time = root / 'time.jsonl'
        time.write_text(json.dumps({
            'city': 'bj', 'case_id': 'smoke-pair',
            'source_row_a': 10, 'source_row_b': 11,
            'target_a_front_minutes': 3.0, 'target_a_back_minutes': 1.0,
            'target_b_front_minutes': 1.0, 'target_b_back_minutes': 3.0,
        }) + '\n', encoding='utf-8')
        dataset = TinyDataset(source)
        hook = LocalAlignmentHook('bj', spatial, time, dataset,
                                  collate_fn=TinyDataset.collate_fn,
                                  active=True, temporal_every=1)
        model = TinyModel()
        local = {'raw_tokens': model.tokens[:, 1:].expand(2, -1, -1),
                 'token_mask': torch.ones(2, 4, dtype=torch.bool)}
        loss, stats = hook.loss(model, [0, 1], local, {}, batch_index=0)
        assert loss.ndim == 0 and torch.isfinite(loss)
        loss.backward()
        assert hook.time_branch_updates == 1
        assert stats['time_update'] is True
        assert stats['spatial_queries'] == 2
        assert stats['spatial_loss'] > 0
        assert model.local_phrase_interval_head.match[0].weight.grad is not None
        assert model.tokens.grad is not None and model.tokens.grad.norm().item() > 0
        report = hook.evaluate_dev(model, {}, batch_size=2)
        assert report['spatial']['evaluable'] == 2
        assert report['spatial']['insufficient'] == 1
        assert report['temporal']['pairs'] == 1
        restored = LocalAlignmentHook('bj', spatial, time, dataset, active=True,
                                     collate_fn=TinyDataset.collate_fn)
        restored.load_state_dict(hook.state_dict())
        assert restored.state_dict() == hook.state_dict()
        print(json.dumps({'status': 'pass', 'loss': float(loss.detach()),
                          'spatial_queries': stats['spatial_queries'],
                          'spatial_eval_queries': report['spatial']['evaluable'],
                          'temporal_eval_pairs': report['temporal']['pairs'],
                          'time_branch_updates': hook.time_branch_updates,
                          'time_pair_uses': hook.time_pair_uses,
                          'local_head_gradient': True,
                          'trajectory_gradient': True}, sort_keys=True))


if __name__ == '__main__':
    main()
