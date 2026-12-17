import os
import json
import datetime
import numpy as np
import torch
import torch.nn.functional as F
from logging import getLogger
from libcity.evaluator.abstract_evaluator import AbstractEvaluator
from libcity.utils import ensure_dir


class RetrievalEvaluator(AbstractEvaluator):
    """
    Cross-modal retrieval evaluator.
    Computes Recall@K and NDCG for trajectory->text and text->trajectory retrieval.
    """

    def __init__(self, config, data_feature):
        self.config = config
        self.topk = config.get('topk', [1, 5, 10])
        self.save_modes = config.get('save_modes', ['csv', 'json'])
        self._logger = getLogger()
        self.clear()

    def collect(self, batch):
        """
        Args:
            batch: dict with keys 'traj_emb' (B, D) and 'text_emb' (B, D)
        """
        if not isinstance(batch, dict):
            raise TypeError('RetrievalEvaluator.collect expects a dict')
        self.traj_embs.append(batch['traj_emb'])
        self.text_embs.append(batch['text_emb'])

    def evaluate(self):
        if len(self.traj_embs) == 0:
            return self.result

        traj_all = np.concatenate(self.traj_embs, axis=0)
        text_all = np.concatenate(self.text_embs, axis=0)

        # Vectorized on GPU when available. The old version built an N*N sim
        # matrix and then ran two Python loops of length N (recall + ndcg) per
        # k — ~1h at N=140k. Here rank-of-the-true-match is computed in one
        # pass per direction: for CLIP-style paired eval the ground truth for
        # row i is column i, so we only need each diagonal's rank, not a full
        # argsort. That collapses the whole thing to a few tensor ops.
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        traj_t = F.normalize(torch.tensor(traj_all, dtype=torch.float32, device=dev), dim=-1)
        text_t = F.normalize(torch.tensor(text_all, dtype=torch.float32, device=dev), dim=-1)

        N = traj_t.shape[0]
        max_k = max(self.topk)
        # Chunked rank computation. The full N*N similarity matrix is 86 GiB at
        # N=152k and OOMs an 80 GiB GPU; here we never materialize it. For each
        # row-block we build only (block, N) similarities and count how many
        # columns score strictly higher than the diagonal true match (plus the
        # stable tie-break: equal score with smaller column index ranks ahead).
        # Result is bit-identical to the full-matrix version, memory is O(block*N).
        idx_all = torch.arange(N, device=dev)
        chunk = 2048

        def _ranks(query, key):
            ranks = torch.empty(N, dtype=torch.long, device=dev)
            for s in range(0, N, chunk):
                e = min(s + chunk, N)
                block = query[s:e] @ key.T                        # (b, N)
                rows = torch.arange(s, e, device=dev)
                true_score = block[torch.arange(e - s, device=dev), rows].unsqueeze(1)
                higher = (block > true_score).sum(dim=1)
                same = (block == true_score) & (idx_all.unsqueeze(0) < rows.unsqueeze(1))
                ranks[s:e] = higher + same.sum(dim=1)
            return ranks

        for direction, (query, key) in [('traj2text', (traj_t, text_t)),
                                        ('text2traj', (text_t, traj_t))]:
            ranks = _ranks(query, key)                            # 0-based rank of true match
            ranks_cpu = ranks.cpu()
            for k in self.topk:
                hit = (ranks_cpu < k)                             # true match in top-k
                recall_k = hit.float().mean().item()
                self.result[f'Recall@{k}_{direction}'] = float(recall_k)
                # NDCG@k for a single relevant item = 1/log2(rank+2) if hit.
                gains = torch.where(
                    hit, 1.0 / torch.log2(ranks_cpu.float() + 2.0),
                    torch.zeros_like(ranks_cpu, dtype=torch.float32))
                self.result[f'NDCG@{k}_{direction}'] = float(gains.mean().item())

        return self.result

    @staticmethod
    def _ndcg_at_k(ranked_idx, true_idx, k):
        for rank, idx in enumerate(ranked_idx[:k]):
            if idx == true_idx:
                return 1.0 / np.log2(rank + 2)
        return 0.0

    def save_result(self, save_path, filename=None):
        self.evaluate()
        ensure_dir(save_path)
        if filename is None:
            filename = '{}_{}_{}_{}'.format(
                self.config.get('exp_id', 'exp'),
                datetime.datetime.now().strftime('%Y_%m_%d_%H_%M_%S'),
                self.config.get('model', 'model'),
                self.config.get('dataset', 'dataset')
            )

        if 'json' in self.save_modes:
            self._logger.info('Retrieval result: {}'.format(json.dumps(self.result, indent=2)))
            path = os.path.join(save_path, '{}_retrieval.json'.format(filename))
            with open(path, 'w') as f:
                json.dump(self.result, f, indent=2)
            self._logger.info('Retrieval result saved at {}'.format(path))

        return self.result

    def clear(self):
        self.result = {}
        self.traj_embs = []
        self.text_embs = []
