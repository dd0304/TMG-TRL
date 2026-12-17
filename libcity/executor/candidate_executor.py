"""Full candidate integration; validation and final test share score_matrix."""
import json
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from libcity.data.candidate_schema import relation_matrix, condition_labels
from libcity.model.candidate_alignment import score_matrix, candidate_objective


def retrieval_metrics(scores, states):
    """Exact pairing and verified-set metrics are reported separately."""
    n = scores.shape[0]
    result = {}
    for direction, s, labels in (('text2traj', scores.T, states.T),
                                  ('traj2text', scores, states)):
        order = s.argsort(-1, descending=True)
        rank = (order == torch.arange(n, device=s.device)[:, None]).nonzero()[:, 1] + 1
        result[direction] = {f'R@{k}': float((rank <= k).float().mean()) for k in (1, 5, 10)}
        result[direction]['MRR'] = float((1. / rank.float()).mean())
        eligible = (labels == 1).any(-1) & (labels == -1).any(-1)
        top_labels = labels.gather(1, order)
        result[direction]['set_eligible'] = int(eligible.sum())
        for k in (1, 5, 10):
            result[direction][f'legal_hit@{k}'] = (
                float((top_labels[eligible, :k] == 1).any(-1).float().mean())
                if eligible.any() else None)
            result[direction][f'violation@{k}'] = float((top_labels[:, :k] == -1).float().mean())
            result[direction][f'decidable@{k}'] = float((top_labels[:, :k] != 0).float().mean())
            result[direction][f'known_set_recall@{k}'] = (
                float(((top_labels[eligible, :k] == 1).sum(-1)
                       / (labels[eligible] == 1).sum(-1)).float().mean()) if eligible.any() else None)
    result['known_positive_pairs'] = int((states == 1).sum())
    result['known_negative_pairs'] = int((states == -1).sum())
    result['unknown_pairs'] = int((states == 0).sum())
    return result


class CandidateExecutorMixin:
    def load_model_with_epoch(self, epoch):
        if not getattr(self, 'use_candidate', False):
            return super().load_model_with_epoch(epoch)
        path = os.path.join(self.cache_dir, '{}_{}_epoch{}.tar'.format(
            self.config['model'], self.config['dataset'], epoch))
        # Framework checkpoints serialize the complete model object. This is
        # the checkpoint just produced by this run, not an external artifact.
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        self.model.load_state_dict(checkpoint['model'].state_dict())
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self._logger.info('Loaded candidate model at epoch %d', epoch)

    def _candidate_scores(self, pack):
        if self.config.get('candidate_backend', 'structured') == 'cross_attention':
            g = F.normalize(pack['traj_global'], dim=-1) @ F.normalize(pack['text_global'], dim=-1).T
            local = self.model.candidate_cross_attention(
                pack['tokens'], pack['token_mask'], pack['text_global'], pack['query_atoms'],
                chunk_size=int(self.config.get('candidate_chunk_size', 16)))
            w = float(self.config.get('candidate_local_weight', .5))
            return {'global': g, 'local': local, 'relation': local, 'full': (1-w)*g+w*local}
        return score_matrix(
            pack['traj_global'], pack['text_global'], pack['tokens'], pack['token_mask'],
            pack['query_atoms'], pack['queries'],
            use_L=self.config.get('use_L', True), use_R=self.config.get('use_R', True),
            local_weight=float(self.config.get('candidate_local_weight', 0.5)),
            chunk_size=int(self.config.get('candidate_chunk_size', 16)))

    def _candidate_loss(self, pack, facts, logit_scale, return_scores=False, profile=None,
                        collect_diagnostics=True):
        scores = self._candidate_scores(pack)
        if profile is not None:
            profile.mark('candidate_scores')
        states = relation_matrix(pack['queries'], facts, pack['traj_global'].device)
        local_states = condition_labels(pack['queries'], facts, pack['traj_global'].device)
        if profile is not None:
            profile.mark('candidate_labels')
        value, diagnostics = candidate_objective(
            scores, states, logit_scale.clamp(max=30.), self.model.candidate_bias,
            use_G=self.config.get('use_G', True), use_L=self.config.get('use_L', True),
            use_R=self.config.get('use_R', True), refinements=pack['refinements'],
            edits=pack['edits'],
            weights=tuple(float(self.config.get('candidate_lambda_' + k, default))
                          for k, default in (('global', 1.), ('local', .5), ('relation', .5), ('set', .5))),
            primary_count=len(facts), local_states=local_states,
            include_full=(self.config.get('candidate_backend', 'structured') != 'structured'
                          or self.config.get('use_L', True) or self.config.get('use_R', True)),
            collect_diagnostics=collect_diagnostics)
        if collect_diagnostics:
            diagnostics.update({'positive_pairs': int((states == 1).sum()),
                                'negative_pairs': int((states == -1).sum()),
                                'unknown_pairs': int((states == 0).sum()),
                                'supported_queries': sum(bool(q['conditions']) for q in pack['queries'])})
        if profile is not None:
            profile.mark('candidate_objective_and_diagnostics')
        return (value, diagnostics, scores, states) if return_scores else (value, diagnostics)

    @torch.no_grad()
    def _valid_candidate_epoch(self, loader, epoch_idx, mode='Eval', compute_recall=False):
        self.model.eval()
        n = len(loader.dataset)
        if self.smoke_batches:
            n = min(n, self.smoke_batches * loader.batch_size)
        sampled = set(np.random.RandomState(self.maxsim_test_subset_seed).choice(
            n, min(n, self.maxsim_test_subset_size), replace=False).tolist())
        records, losses = [], []
        diagnostics = {'order': [], 'endpoint': []}
        start = time.perf_counter()
        for i, batch in enumerate(loader):
            if self.smoke_batches and i >= self.smoke_batches:
                break
            if len(batch) != 14:
                raise ValueError('candidate eval requires collate clean evidence metadata')
            meta = batch[13]
            # No augmented views, MLM, or stochastic data argument at eval.
            pack = self.model.encode_candidate(meta, batch[11], self.graph_dict, include_aux=True)
            scale = self.model.logit_scale.clamp(max=self.model.logit_scale_max).exp()
            value, diag, scores, states = self._candidate_loss(pack, meta['facts'], scale, return_scores=True)
            losses.append(float(value))
            for owner, edited, kind in pack['edits']:
                if int(states[owner, owner]) == 1 and int(states[owner, edited]) == -1:
                    diagnostics[kind].append(float(scores['full'][owner, owner] - scores['full'][owner, edited]))
            for b, rid in enumerate(batch[12]):
                if int(rid) not in sampled:
                    continue
                records.append({'id': int(rid), 'traj': pack['traj_global'][b:b+1].cpu(),
                                'text': pack['text_global'][b:b+1].cpu(),
                                'tokens': pack['tokens'][b:b+1].cpu(),
                                'mask': pack['token_mask'][b:b+1].cpu(),
                                'pooled': pack['pooled'][b:b+1].cpu(),
                                'atoms': [x.cpu() for x in pack['query_atoms'][b]],
                                'query': pack['queries'][b], 'fact': meta['facts'][b]})
        if not records or not losses:
            raise ValueError('candidate validation collected no examples')
        records.sort(key=lambda r: r['id'])
        # Fixed row subset does not depend on loader traversal/shuffling.
        tokens, mask = self._pad_cat_tokens([r['tokens'] for r in records], [r['mask'] for r in records])
        pack = {'traj_global': torch.cat([r['traj'] for r in records]).to(self.device),
                'text_global': torch.cat([r['text'] for r in records]).to(self.device),
                'tokens': tokens.to(self.device), 'token_mask': mask.to(self.device),
                'queries': [r['query'] for r in records],
                'query_atoms': [[x.to(self.device) for x in r['atoms']] for r in records]}
        states = relation_matrix(pack['queries'], [r['fact'] for r in records], self.device)
        scored_at = time.perf_counter()
        scores = self._candidate_scores(pack)
        has_local = (self.config.get('use_L', True) or self.config.get('use_R', True)
                     or self.config.get('candidate_backend', 'structured') != 'structured')
        metric_names = ('global', 'local', 'full') if has_local else ('global', 'full')
        metrics = {name: retrieval_metrics(scores[name], states) for name in metric_names}
        metrics.update({'schema': 'road_projection_v1', 'subset_size': len(records),
                        'supported_query_count': sum(bool(q['conditions']) for q in pack['queries']),
                        'unparsed_query_count': sum(not q['conditions'] for q in pack['queries']),
                        'subset_seed': self.maxsim_test_subset_seed,
                        'row_ids': [r['id'] for r in records], 'mode': mode,
                        'epoch': epoch_idx, 'options': self.model.candidate_options,
                        'backend': self.config.get('candidate_backend', 'structured'),
                        'selection_metric': 'full.text2traj.legal_hit@1',
                        'local_weight': self.model.candidate_local_weight,
                        'loss': float(np.mean(losses)),
                        'score_seconds': time.perf_counter() - scored_at,
                        'eval_seconds': time.perf_counter() - start,
                        'peak_cuda_memory_bytes': (torch.cuda.max_memory_allocated(self.device)
                                                   if self.device.type == 'cuda' else None),
                        'parameters': sum(p.numel() for p in self.model.parameters()),
                        'diagnostics': {k: {'count': len(v),
                                            'correct_rate': float(np.mean(np.asarray(v) > 0)) if v else None,
                                            'mean_diff': float(np.mean(v)) if v else None}
                                        for k, v in diagnostics.items()}})
        headline = metrics['full']['text2traj']['legal_hit@1']
        if compute_recall and headline is None:
            raise ValueError('No query has both verified positives and negatives on eval; cannot select model')
        self._logger.info('[candidate] %s', json.dumps(metrics))
        if mode == 'Test':
            os.makedirs(self.evaluate_res_dir, exist_ok=True)
            with open(os.path.join(self.evaluate_res_dir, 'candidate_retrieval.json'), 'w', encoding='utf-8') as f:
                json.dump(metrics, f, indent=2)
            # Query-independent representations, ids, and schema are exported
            # together. These are the fixed subset, not a disguised full export.
            torch.save({'row_ids': metrics['row_ids'], 'schema': metrics['schema'],
                        'pooled': torch.cat([r['pooled'] for r in records]),
                        'global': pack['traj_global'].cpu()},
                       os.path.join(self.evaluate_res_dir, 'candidate_subset_repr.pt'))
        result = (float(np.mean(losses)), 0.)
        return result + (float(headline),) if compute_recall else result
