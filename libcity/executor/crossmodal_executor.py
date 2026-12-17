import os
import json
import time
import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from libcity.executor.contrastive_split_mlm_executor import ContrastiveSplitMLMExecutor
from libcity.model.loss import (
    adaptive_hard_negative_contrastive_loss,
    cross_modal_contrastive_loss,
    margin_contrastive_loss,
    multi_positive_contrastive_loss,
    anchor_alignment_loss,
    local_unordered_contrastive_loss,
    text_to_traj_maxsim_matrix,
)
from libcity.data.semantic_signature import parse_semantic_signature
from libcity.data.content_hash import sha256_of_strings as _sha256_of_strings
from libcity.executor.candidate_executor import CandidateExecutorMixin


class CrossModalExecutor(CandidateExecutorMixin, ContrastiveSplitMLMExecutor):
    """
    Executor for cross-modal trajectory-text alignment training.
    Extends ContrastiveSplitMLMExecutor with:
    - Cross-modal contrastive loss (trajectory <-> text)
    - Adaptive hard negative sampling
    - Learnable temperature (logit_scale)
    - Margin contrastive loss for Recall@1 improvement
    """

    def __init__(self, config, model, data_feature):
        super().__init__(config, model, data_feature)
        self.cross_ratio = config.get('cross_ratio', 0.5)
        self.hard_neg_ratio = config.get('hard_neg_ratio', 0.5)
        self.hard_neg_top_k = config.get('hard_neg_top_k', 10)
        self.temperature = config.get('temperature', 0.05)
        self.margin_ratio = config.get('margin_ratio', 0.3)
        self.margin = config.get('margin', 0.1)
        # Stage-2 fine-tune: load weights from a previous BERTCrossModalLM ckpt
        # (keeps fresh optimizer + scheduler so the new LR/cosine schedule applies).
        self.resume_path = config.get('resume_path', None)
        # When True, "best" ckpt is the one with the highest Recall@1_traj2text
        # on eval set, not the one with the lowest val_loss. Stage-2 confirmed
        # val_loss and Recall@1 peak at different epochs (6 vs 14) for BJ.
        self.select_best_by_recall = config.get('select_best_by_recall', False)
        # Freeze MLM head + embedding layer to keep the learned token reps stable
        # while letting cross-modal heads keep adapting (Stage-3 fine-tune).
        self.freeze_mlm = config.get('freeze_mlm', False)

        # Auxiliary region-classification loss weight (#4). 0.0 disables.
        # 0.2 was the warm-start default — strong enough to bias learning
        # toward the shared spatial space but not so strong it drowns the
        # contrastive signal. Tune in [0.05, 0.5] if needed.
        self.aux_ratio = config.get('aux_ratio', 0.0)
        # v13 downstream-aligned aux losses. Each defaults to 0 (disabled).
        # When enabled, keep ratios low (~0.1) so they don't drown the
        # cross-modal contrastive signal. The model also gates these on
        # use_*_aux flags read from data_feature/config.
        self.aux_ratio_dest_region = config.get('aux_ratio_dest_region', 0.0)
        self.aux_ratio_duration = config.get('aux_ratio_duration', 0.0)
        self.aux_ratio_user = config.get('aux_ratio_user', 0.0)
        # A: dual-granularity alignment (road-segment <-> road-class phrase).
        self.aux_ratio_dual_align = config.get('aux_ratio_dual_align', 0.0)
        # STEP6B: Semantic Anchor Bank alignment loss (V2 doc Section 5.2).
        # 0.0 (default) disables -- P0/P1 pilots are byte-for-byte unaffected.
        # Same config key ('aux_ratio_anchor') also gates the model's
        # AnchorBank submodule construction (see BERTCrossModalLM.__init__),
        # so a single flag turns both the model-side embedding computation
        # and this executor-side loss term on/off together.
        self.aux_ratio_anchor = config.get('aux_ratio_anchor', 0.0)
        self.anchor_tau = float(config.get('anchor_tau', 0.1))

        # Cross-city zero-shot: load a checkpoint trained on ANOTHER city and
        # evaluate on this city's test set. Loads only shape-matching params
        # (the city-agnostic path: GAT/proj/text tower/temperatures); skips
        # vocab-sized params (MLM head, user head, coord/region buffers) that
        # legitimately differ in size between cities. Requires D' so the GAT
        # input schema is identical (45-dim) across cities.
        self.cross_city_ckpt = config.get('cross_city_ckpt', None)

        # Momentum queue for extra negatives (MoCo-style)
        queue_size = config.get('queue_size', 0)
        self.queue_size = queue_size
        if queue_size > 0:
            proj_dim = config.get('proj_dim', 256)
            self._queue_traj = torch.zeros(queue_size, proj_dim)
            self._queue_text = torch.zeros(queue_size, proj_dim)
            self._queue_ptr = 0
            self._queue_full = False

        # ---- clean alignment-only mode ----
        # One switch that strips every objective except the global, symmetric
        # cross-modal InfoNCE: no MLM, no trajectory self-supervised
        # contrastive, no dual-align/anchor/region/duration/user aux losses,
        # no margin loss, no hard-negative queue. The trajectory encoder and
        # the (frozen or trainable) text encoder are the only active towers.
        self.clean_alignment_only = bool(config.get('clean_alignment_only', False))
        self.multi_positive = bool(config.get('multi_positive', False))
        # When clean, skip the MLM forward entirely (not just zero its weight).
        self.compute_mlm = not self.clean_alignment_only or config.get('repr_mlm_ratio', 0.) > 0
        # Smoke-test cap: 0 disables. Set to a small positive integer to run only
        # the first N batches of each train/eval pass, so the full data/model/
        # loss/eval chain can be checked without waiting for an epoch.
        self.smoke_batches = int(config.get('smoke_batches', 0) or 0)

        # ---- A/B/C/D controlled comparison (方向调整提案 section 1.2) ----
        # "signature" (default) reproduces current behavior exactly: the
        # positive relation is sig_ids string-equality, computed from texts
        # the same way it always was. "verified_road_order" (C/D) loads the
        # offline-built conflict cache from
        # scripts/build_road_order_relation_matrix.py and removes confirmed
        # road-order-violating pairs from the positive relation; undecidable
        # pairs stay positive (NOT auto-converted to negative).
        self.positive_relation_mode = config.get('positive_relation_mode', 'signature')
        assert self.positive_relation_mode in ('signature', 'verified_road_order')
        # "none" (default) is the current unweighted mean (A/C). "inverse_group_size"
        # (B/D) reweights each anchor's loss contribution by its signature
        # group size. NOTE: GroupAwareBatchSampler already clamps same-group
        # batch co-occupancy near max_group_samples for groups above roughly
        # that size (measured empirically via scripts/measure_group_exposure.py);
        # a naive 1/group_size weight on top of that double-compounds the
        # correction for large groups. The exact formula is intentionally
        # still 1/group_size here as a placeholder pending the real-corpus
        # exposure measurement -- the weight distribution is logged every
        # batch specifically so this risk is visible early, not silently
        # baked in.
        # "fixed_coeff" (B_fixed_coeff intervention,
        # 方向调整提案_ABCD实现进度.md "下一步" 第3点): anchor_weight is
        # loaded from a precomputed per-row coefficient file (built by
        # scripts/export_fixed_anchor_weights.py) instead of recomputed
        # from the CURRENT batch's group composition. This is paired with
        # weight_normalize=False in the loss call below -- the coefficient
        # is meant to hold each row's long-run average weight share fixed,
        # so re-normalizing by the current batch's w.sum() would
        # reintroduce the batch-to-batch jitter this intervention exists
        # to remove.
        self.anchor_reweight_mode = config.get('anchor_reweight_mode', 'none')
        assert self.anchor_reweight_mode in (
            'none', 'inverse_group_size', 'fixed_coeff')

        self._road_order_conflict_cache = None
        self._road_order_cache_warned = False
        self._fixed_coeff_table = None
        self.fixed_coeff_path = config.get('fixed_coeff_path', None)
        if self.anchor_reweight_mode == 'fixed_coeff':
            assert self.fixed_coeff_path, (
                "anchor_reweight_mode='fixed_coeff' requires fixed_coeff_path "
                "to point at a .npz file built by "
                "scripts/export_fixed_anchor_weights.py")
            self._fixed_coeff_table = self._load_fixed_coeff_table(
                self.fixed_coeff_path, config)
        # Diagnostic counters surfaced once per training run (see
        # _build_pos_matrix_and_weight) so a formal C/D run can be verified
        # to actually be using the real conflict cache, not just the
        # fallback path -- "all four groups logged the same smoke metrics"
        # does NOT establish this; it only establishes the fallback path
        # itself runs without error.
        self._road_order_flip_batches_logged = 0
        self.require_road_order_cache = bool(config.get('require_road_order_cache', False))
        if self.positive_relation_mode == 'verified_road_order':
            self._road_order_conflict_cache = self._load_road_order_conflict_cache(config)

        # ---- local_unordered alignment (strong-baseline stage 2) ----
        # Mirrors the model's own alignment_mode assert/mutual-exclusion
        # check (BERTCrossModalLM.__init__) as a second, independent guard
        # at the executor level -- the model raises if alignment_mode and
        # config disagree about this, but the executor is what actually
        # drives the train/eval loss branch, so it re-checks here rather
        # than trusting the model was constructed with a consistent config.
        self.alignment_mode = config.get('alignment_mode', 'global')
        assert self.alignment_mode in ('global', 'local_unordered', 'candidate_full')
        self.use_candidate = self.alignment_mode == 'candidate_full'
        self.local_alignment_enabled = bool(config.get('local_alignment_enabled', False))
        self.skip_test_loading = bool(config.get('skip_test_loading', False))
        self.optimizer_updates = 0
        if self.use_candidate:
            from libcity.model.candidate_alignment import validate_candidate_config
            validate_candidate_config(config)
        self.use_local_unordered = self.alignment_mode == 'local_unordered'
        if self.use_local_unordered:
            bad = []
            if self.multi_positive:
                bad.append('multi_positive=True')
            if self.anchor_reweight_mode != 'none':
                bad.append(f'anchor_reweight_mode={self.anchor_reweight_mode!r}')
            if self.margin_ratio:
                bad.append(f'margin_ratio={self.margin_ratio}')
            if self.hard_neg_ratio:
                bad.append(f'hard_neg_ratio={self.hard_neg_ratio}')
            if self.queue_size:
                bad.append(f'queue_size={self.queue_size}')
            if bad:
                raise ValueError(
                    "alignment_mode='local_unordered' is incompatible with: "
                    + ', '.join(bad) + ". It keeps the SAME single-positive "
                    "pairing / temperature / sampling / loss weights as M0 "
                    "-- disable these rather than combining them.")

        # Test-set retrieval headline metric (user decision 2026-10-28,
        # following the Test-loss-is-still-pooled-vector finding during
        # local_unordered smoke review): the full test split is ~1.4e5 rows
        # for porto, and MaxSim's O(T*L) per-pair cost (vs. pooled cosine's
        # O(D)) makes a full N*N MaxSim retrieval pass computationally
        # infeasible (OOM / does not finish). Both alignment_mode='global'
        # and 'local_unordered' therefore also compute Recall@K on a FIXED
        # random subset of this size (same subset, same seed, regardless of
        # --seed, so M0 and local_unordered runs are compared on identical
        # rows) -- pooled-vector Recall@K on the subset is reported for BOTH
        # modes (sanity check that the subset itself is not biased relative
        # to the full-set pooled numbers already in retrieval.json); MaxSim
        # Recall@K on the subset is reported ONLY for local_unordered, since
        # it is undefined without per-token projections.
        self.maxsim_test_subset_size = int(
            config.get('maxsim_test_subset_size', 3000))
        self.maxsim_test_subset_seed = int(
            config.get('maxsim_test_subset_seed', 20261028))

    def _load_fixed_coeff_table(self, path, config):
        """Load and validate a per-row coefficient file built by
        scripts/export_fixed_anchor_weights.py. Every check below raises
        (no silent fallback) -- unlike the road-order cache, there is no
        well-defined "fall back to signature-equivalent behavior" for a
        fixed-coefficient weight table, so a validation failure here means
        the run must not proceed under a fixed_coeff exp_id.

        Validates (per 方向调整提案_ABCD实现进度.md "下一步" 第3点,
        "加载校验" row):
          - array length matches the current train split's row count
          - coefficients are finite and > 0
          - row-index range is exactly [0, n_rows)
          - text/sig_ids content hash matches the CURRENT dataset's train
            split (proves row correspondence, not just matching n_rows)
          - the sampler config the file was generated under (batch_size,
            max_group_samples, seed) matches the CURRENT training config
        """
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"[B_fixed_coeff] fixed_coeff_path={path} does not exist. "
                f"Run scripts/export_fixed_anchor_weights.py first.")
        data = np.load(path, allow_pickle=False)
        coeff = data['coeff']
        meta = json.loads(str(data['meta_json']))

        dataset_name = config.get('dataset', '')
        if meta.get('dataset') != dataset_name:
            raise ValueError(
                f"[B_fixed_coeff] {path} was built for dataset="
                f"{meta.get('dataset')!r} but current run's dataset is "
                f"{dataset_name!r}.")

        text_variant = config.get('text_variant', 'clean_semantic')
        suffix = {"structure": "_text", "clean_semantic": "_text_clean"}[text_variant]
        text_path = os.path.join(
            'raw_data', dataset_name, f'{dataset_name}_train{suffix}.csv')
        import pandas as pd
        text_df = pd.read_csv(text_path, encoding='utf-8')
        texts = text_df['text'].astype(str).tolist()
        n_rows = len(texts)

        if coeff.shape[0] != n_rows:
            raise ValueError(
                f"[B_fixed_coeff] {path} has {coeff.shape[0]} rows but the "
                f"current train split ({text_path}) has {n_rows} rows. "
                f"Refusing to load a coefficient table whose row count "
                f"does not match -- row-index correspondence cannot be "
                f"trusted.")
        if not np.all(np.isfinite(coeff)):
            raise ValueError(
                f"[B_fixed_coeff] {path} contains non-finite coefficient "
                f"values ({int((~np.isfinite(coeff)).sum())} rows).")
        if not np.all(coeff > 0):
            raise ValueError(
                f"[B_fixed_coeff] {path} contains non-positive coefficient "
                f"values ({int((coeff <= 0).sum())} rows); anchor_weight "
                f"must be strictly positive.")

        text_sha256 = _sha256_of_strings(texts)
        if meta.get('text_sha256') != text_sha256:
            raise ValueError(
                f"[B_fixed_coeff] {path}'s text_sha256 does not match the "
                f"current train split's text content ({text_path}). The "
                f"coefficient file's row order cannot be trusted against "
                f"this dataset -- it may have been built from a different "
                f"text_variant, a stale/regenerated CSV, or a different "
                f"dataset. Re-run scripts/export_fixed_anchor_weights.py "
                f"against the current data before using this file.")
        sig_ids = [parse_semantic_signature(t) for t in texts]
        sig_ids_sha256 = _sha256_of_strings(sig_ids)
        if meta.get('sig_ids_sha256') != sig_ids_sha256:
            raise ValueError(
                f"[B_fixed_coeff] {path}'s sig_ids_sha256 does not match "
                f"parse_semantic_signature(text) recomputed from the "
                f"current train split, even though text_sha256 matched. "
                f"This means semantic_signature.py's parsing logic has "
                f"changed since the file was built -- the per-row "
                f"coefficients are no longer valid for the CURRENT "
                f"signature grouping. Re-run "
                f"scripts/export_fixed_anchor_weights.py.")

        current_batch_size = int(config.get('batch_size', 64))
        current_seed = int(config.get('seed', 0))
        current_max_group_samples = max(1, current_batch_size // 8)
        mismatches = []
        if meta.get('batch_size') != current_batch_size:
            mismatches.append(
                f"batch_size: file={meta.get('batch_size')} vs "
                f"current={current_batch_size}")
        if meta.get('max_group_samples') != current_max_group_samples:
            mismatches.append(
                f"max_group_samples: file={meta.get('max_group_samples')} "
                f"vs current={current_max_group_samples}")
        if meta.get('base_seed') != current_seed:
            mismatches.append(
                f"base_seed: file={meta.get('base_seed')} vs "
                f"current={current_seed}")
        if mismatches:
            raise ValueError(
                f"[B_fixed_coeff] {path}'s GroupAwareBatchSampler config "
                f"does not match the current training config: "
                f"{'; '.join(mismatches)}. The coefficient estimate is "
                f"specific to the sampler config it was simulated under "
                f"(方向调整提案_ABCD实现进度.md); re-run "
                f"scripts/export_fixed_anchor_weights.py with matching "
                f"--batch_size/--max_group_samples/--seed, or pass matching "
                f"values to this training run.")

        self._logger.info(
            f"[B_fixed_coeff] Loaded {path}: {n_rows} rows, "
            f"n_epochs={meta.get('n_epochs')}, "
            f"git_commit={meta.get('git_commit')}, "
            f"coeff range=[{float(coeff.min()):.6g}, {float(coeff.max()):.6g}].")
        return torch.from_numpy(coeff.astype(np.float32))

    def _load_road_order_conflict_cache(self, config):
        """Load the offline conflict-pair cache built by
        scripts/build_road_order_relation_matrix.py for the train split.
        Returns a dict {row_idx: set(conflicting row_idx)} or None if the
        cache file is absent AND require_road_order_cache is False -- that
        combination triggers a per-batch fallback to signature-equivalent
        behavior with a one-time warning (useful for exercising the
        fallback path itself, e.g. in smoke tests before the real cache
        exists). For a formal C/D run, pass require_road_order_cache=True
        so a missing/stale cache aborts instead of silently training what
        amounts to A/B under a C/D exp_id."""
        dataset_name = config.get('dataset', '')
        cache_path = config.get('road_order_cache_path') or os.path.join(
            'raw_data', dataset_name, f'{dataset_name}_train_road_order_relation.npz')
        if not os.path.exists(cache_path):
            if self.require_road_order_cache:
                raise FileNotFoundError(
                    f"[A/B/C/D] positive_relation_mode='verified_road_order' and "
                    f"require_road_order_cache=True, but {cache_path} does not "
                    f"exist. Run scripts/build_road_order_relation_matrix.py for "
                    f"dataset={dataset_name} first; refusing to silently fall back "
                    f"to signature-equivalent behavior for a formal run.")
            self._logger.warning(
                f"[A/B/C/D] positive_relation_mode='verified_road_order' but "
                f"{cache_path} not found. Falling back to signature-equivalent "
                f"positive relation for every batch until this cache exists "
                f"(run scripts/build_road_order_relation_matrix.py).")
            return None
        data = np.load(cache_path)
        conflict_i, conflict_j, n_rows = data['conflict_i'], data['conflict_j'], int(data['n_rows'])
        conflicts = {}
        for a, b in zip(conflict_i.tolist(), conflict_j.tolist()):
            conflicts.setdefault(a, set()).add(b)
        self._logger.info(
            f"[A/B/C/D] Loaded road-order conflict cache {cache_path}: "
            f"{len(conflict_i)} conflict pairs over {n_rows} rows.")
        return conflicts

    def _build_pos_matrix_and_weight(self, sig_ids, row_inds, device):
        """Build (pos_matrix, anchor_weight) for the current batch per the
        active positive_relation_mode / anchor_reweight_mode.

        pos_matrix[i, j] == 1 means text-row j is a positive for
        trajectory-anchor i (traj->text direction); the reverse direction
        uses pos_matrix.T inside multi_positive_contrastive_loss, not a
        re-symmetrized matrix. Confirmed by reading loss.py's actual sim/
        num computation (not just its docstring): the first direction uses
        pos_matrix[i, j] with i indexing z_traj and j indexing z_text
        un-transposed; the second uses pos_matrix.T with no further
        compensating transpose.
        """
        from libcity.model.loss import _signature_pos_matrix
        pos_matrix = _signature_pos_matrix(sig_ids, device)

        if self.positive_relation_mode == 'verified_road_order':
            if self._road_order_conflict_cache is None:
                if not self._road_order_cache_warned:
                    self._logger.warning(
                        "[A/B/C/D] verified_road_order cache unavailable; "
                        "this batch (and all subsequent batches) fall back "
                        "to signature-equivalent positive relation.")
                    self._road_order_cache_warned = True
            else:
                # Cache contract (scripts/build_road_order_relation_matrix.py):
                # conflicts[a] = {b, ...} means judge_pair(facts[a], facts[b])
                # == 'violated', i.e. row a's OWN order claim is false of row
                # b's real road sequence. `a` is the CLAIM/caption row, `b`
                # is the REAL-SEQUENCE row being checked against it.
                #
                # pos_matrix[i, j] == 1 means text-row j is a positive for
                # trajectory-anchor i (loss.py's traj->text direction uses
                # pos_matrix[i, j] directly; text->traj uses pos_matrix.T,
                # confirmed by reading multi_positive_contrastive_loss's
                # actual sim/num computation, not just its docstring). The
                # text sitting at column j is row j's OWN caption, and the
                # trajectory being judged is row i's OWN real sequence. So
                # the entry to zero is pos_matrix[i, j] where row j's claim
                # is violated by row i's real sequence -- i.e. row i is in
                # conflicts[row_j], NOT "row_j is in conflicts[row_i]" (the
                # previous code queried the cache with the anchor row as the
                # claim side and the candidate row as the real-sequence
                # side, which is the opposite of what pos_matrix[i, j]
                # means).
                B = len(row_inds)
                n_flipped = 0
                for bj in range(B):
                    row_j = row_inds[bj]
                    conflict_set = self._road_order_conflict_cache.get(row_j)
                    if not conflict_set:
                        continue
                    for bi in range(B):
                        if bi == bj:
                            continue
                        if row_inds[bi] in conflict_set:
                            pos_matrix[bi, bj] = 0.0
                            n_flipped += 1
                # Log the first few batches that actually flip a pair, so a
                # formal C/D run can be verified (via the log) to be using
                # the real conflict cache rather than one where every batch
                # happens to miss all conflicting rows (e.g. too small a
                # batch size relative to group spacing, or a row-index
                # mismatch between the cache and the current dataloader).
                # Identical A vs C smoke metrics do NOT establish this --
                # with --smoke_batches 2 there may simply be no conflicting
                # pair in those two batches.
                if n_flipped > 0 and self._road_order_flip_batches_logged < 5:
                    self._logger.info(
                        f"[A/B/C/D] verified_road_order: this batch flipped "
                        f"{n_flipped} (anchor, positive) entries from "
                        f"signature-positive to negative due to a confirmed "
                        f"road-order conflict.")
                    self._road_order_flip_batches_logged += 1

        anchor_weight = None
        if self.anchor_reweight_mode == 'inverse_group_size':
            from collections import Counter
            cnt = Counter(sig_ids)
            weights = [1.0 / cnt[s] for s in sig_ids]
            anchor_weight = torch.tensor(weights, dtype=torch.float32, device=device)
        elif self.anchor_reweight_mode == 'fixed_coeff':
            # row_inds are each row's index into the ORIGINAL train-split
            # CSV (CrossModalSubDataset.__getitem__ returns `ind` unchanged
            # from the dataset's row order), which is exactly the index
            # space scripts/export_fixed_anchor_weights.py's coeff array is
            # keyed on (validated once at load time in
            # _load_fixed_coeff_table; not re-validated per batch here).
            # This path is paired with weight_normalize=False in the loss
            # call -- the coefficient already IS the long-run average
            # normalized share, so dividing by this batch's w.sum() again
            # would double-normalize.
            row_inds_t = torch.as_tensor(row_inds, dtype=torch.long)
            anchor_weight = self._fixed_coeff_table[row_inds_t].to(device)

        return pos_matrix, anchor_weight

    def evaluate(self, test_dataloader):
        # Cross-city zero-shot: shape-filtered load before evaluating.
        if self.cross_city_ckpt is not None:
            self._load_cross_city(self.cross_city_ckpt)
        return super().evaluate(test_dataloader)

    def _load_cross_city(self, ckpt_path):
        """Load only params whose shapes match the current (target-city)
        model. Vocab-sized params (MLM head, user head, coord/region buffers)
        differ between cities and are intentionally skipped — retrieval uses
        only the city-agnostic GAT/proj/text-tower path."""
        assert os.path.exists(ckpt_path), \
            f"cross_city_ckpt not found: {ckpt_path}"
        self._logger.info(f"[cross-city] Loading source-city weights: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location='cpu')
        src = ckpt['model'].state_dict()
        tgt = self.model.state_dict()
        matched, skipped = {}, []
        for k, v in src.items():
            if k in tgt and tgt[k].shape == v.shape:
                matched[k] = v
            else:
                skipped.append(k)
        tgt.update(matched)
        self.model.load_state_dict(tgt)
        self.model.to(self.device)
        self._logger.info(
            f"[cross-city] Loaded {len(matched)} params; "
            f"skipped {len(skipped)} vocab/size-mismatched "
            f"(e.g. {skipped[:5]}).")
        # Guard: if the city-agnostic core didn't load, the eval is meaningless.
        core_hits = [k for k in matched if any(
            s in k for s in ('traj_proj', 'text_proj', 'token_embedding',
                             'logit_scale'))]
        if not core_hits:
            raise RuntimeError(
                "[cross-city] No city-agnostic core params matched — "
                "checkpoint/architecture mismatch. Aborting eval.")
        self._logger.info(
            f"[cross-city] Core transfer params loaded: {len(core_hits)} "
            f"(GAT/proj/temperature).")

    def train(self, train_dataloader, eval_dataloader, test_dataloader=None):
        # Run-evidence log: lr_T_max is read from config.get('lr_T_max', 30)
        # in abstract_executor.py and is completely independent of
        # max_epoch (run_joint.py never writes a 'lr_T_max' key into config,
        # so this always resolves to the default 30). This means a
        # short --max_epoch N run shares the exact same CosineAnnealingLR
        # curve as the first N epochs of a full 30-epoch run, PROVIDED
        # init LR and scheduler.step() timing also match -- logging the
        # actual T_max and current LR here is the run-time evidence for
        # that claim, not just a static code-reading argument.
        current_lr = self.optimizer.param_groups[0]['lr']
        self._logger.info(
            f"[run-evidence] lr_scheduler_type={self.lr_scheduler_type}, "
            f"lr_T_max={getattr(self, 'lr_T_max', None)}, "
            f"max_epoch={self.epochs}, initial_lr={current_lr}, "
            f"anchor_reweight_mode={self.anchor_reweight_mode}, "
            f"positive_relation_mode={self.positive_relation_mode}")
        if self.resume_path:
            import os
            assert os.path.exists(self.resume_path), \
                f"resume_path not found: {self.resume_path}"
            self._logger.info(f"[Stage-2] Resuming weights from {self.resume_path}")
            ckpt = torch.load(self.resume_path, map_location='cpu', weights_only=False)
            source_state = ckpt['model'].state_dict()
            if self.local_alignment_enabled:
                incompat = self.model.load_state_dict(source_state, strict=False)
                expected = {k for k in self.model.state_dict()
                            if k.startswith('local_phrase_interval_head.')}
                missing = set(incompat.missing_keys)
                # The global-only M0 was serialized with inactive candidate
                # and city MLM heads. They are unused by this global forward
                # path; every shared encoder/projection parameter must load.
                inactive = {k for k in incompat.unexpected_keys
                            if k == 'candidate_bias' or k.startswith(
                                ('traj_token_proj.', 'mask_l_by_city.'))}
                unexpected = set(incompat.unexpected_keys) - inactive
                if unexpected or not missing.issubset(expected):
                    raise RuntimeError(
                        'Checkpoint is incompatible with local-alignment model: '
                        f'missing={incompat.missing_keys}, unexpected={incompat.unexpected_keys}')
                if inactive:
                    self._logger.info(
                        '[local-alignment] omitted inactive M0 heads: %s', sorted(inactive))
                if missing and missing != expected:
                    raise RuntimeError(
                        'Checkpoint contains a partial local phrase interval head: '
                        f'missing={sorted(missing)}')
                if missing:
                    self._logger.info(
                        '[local-alignment] loaded complete M0 weights; initialized only local head')
                else:
                    self._logger.info(
                        '[local-alignment] loaded complete model including local head')
            else:
                self.model.load_state_dict(source_state)
            self.model.to(self.device)
            self._logger.info("[Stage-2] Weights loaded. Optimizer/scheduler are FRESH.")

        if self.local_alignment_enabled:
            from libcity.executor.local_alignment_hook import LocalAlignmentHook
            arm = str(self.config.get('local_alignment_arm', 'joint_local'))
            if arm not in ('global_control', 'joint_local'):
                raise ValueError(f'unknown local_alignment_arm: {arm}')
            self.local_alignment_hook = LocalAlignmentHook(
                city=str(self.config.get('dataset')).lower(),
                spatial_path=self.config['local_alignment_spatial_train'],
                time_path=self.config['local_alignment_time_train'],
                train_dataset=train_dataloader.dataset,
                collate_fn=train_dataloader.collate_fn,
                active=(arm == 'joint_local'),
                temporal_every=int(self.config.get('local_alignment_temporal_every', 16)),
                spatial_weight=float(self.config.get('local_alignment_spatial_weight', 0.5)),
                temporal_weight=float(self.config.get('local_alignment_temporal_weight', 1.0)),
                seed=int(self.config.get('seed', 0)))
            self.local_alignment_eval_hook = LocalAlignmentHook(
                city=str(self.config.get('dataset')).lower(),
                spatial_path=self.config['local_alignment_spatial_eval'],
                time_path=self.config['local_alignment_time_eval'],
                train_dataset=eval_dataloader.dataset, active=False,
                collate_fn=eval_dataloader.collate_fn,
                seed=int(self.config.get('seed', 0)))

        if self.config.get('resume_training_state', False):
            ckpt = torch.load(self.resume_path, map_location='cpu', weights_only=False)
            self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            if self.lr_scheduler is not None and 'scheduler_state_dict' in ckpt:
                self.lr_scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            self.optimizer_updates = int(ckpt.get('optimizer_updates', 0))
            hook_state = ckpt.get('local_alignment_hook_state')
            if self.local_alignment_hook is not None and hook_state is not None:
                self.local_alignment_hook.load_state_dict(hook_state)
            self._logger.info('[resume-state] restored optimizer, scheduler, update count=%d, local hook=%s',
                              self.optimizer_updates, hook_state is not None)

        if self.freeze_mlm:
            self._freeze_mlm_components()

        if self.select_best_by_recall:
            result = self._train_recall_select(train_dataloader, eval_dataloader, test_dataloader)
        else:
            result = super().train(train_dataloader, eval_dataloader, test_dataloader)
        self._log_local_alignment_summary()
        return result

    def _log_local_alignment_summary(self):
        hook = getattr(self, 'local_alignment_hook', None)
        if hook is None:
            return
        uses = list(hook.time_pair_uses.values())
        summary = {
            'arm': self.config.get('local_alignment_arm'),
            'optimizer_updates': int(getattr(self, 'optimizer_updates', 0)),
            'time_pair_count': len(hook.time_rows),
            'time_branch_updates': hook.time_branch_updates,
            'unique_time_pairs_used': len(uses),
            'total_time_pair_uses': sum(uses),
            'min_pair_uses': min(uses) if uses else 0,
            'max_pair_uses': max(uses) if uses else 0,
            'mean_pair_uses': float(np.mean(uses)) if uses else 0.0,
            'spatial_queries': hook.spatial_queries,
            'spatial_input_questions': hook.spatial_input_questions,
            'spatial_source_unmapped_questions': hook.spatial_unmapped_questions,
        }
        os.makedirs(self.evaluate_res_dir, exist_ok=True)
        with open(os.path.join(self.evaluate_res_dir,
                               'local_alignment_training_summary.json'),
                  'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, sort_keys=True)
        self._logger.info('[local-alignment-summary] %s', json.dumps(summary, sort_keys=True))

    def _freeze_mlm_components(self):
        """Freeze token embedding + MLM head so Stage-3 only tunes cross-modal heads."""
        frozen = 0
        for name, p in self.model.named_parameters():
            if ('mask_lm' in name or 'embedding.token' in name or 'mlm' in name.lower()):
                if p.requires_grad:
                    p.requires_grad = False
                    frozen += p.numel()
        self._logger.info(f"[Stage-3] Froze {frozen} MLM/embedding params.")

    def _save_best_alias(self, src_epoch_path):
        """Copy the just-saved epoch ckpt to a stable `_best.tar` filename so
        downstream scripts can reference the best ckpt without knowing which
        epoch won. The base framework only writes `_epoch{N}.tar`."""
        import shutil
        best_path = os.path.join(
            self.cache_dir,
            '{}_{}_best.tar'.format(self.config['model'], self.config['dataset']))
        shutil.copyfile(src_epoch_path, best_path)
        self._logger.info('Updated best alias -> {}'.format(best_path))

    @torch.no_grad()
    def _compute_eval_recall(self, eval_dataloader):
        """Compute Recall@1_traj2text on the eval set; used for best-ckpt selection.

        local_unordered alignment (user correction point 3: "training,
        model selection, and diagnostics must all call the same scoring
        function"): when alignment_mode='local_unordered', this uses the
        same text_to_traj_maxsim_matrix the training loss (and any later
        diagnostic script) calls, instead of falling back to pooled-vector
        cosine similarity. This only changes the model-selection metric; it
        does not alter what the model computes or how it is trained.

        Kept as a standalone entry point (e.g. for ad-hoc scoring of an
        already-trained checkpoint), but _train_recall_select no longer
        calls this during training -- see _valid_epoch's compute_recall
        param for why (two independent enumerate(eval_dataloader) passes
        per epoch, each forking DataLoader workers, deadlocked both
        local_unordered runs on 2026-10-30).
        """
        if self.use_candidate:
            return self._valid_candidate_epoch(eval_dataloader, -1, compute_recall=True)[2]
        self.model.eval()
        use_local = getattr(self.model, 'use_local_unordered', False)
        all_traj, all_text = [], []
        all_traj_tok, all_traj_tok_mask = [], []
        all_text_tok, all_text_tok_mask = [], []
        for i, batch in enumerate(eval_dataloader):
            if self.smoke_batches and i >= self.smoke_batches:
                self._logger.info(
                    '[smoke] stopping _compute_eval_recall after %d batches',
                    self.smoke_batches)
                break
            contra_view1, contra_view2, padding_masks1, padding_masks2, \
                batch_temporal_mat1, batch_temporal_mat2, \
                X, targets, target_masks, padding_masks, batch_temporal_mat, \
                texts, row_inds = batch[:13]
            contra_view1 = contra_view1.to(self.device)
            contra_view2 = contra_view2.to(self.device)
            padding_masks1 = padding_masks1.to(self.device)
            padding_masks2 = padding_masks2.to(self.device)
            batch_temporal_mat1 = batch_temporal_mat1.to(self.device)
            batch_temporal_mat2 = batch_temporal_mat2.to(self.device)
            X = X.to(self.device)
            padding_masks = padding_masks.to(self.device)
            batch_temporal_mat = batch_temporal_mat.to(self.device)

            z_traj1, z_traj2, z_text, _, _, aux = self.model(
                contra_view1=contra_view1, contra_view2=contra_view2,
                argument_methods1=self.data_argument1,
                argument_methods2=self.data_argument2,
                masked_input=X, padding_masks=padding_masks,
                batch_temporal_mat=batch_temporal_mat,
                texts=texts,
                padding_masks1=padding_masks1,
                batch_temporal_mat1=batch_temporal_mat1,
                padding_masks2=padding_masks2,
                batch_temporal_mat2=batch_temporal_mat2,
                graph_dict=self.graph_dict,
                city=getattr(self, '_current_city', None),
                compute_mlm=self.compute_mlm,
                candidate_input=batch[13] if self.use_candidate else None,
            )
            if z_text is None:
                continue
            z_avg = (z_traj1 + z_traj2) / 2.0
            all_traj.append(z_avg.cpu())
            all_text.append(z_text.cpu())

            if use_local:
                local_tokens = aux.get('local_tokens') if aux else None
                if local_tokens is None:
                    raise RuntimeError(
                        "alignment_mode='local_unordered' but the model's "
                        "forward() did not populate aux['local_tokens'] "
                        "for an eval batch with z_text is not None.")
                all_traj_tok.append(local_tokens['traj_tok'].cpu())
                all_traj_tok_mask.append(local_tokens['traj_tok_mask'].cpu())
                all_text_tok.append(local_tokens['text_tok'].cpu())
                all_text_tok_mask.append(local_tokens['text_tok_mask'].cpu())

        return self._recall1_from_collected(
            all_traj, all_text, use_local,
            all_traj_tok, all_traj_tok_mask, all_text_tok, all_text_tok_mask)

    def _recall1_from_collected(self, all_traj, all_text, use_local,
                                 all_traj_tok, all_traj_tok_mask,
                                 all_text_tok, all_text_tok_mask):
        """Shared tail end of _compute_eval_recall and _valid_epoch's
        compute_recall path: turn already-collected pooled (and, for
        local_unordered, token-level) embeddings into Recall@1_traj2text.
        """
        if not all_traj:
            return 0.0

        if use_local:
            traj_tok, traj_tok_mask = self._pad_cat_tokens(all_traj_tok, all_traj_tok_mask)
            text_tok, text_tok_mask = self._pad_cat_tokens(all_text_tok, all_text_tok_mask)
            # Rows were accumulated on CPU across the eval loop (the full
            # eval set's embeddings don't all fit in GPU memory at once),
            # but the MaxSim matmul/argsort below never moved them back to
            # GPU -- this ran the whole thing on CPU even though the subset
            # is only maxsim_test_subset_size (default 3000) rows and fits
            # on GPU trivially. Move back to self.device now that we're
            # down to subset scale; .item()/.tolist() below pull the final
            # scalars back to CPU as needed, nothing GPU-resident leaks out.
            traj_tok = traj_tok.to(self.device)
            traj_tok_mask = traj_tok_mask.to(self.device)
            text_tok = text_tok.to(self.device)
            text_tok_mask = text_tok_mask.to(self.device)
            # Rows with missing text (texts[i]=='') have text_tok_mask[i] all
            # False -- the pooled path papers over this by substituting
            # avg_traj as the text embedding, but there is no token-level
            # analogue of that substitution (see forward()'s comment on
            # missing_mask), so text_to_traj_maxsim_matrix would raise
            # ValueError if any such row reached it. Per 用户 decision
            # (2026-10-28): drop these rows from MaxSim model-selection
            # scoring entirely, dropping BOTH the row (that trajectory's
            # query) and the column (that text as any other trajectory's
            # candidate) so the remaining matrix stays square with a valid
            # diagonal ground truth -- not just the column, since the
            # dropped row's own ground-truth column would otherwise still
            # be an empty target.
            valid = text_tok_mask.any(dim=1)
            if not valid.all():
                n_dropped = int((~valid).sum())
                self._logger.info(
                    '[_recall1_from_collected] dropping %d / %d eval rows with '
                    'missing text (empty text_tok_mask) from MaxSim model-'
                    'selection scoring', n_dropped, valid.numel())
            if valid.sum() < 2:
                return 0.0
            traj_tok, traj_tok_mask = traj_tok[valid], traj_tok_mask[valid]
            text_tok, text_tok_mask = text_tok[valid], text_tok_mask[valid]
            sim = text_to_traj_maxsim_matrix(traj_tok, traj_tok_mask, text_tok, text_tok_mask)
            self.last_recall_metrics = self._bidirectional_retrieval_metrics(sim)
            return self.last_recall_metrics['traj_to_text_r1']

        traj = F.normalize(torch.cat(all_traj, dim=0), dim=-1).to(self.device)
        text = F.normalize(torch.cat(all_text, dim=0), dim=-1).to(self.device)
        sim = traj @ text.T
        self.last_recall_metrics = self._bidirectional_retrieval_metrics(sim)
        return self.last_recall_metrics['traj_to_text_r1']

    @staticmethod
    def _bidirectional_retrieval_metrics(sim):
        """Return R@1 and MRR in both directions for square paired eval pools."""
        labels = torch.arange(sim.size(0), device=sim.device)
        result = {}
        for direction, scores in (('traj_to_text', sim),
                                  ('text_to_traj', sim.T)):
            order = scores.argsort(dim=1, descending=True)
            ranks = (order == labels[:, None]).nonzero(as_tuple=False)[:, 1] + 1
            result[f'{direction}_r1'] = (ranks == 1).float().mean().item()
            result[f'{direction}_mrr'] = (1.0 / ranks.float()).mean().item()
        return result

    @staticmethod
    def _pad_cat_tokens(tok_list, mask_list):
        """Concatenate per-batch (b, T_b, D) token tensors (and matching
        (b, T_b) bool masks) whose T_b may differ across batches into one
        (sum_b, max_T, D) / (sum_b, max_T) pair, zero-padding the tail.
        Padded positions are masked out (mask=False); text_to_traj_maxsim_matrix
        masks with -inf before taking max, so it never relies on this
        padding value being "small enough" to lose on its own.
        """
        max_len = max(t.shape[1] for t in tok_list)
        dim = tok_list[0].shape[-1]
        padded_tok, padded_mask = [], []
        for tok, mask in zip(tok_list, mask_list):
            b, length, _ = tok.shape
            if length < max_len:
                pad_tok = torch.zeros(b, max_len - length, dim, dtype=tok.dtype)
                tok = torch.cat([tok, pad_tok], dim=1)
                pad_mask = torch.zeros(b, max_len - length, dtype=mask.dtype)
                mask = torch.cat([mask, pad_mask], dim=1)
            padded_tok.append(tok)
            padded_mask.append(mask)
        return torch.cat(padded_tok, dim=0), torch.cat(padded_mask, dim=0)

    def _train_recall_select(self, train_dataloader, eval_dataloader, test_dataloader=None):
        """Mirror of base train(), but tracks best ckpt by Recall@1 instead of val_loss."""
        self._logger.info('[Stage-3] Training; best ckpt selected by %s.',
                          'full.text2traj.legal_hit@1' if self.use_candidate else 'Recall@1_traj2text')
        best_recall = -1.0
        wait = 0
        best_epoch = -1
        train_time, eval_time = [], []
        train_loss, train_acc = [], []
        eval_loss, eval_acc = [], []
        lr_list = []

        num_batches = len(train_dataloader)
        self._logger.info("Num_batches: train={}, eval={}".format(num_batches, len(eval_dataloader)))

        # The gate must compare against the actual M0 checkpoint on this exact
        # eval pool. The published 3k-row reference uses a different candidate
        # pool and cannot serve as a numeric baseline here.
        retrieval_reference = None
        if self.local_alignment_enabled and not self.config.get('local_alignment_from_scratch', False):
            self._valid_epoch(eval_dataloader, -1, mode='M0-reference', compute_recall=True)
            retrieval_reference = dict(self.last_recall_metrics)
            ref_path = os.path.join(self.evaluate_res_dir, 'm0_retrieval_reference.json')
            with open(ref_path, 'w', encoding='utf-8') as f:
                json.dump({'same_eval_pool': True, 'metrics': retrieval_reference}, f, indent=2)
            self._logger.info('[local-alignment-m0-reference] %s',
                              json.dumps(retrieval_reference, sort_keys=True))
        elif self.local_alignment_enabled:
            self._logger.info('[scratch] random trajectory initialization; no M0 weights loaded; '
                              '98%% acceptance pending an independently evaluated reference on clean inputs')

        for epoch_idx in range(self.epochs):
            start_time = time.time()
            tr_loss, tr_acc = self._train_epoch(train_dataloader, epoch_idx)
            t1 = time.time()
            train_time.append(t1 - start_time)
            train_loss.append(tr_loss)
            train_acc.append(tr_acc)

            t2 = time.time()
            ev_loss, ev_acc, recall1 = self._valid_epoch(
                eval_dataloader, epoch_idx, mode='Eval', compute_recall=True)
            retrieval_metrics = dict(self.last_recall_metrics)
            if getattr(self, 'local_alignment_eval_hook', None) is not None:
                local_metrics = self.local_alignment_eval_hook.evaluate_dev(
                    self.model, self.graph_dict, batch_size=eval_dataloader.batch_size or 64,
                    max_examples=(self.smoke_batches * (eval_dataloader.batch_size or 64)
                                  if self.smoke_batches else 0))
                local_metrics['epoch'] = epoch_idx
                local_metrics['global_retrieval'] = retrieval_metrics
                if retrieval_reference is not None:
                    local_metrics['retrieval_gate'] = {
                        key: retrieval_metrics[key] >= 0.98 * value
                        for key, value in retrieval_reference.items()
                    }
                    local_metrics['retrieval_gate_pass'] = all(
                        local_metrics['retrieval_gate'].values())
                else:
                    local_metrics['retrieval_gate_pass'] = None
                    local_metrics['retrieval_gate_status'] = 'pending_unified_clean_reference'
                metric_path = os.path.join(
                    self.evaluate_res_dir, f'local_alignment_dev_epoch{epoch_idx}.json')
                with open(metric_path, 'w', encoding='utf-8') as f:
                    json.dump(local_metrics, f, ensure_ascii=False, indent=2)
                self._logger.info('[local-alignment-dev] %s', json.dumps(
                    {k: v for k, v in local_metrics.items() if k != 'temporal'},
                    ensure_ascii=False, sort_keys=True))
                self._logger.info('[local-alignment-time-dev] %s', json.dumps(
                    local_metrics['temporal'], ensure_ascii=False, sort_keys=True))
            end_time = time.time()
            eval_time.append(end_time - t2)
            eval_loss.append(ev_loss)
            eval_acc.append(ev_acc)

            if self.lr_scheduler is not None:
                if self.lr_scheduler_type.lower() == 'reducelronplateau':
                    self.lr_scheduler.step(ev_loss)
                elif self.lr_scheduler_type.lower() == 'cosinelr':
                    self.lr_scheduler.step(epoch_idx + 1)
                else:
                    self.lr_scheduler.step()

            log_lr = self.optimizer.param_groups[0]['lr']
            lr_list.append(log_lr)
            self._logger.info(
                'Epoch [{}/{}] train_loss={:.4f} val_loss={:.4f} Recall@1={:.4f} lr={:.6f} ({:.1f}s)'.format(
                    epoch_idx, self.epochs, tr_loss, ev_loss, recall1, log_lr, end_time - start_time))

            if recall1 > best_recall:
                wait = 0
                if self.saved:
                    fn = self.save_model_with_epoch(epoch_idx)
                    self._save_best_alias(fn)
                    self._logger.info('Recall@1 up {:.4f} -> {:.4f}, saved {}'.format(
                        best_recall if best_recall >= 0 else 0.0, recall1, fn))
                best_recall = recall1
                best_epoch = epoch_idx
            else:
                wait += 1
                if wait == self.patience and self.use_early_stop:
                    self._logger.warning('Early stopping at epoch %d (best Recall@1=%.4f @ epoch %d)' %
                                         (epoch_idx, best_recall, best_epoch))
                    break

            if (not self.skip_test_loading and not self.use_candidate
                    and (epoch_idx + 1) % self.test_every == 0):
                self.evaluate(test_dataloader)

        if self.load_best_epoch and best_epoch >= 0:
            self.load_model_with_epoch(best_epoch)
        return best_recall

    @torch.no_grad()
    def _enqueue(self, z_traj, z_text):
        B = z_traj.shape[0]
        ptr = self._queue_ptr
        end = ptr + B
        if end <= self.queue_size:
            self._queue_traj[ptr:end] = z_traj.detach().cpu()
            self._queue_text[ptr:end] = z_text.detach().cpu()
        else:
            tail = self.queue_size - ptr
            self._queue_traj[ptr:] = z_traj[:tail].detach().cpu()
            self._queue_text[ptr:] = z_text[:tail].detach().cpu()
            self._queue_traj[:B - tail] = z_traj[tail:].detach().cpu()
            self._queue_text[:B - tail] = z_text[tail:].detach().cpu()
        self._queue_ptr = end % self.queue_size
        if end >= self.queue_size:
            self._queue_full = True

    def _compute_spatial_dist(self, z_traj):
        """Compute pairwise L2 distance matrix from trajectory embeddings."""
        with torch.no_grad():
            diff = z_traj.unsqueeze(1) - z_traj.unsqueeze(0)
            return (diff ** 2).sum(-1).sqrt()

    def _train_epoch(self, train_dataloader, epoch_idx):
        batches_seen = epoch_idx * len(train_dataloader)
        self.model = self.model.train()

        epoch_loss = []
        total_correct_l = 0
        total_active_elements_l = 0

        profile = None
        throughput = None
        throughput_report = None
        if self.use_candidate and self.config.get('candidate_throughput', False):
            if self.config.get('candidate_profile', False):
                raise ValueError('Throughput timing requires candidate_profile=False')
            from libcity.executor.candidate_profile import CandidateThroughput
            throughput = CandidateThroughput(self.device)
        if self.use_candidate and self.config.get('candidate_profile', False):
            from libcity.executor.candidate_profile import CandidateProfile
            profile = CandidateProfile(self.device)
        for i, batch in tqdm(enumerate(train_dataloader),
                              desc="Train epoch={}".format(epoch_idx),
                              total=len(train_dataloader)):
            if self.smoke_batches and i >= self.smoke_batches:
                self._logger.info(
                    '[smoke] stopping _train_epoch after %d batches',
                    self.smoke_batches)
                break
            if profile is not None:
                profile.index = i
                profile.mark('data_wait_and_previous_logging')
            contra_view1, contra_view2, padding_masks1, padding_masks2, \
                batch_temporal_mat1, batch_temporal_mat2, \
                X, targets, target_masks, padding_masks, batch_temporal_mat, \
                texts, row_inds = batch[:13]

            contra_view1 = contra_view1.to(self.device)
            contra_view2 = contra_view2.to(self.device)
            padding_masks1 = padding_masks1.to(self.device)
            padding_masks2 = padding_masks2.to(self.device)
            batch_temporal_mat1 = batch_temporal_mat1.to(self.device)
            batch_temporal_mat2 = batch_temporal_mat2.to(self.device)
            X = X.to(self.device)
            targets = targets.to(self.device)
            target_masks = target_masks.to(self.device)
            padding_masks = padding_masks.to(self.device)
            batch_temporal_mat = batch_temporal_mat.to(self.device)

            if profile is not None:
                profile.mark('transfer')
            z_traj1, z_traj2, z_text, predictions_l, logit_scale, aux = self.model(
                contra_view1=contra_view1, contra_view2=contra_view2,
                argument_methods1=self.data_argument1,
                argument_methods2=self.data_argument2,
                masked_input=X, padding_masks=padding_masks,
                batch_temporal_mat=batch_temporal_mat,
                texts=texts,
                padding_masks1=padding_masks1,
                batch_temporal_mat1=batch_temporal_mat1,
                padding_masks2=padding_masks2,
                batch_temporal_mat2=batch_temporal_mat2,
                graph_dict=self.graph_dict,
                city=getattr(self, '_current_city', None),
                compute_mlm=self.compute_mlm,
                candidate_input=batch[13] if (self.use_candidate or self.local_alignment_enabled) else None,
            )

            if profile is not None:
                profile.mark('forward')
            mean_loss_l = torch.tensor(0.0, device=z_traj1.device)
            num_active_l = 0
            if predictions_l is not None:
                targets_l, target_masks_l = targets[..., 0], target_masks[..., 0]
                mean_loss_l, _, num_active_l = self._cal_loss(
                    predictions_l, targets_l, target_masks_l)

            if self.contra_ratio > 0:
                mean_loss_con = self._contrastive_loss(
                    z_traj1, z_traj2, self.contra_loss_type)
            else:
                mean_loss_con = torch.tensor(0.0, device=z_traj1.device)

            mean_loss = self.mlm_ratio * mean_loss_l + self.contra_ratio * mean_loss_con

            if z_text is not None:
                z_avg = (z_traj1 + z_traj2) / 2.0
                spatial_dist = self._compute_spatial_dist(z_traj1.detach())

                # Pull direction-specific scales from the aux dict (always
                # populated even when n_regions=0). Falls back to the legacy
                # single logit_scale to keep the loss API forgiving.
                ls_t2t = aux.get('logit_scale_t2t', logit_scale) if aux else logit_scale
                ls_r2t = aux.get('logit_scale_r2t', logit_scale) if aux else logit_scale

                mp_coverage = (0, 0)
                mp_diag = {}
                if self.use_candidate:
                    if profile is not None:
                        profile.mark('representation_losses')
                    cross_loss, mp_diag = self._candidate_loss(
                        aux['candidate'], batch[13]['facts'], logit_scale,
                        profile=profile,
                        collect_diagnostics=(not self.config.get('candidate_sparse_diagnostics', False)
                                             or i % self.log_batch == 0))
                elif self.use_local_unordered:
                    # Strong-baseline stage 2: unordered local-token set
                    # match, replacing M0's pooled-vector pairing. Same
                    # single-positive diagonal pairing, same logit_scale,
                    # same self.cross_ratio weighting as the M0 branches
                    # below -- only the similarity function differs (see
                    # loss.local_unordered_contrastive_loss docstring: this
                    # is NOT combined with multi_positive/hard-neg/margin/
                    # queue, enforced in __init__).
                    local_tokens = aux.get('local_tokens') if aux else None
                    if local_tokens is None:
                        raise RuntimeError(
                            "alignment_mode='local_unordered' but the model's "
                            "forward() did not populate aux['local_tokens']. "
                            "This means use_local_unordered is out of sync "
                            "between the executor and the model config.")
                    cross_loss = local_unordered_contrastive_loss(
                        traj_tok=local_tokens['traj_tok'],
                        traj_mask=local_tokens['traj_tok_mask'],
                        text_tok=local_tokens['text_tok'],
                        text_mask=local_tokens['text_tok_mask'],
                        temperature=self.temperature, logit_scale=logit_scale)
                elif self.multi_positive:
                    sig_ids = [parse_semantic_signature(t) for t in texts]
                    if self.positive_relation_mode == 'signature' and \
                            self.anchor_reweight_mode == 'none':
                        # A (and the historical-behavior path): byte-identical
                        # to the pre-A/B/C/D-refactor call.
                        cross_loss = multi_positive_contrastive_loss(
                            z_traj=z_avg, z_text=z_text, sig_ids=sig_ids,
                            temperature=self.temperature, logit_scale=logit_scale)
                    else:
                        # B/C/D: build an explicit relation matrix (and/or
                        # anchor weight) and call the generalized interface.
                        pos_matrix, anchor_weight = self._build_pos_matrix_and_weight(
                            sig_ids, row_inds, z_avg.device)
                        # fixed_coeff: anchor_weight[i] is already row i's
                        # precomputed long-run average normalized weight
                        # share (see _load_fixed_coeff_table) -- aggregating
                        # with weight_normalize=True would divide by this
                        # batch's w.sum() again and reintroduce the
                        # batch-composition jitter the intervention exists
                        # to remove. inverse_group_size (B/D) keeps the
                        # default True unchanged.
                        weight_normalize = (
                            self.anchor_reweight_mode != 'fixed_coeff')
                        cross_loss = multi_positive_contrastive_loss(
                            z_traj=z_avg, z_text=z_text, pos_matrix=pos_matrix,
                            anchor_weight=anchor_weight,
                            temperature=self.temperature, logit_scale=logit_scale,
                            weight_normalize=weight_normalize)
                        with torch.no_grad():
                            pos_count_t2r = pos_matrix.sum(dim=1)
                            pos_count_r2t = pos_matrix.sum(dim=0)
                            sig_pos_count = torch.tensor(
                                [float(sig_ids.count(s)) for s in sig_ids],
                                device=z_avg.device)
                            mp_diag = {
                                "mp_pos_count_t2r": pos_count_t2r.mean().item(),
                                "mp_pos_count_r2t": pos_count_r2t.mean().item(),
                                "mp_pairs_kept_ratio": (
                                    pos_count_t2r.sum() / sig_pos_count.sum()).item(),
                                "mp_neg_count": (
                                    pos_matrix.size(1) - pos_count_t2r).mean().item(),
                            }
                    from collections import Counter
                    cnt = Counter(sig_ids)
                    sizes = list(cnt.values())
                    total_pos_pairs = sum(v * (v - 1) for v in sizes)
                    mean_pos = total_pos_pairs / max(1, len(sig_ids))
                    mp_coverage = (
                        round(mean_pos, 2), max(sizes) if sizes else 0)
                elif self.queue_size > 0 and self._queue_full:
                    q_text = self._queue_text.to(self.device)
                    z_text_neg_pool = torch.cat([z_text, q_text], dim=0)
                    cross_loss = adaptive_hard_negative_contrastive_loss(
                        z_traj=z_avg,
                        z_text=z_text_neg_pool,
                        spatial_dist_mat=None,
                        temperature=self.temperature,
                        hard_ratio=0.0,
                        top_k_neighbors=self.hard_neg_top_k,
                        logit_scale=logit_scale,
                        logit_scale_t2t=ls_t2t,
                        logit_scale_r2t=ls_r2t,
                        bidirectional=False,
                    )
                else:
                    cross_loss = adaptive_hard_negative_contrastive_loss(
                        z_traj=z_avg,
                        z_text=z_text,
                        spatial_dist_mat=spatial_dist,
                        temperature=self.temperature,
                        hard_ratio=self.hard_neg_ratio,
                        top_k_neighbors=self.hard_neg_top_k,
                        logit_scale=logit_scale,
                        logit_scale_t2t=ls_t2t,
                        logit_scale_r2t=ls_r2t,
                        bidirectional=True,
                    )
                if self.margin_ratio > 0:
                    m_loss = margin_contrastive_loss(
                        z_traj=z_avg,
                        z_text=z_text,
                        logit_scale=logit_scale,
                        temperature=self.temperature,
                        margin=self.margin
                    )
                else:
                    m_loss = torch.tensor(0.0, device=mean_loss.device)
                mean_loss = mean_loss + self.cross_ratio * cross_loss + self.margin_ratio * m_loss

                # ---- STEP6B: Semantic Anchor Bank alignment loss ----
                # Needs both z_avg (traj) and z_text, which only exist inside
                # this branch -- unlike the other aux_* losses below, which
                # only need the `aux` dict and can live outside it.
                anchor_loss = torch.tensor(0.0, device=mean_loss.device)
                if self.aux_ratio_anchor > 0 and aux is not None and 'anchor_emb' in aux:
                    anchor_loss = anchor_alignment_loss(
                        z_traj=z_avg, z_text=z_text, anchor_emb=aux['anchor_emb'],
                        tau_a=self.anchor_tau)
                    mean_loss = mean_loss + self.aux_ratio_anchor * anchor_loss

                if self.queue_size > 0:
                    self._enqueue(z_avg, z_text)
            else:
                cross_loss = torch.tensor(0.0)
                m_loss = torch.tensor(0.0)
                anchor_loss = torch.tensor(0.0)
                mp_coverage = (0, 0)
                mp_diag = {}

            # ---- Auxiliary region-classification loss (#4) ----
            # Adds dense per-sample supervision: both traj pooled emb and
            # text emb predict the same KMeans region label of the start
            # road. log(256) baseline ~ 5.5; with this signal cross-modal
            # alignment doesn't have to come purely from InfoNCE on 152k
            # candidates. Skipped silently when n_regions=0.
            aux_loss_traj = torch.tensor(0.0, device=mean_loss.device)
            aux_loss_text = torch.tensor(0.0, device=mean_loss.device)
            if aux is not None and self.aux_ratio > 0:
                labels = aux['region_labels']
                aux_loss_traj = F.cross_entropy(aux['traj_region_logits'], labels)
                if aux['text_region_logits'] is not None:
                    aux_loss_text = F.cross_entropy(aux['text_region_logits'], labels)
                mean_loss = mean_loss + self.aux_ratio * (aux_loss_traj + aux_loss_text)

            # ---- v13 downstream-aligned aux losses ----
            # All three are zero unless the corresponding aux_ratio_* > 0
            # AND the forward returned the matching keys.
            aux_loss_dest = torch.tensor(0.0, device=mean_loss.device)
            aux_loss_dur = torch.tensor(0.0, device=mean_loss.device)
            aux_loss_user = torch.tensor(0.0, device=mean_loss.device)
            dual_loss = torch.tensor(0.0, device=mean_loss.device)
            if aux is not None:
                if self.aux_ratio_dest_region > 0 and 'traj_dest_region_logits' in aux:
                    aux_loss_dest = F.cross_entropy(
                        aux['traj_dest_region_logits'], aux['dest_region_labels'])
                    mean_loss = mean_loss + self.aux_ratio_dest_region * aux_loss_dest
                if self.aux_ratio_duration > 0 and 'duration_pred' in aux:
                    # MSE on log(minutes+1) — robust to long-tail outliers
                    # without the heavy long-tail penalty of raw MSE.
                    aux_loss_dur = F.mse_loss(aux['duration_pred'], aux['duration_target'])
                    mean_loss = mean_loss + self.aux_ratio_duration * aux_loss_dur
                if self.aux_ratio_user > 0 and 'user_logits' in aux:
                    aux_loss_user = F.cross_entropy(aux['user_logits'], aux['user_labels'])
                    mean_loss = mean_loss + self.aux_ratio_user * aux_loss_user
                # ---- A: dual-granularity alignment loss ----
                # Cross-entropy pulls each per-road GAT embedding toward its
                # road-class phrase. City-agnostic (shared 14-way ontology), so
                # it grounds the traj tower in text semantics that transfer.
                if self.aux_ratio_dual_align > 0 and 'dual_logits' in aux:
                    dual_loss = F.cross_entropy(aux['dual_logits'], aux['dual_labels'])
                    mean_loss = mean_loss + self.aux_ratio_dual_align * dual_loss

            local_alignment_loss = torch.tensor(0.0, device=mean_loss.device)
            if getattr(self, 'local_alignment_hook', None) is not None:
                local_alignment_loss, local_alignment_stats = self.local_alignment_hook.loss(
                    model=self.model, row_inds=row_inds,
                    local_alignment=aux.get('local_alignment') if aux else None,
                    graph_dict=self.graph_dict, batch_index=i)
                mean_loss = mean_loss + local_alignment_loss
            else:
                local_alignment_stats = {}

            if self.l2_reg is not None:
                from libcity.model import loss as loss_module
                raw_total_loss = mean_loss + self.l2_reg * loss_module.l2_reg_loss(self.model)
            else:
                raw_total_loss = mean_loss

            total_loss = raw_total_loss / self.grad_accmu_steps
            batches_seen += 1
            if profile is not None:
                profile.mark('remaining_losses')
            total_loss.backward()
            if profile is not None:
                profile.mark('backward')

            local_head_grad_norm = 0.0
            local_head = getattr(self.model, 'local_phrase_interval_head', None)
            if local_head is not None:
                grads = [p.grad.detach().norm(2) for p in local_head.parameters()
                         if p.grad is not None]
                if grads:
                    local_head_grad_norm = torch.stack(grads).norm(2).item()

            if self.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)

            if batches_seen % self.grad_accmu_steps == 0:
                self.optimizer.step()
                self.optimizer_updates += 1
                if self.lr_scheduler_type == 'cosinelr' and self.lr_scheduler is not None:
                    self.lr_scheduler.step_update(num_updates=batches_seen // self.grad_accmu_steps)
                self.optimizer.zero_grad()

            if profile is not None:
                profile.mark('optimizer')
            with torch.no_grad():
                if predictions_l is not None:
                    total_correct_l += self._cal_acc(
                        predictions_l, targets_l, target_masks_l)
                    total_active_elements_l += num_active_l.item()
                epoch_loss.append(mean_loss.item())

            if i % self.log_batch == 0:
                ls_t2t_log = (aux.get('logit_scale_t2t').item()
                              if aux and aux.get('logit_scale_t2t') is not None
                              else logit_scale.item())
                ls_r2t_log = (aux.get('logit_scale_r2t').item()
                              if aux and aux.get('logit_scale_r2t') is not None
                              else logit_scale.item())
                self._logger.info({
                    "mode": "Train", "epoch": epoch_idx, "iter": i,
                    "lr": self.optimizer.param_groups[0]['lr'],
                    "Loc acc(%)": (total_correct_l / total_active_elements_l * 100
                                   if total_active_elements_l else 0.0),
                    "global_align_loss": cross_loss.item() if isinstance(cross_loss, torch.Tensor) else cross_loss,
                    "dual_align_loss": dual_loss.item() if isinstance(dual_loss, torch.Tensor) else dual_loss,
                    "anchor_loss": anchor_loss.item() if isinstance(anchor_loss, torch.Tensor) else anchor_loss,
                    "mlm_loss": mean_loss_l.item() if isinstance(mean_loss_l, torch.Tensor) else mean_loss_l,
                    "aux_loss": (aux_loss_traj.item() + aux_loss_text.item()
                                 + aux_loss_dest.item() + aux_loss_dur.item()
                                 + aux_loss_user.item()),
                    "total_loss": raw_total_loss.item(),
                    "local_alignment_loss": local_alignment_loss.item(),
                    "local_alignment_stats": local_alignment_stats,
                    "local_head_grad_norm": local_head_grad_norm,
                    "multi_positive_coverage": (mp_coverage[0], mp_coverage[1]),
                    **mp_diag,
                    "MLM loss": mean_loss_l.item() if isinstance(mean_loss_l, torch.Tensor) else mean_loss_l,
                    "Traj contra loss": mean_loss_con.item(),
                    "Cross modal loss": cross_loss.item() if isinstance(cross_loss, torch.Tensor) else cross_loss,
                    "Margin loss": m_loss.item() if isinstance(m_loss, torch.Tensor) else m_loss,
                    "Region loss (traj/text)": (aux_loss_traj.item(), aux_loss_text.item()),
                    "Dest/Dur/User aux": (aux_loss_dest.item(), aux_loss_dur.item(), aux_loss_user.item()),
                    "Dual align loss": dual_loss.item() if isinstance(dual_loss, torch.Tensor) else dual_loss,
                    "Anchor loss (JS)": anchor_loss.item() if isinstance(anchor_loss, torch.Tensor) else anchor_loss,
                    "logit_scale": logit_scale.item(),
                    "logit_scale (t2t/r2t)": (ls_t2t_log, ls_r2t_log),
                })

            if throughput is not None:
                throughput.step_end(len(row_inds))
                if i + 1 == len(train_dataloader) or (self.smoke_batches and i + 1 == self.smoke_batches):
                    throughput_report = throughput.report()

        if throughput is not None:
            import json
            self._logger.info('[candidate-throughput] %s', json.dumps(
                throughput_report if throughput_report is not None else throughput.report()))
        if profile is not None:
            import json
            self._logger.info('[candidate-profile] %s', json.dumps(profile.report()))
        epoch_loss = np.mean(epoch_loss)
        total_correct_l = (total_correct_l / total_active_elements_l * 100.0
                           if total_active_elements_l else 0.0)
        self._logger.info("Train: expid={}, Epoch={}, avg_loss={:.4f}, loc_acc={:.2f}%".format(
            self.exp_id, epoch_idx, epoch_loss, total_correct_l))
        self._writer.add_scalar('Train loss', epoch_loss, epoch_idx)
        self._writer.add_scalar('Train loc acc', total_correct_l, epoch_idx)
        return epoch_loss, total_correct_l

    def _valid_epoch(self, eval_dataloader, epoch_idx, mode='Eval', compute_recall=False):
        """compute_recall=True additionally returns Recall@1_traj2text computed
        from embeddings collected during this SAME pass over eval_dataloader,
        instead of a second independent pass (see _train_recall_select: doing
        two back-to-back enumerate(eval_dataloader) loops here, each forking
        num_workers DataLoader workers with persistent_workers unset, hung
        both local_unordered runs after Eval/epoch 0 on 2026-10-30 -- a
        tokenizers-fork-style deadlock from the back-to-back fork/teardown,
        not from either loop's own logic). Only mode='Eval' passes
        compute_recall=True; mode='Test' keeps its own separate accounting.
        """
        if self.use_candidate:
            return self._valid_candidate_epoch(eval_dataloader, epoch_idx, mode, compute_recall)
        self.model = self.model.eval()
        if mode == 'Test':
            self.evaluator.clear()

        epoch_loss = []
        total_correct_l = 0
        total_active_elements_l = 0
        all_traj_embs = []
        all_text_embs = []
        all_road_sets = []
        all_texts = []
        all_cities = []
        all_num_segments = []
        all_durations = []

        recall_traj, recall_text = [], []
        recall_traj_tok, recall_traj_tok_mask = [], []
        recall_text_tok, recall_text_tok_mask = [], []
        use_local = getattr(self.model, 'use_local_unordered', False)

        # Fixed-subset MaxSim retrieval headline (see __init__'s
        # maxsim_test_subset_size comment): row indices are drawn with a
        # FIXED seed independent of --seed, so every Test pass over the
        # same split picks the identical rows regardless of which run
        # (M0 or local_unordered) is being scored.
        #
        # compute_recall (Eval mode, added 2026-10-30) reuses this SAME
        # fixed-subset mechanism for the SAME reason: MaxSim's O(T*L) cost
        # over a full ~1.4e5-row eval split, run on CPU every single epoch,
        # is computationally infeasible (this is what actually hung both
        # local_unordered runs after the back-to-back-fork deadlock was
        # fixed -- Eval's own loss/acc loop completed and logged, but the
        # Recall@1 computation on the full eval set never returned in any
        # reasonable time). recall_subset_ids is independent of Test's
        # subset_ids (different split, same sampling scheme) but uses the
        # same fixed seed, so every epoch's Recall@1 is computed on the
        # identical eval-set rows -- the Recall@1 curve across epochs is
        # then comparable, not re-sampled noise each time.
        subset_ids = None
        subset_traj, subset_text = [], []
        subset_traj_tok, subset_traj_tok_mask = [], []
        subset_text_tok, subset_text_tok_mask = [], []
        recall_subset_ids = None
        if mode == 'Test' or compute_recall:
            n_rows = len(eval_dataloader.dataset)
            if self.smoke_batches:
                # A --smoke_batches run only ever visits the first
                # smoke_batches * batch_size rows of eval_dataloader (see
                # the `if self.smoke_batches and i >= self.smoke_batches:
                # break` below) -- sampling subset_ids from the FULL
                # n_rows range would then almost certainly draw rows the
                # loop never reaches, leaving the subset permanently
                # empty. Restrict the sampling range to what the loop can
                # actually visit so smoke tests exercise this code path;
                # real (non-smoke) runs are unaffected since smoke_batches
                # is 0 and n_rows is unchanged.
                n_rows = min(n_rows, self.smoke_batches * eval_dataloader.batch_size)
            n_sub = min(self.maxsim_test_subset_size, n_rows)
            rng = np.random.RandomState(self.maxsim_test_subset_seed)
            sampled = set(int(x) for x in rng.choice(
                n_rows, size=n_sub, replace=False))
            if mode == 'Test':
                subset_ids = sampled
            if compute_recall:
                recall_subset_ids = sampled

        with torch.no_grad():
            for i, batch in tqdm(enumerate(eval_dataloader),
                                  desc="{} epoch={}".format(mode, epoch_idx),
                                  total=len(eval_dataloader)):
                if self.smoke_batches and i >= self.smoke_batches:
                    self._logger.info(
                        '[smoke] stopping %s after %d batches',
                        mode, self.smoke_batches)
                    break
                contra_view1, contra_view2, padding_masks1, padding_masks2, \
                    batch_temporal_mat1, batch_temporal_mat2, \
                    X, targets, target_masks, padding_masks, batch_temporal_mat, \
                    texts, row_inds = batch[:13]

                contra_view1 = contra_view1.to(self.device)
                contra_view2 = contra_view2.to(self.device)
                padding_masks1 = padding_masks1.to(self.device)
                padding_masks2 = padding_masks2.to(self.device)
                batch_temporal_mat1 = batch_temporal_mat1.to(self.device)
                batch_temporal_mat2 = batch_temporal_mat2.to(self.device)
                X = X.to(self.device)
                targets = targets.to(self.device)
                target_masks = target_masks.to(self.device)
                padding_masks = padding_masks.to(self.device)
                batch_temporal_mat = batch_temporal_mat.to(self.device)

                z_traj1, z_traj2, z_text, predictions_l, logit_scale, aux = self.model(
                    contra_view1=contra_view1, contra_view2=contra_view2,
                    argument_methods1=self.data_argument1,
                    argument_methods2=self.data_argument2,
                    masked_input=X, padding_masks=padding_masks,
                    batch_temporal_mat=batch_temporal_mat,
                    texts=texts,
                    padding_masks1=padding_masks1,
                    batch_temporal_mat1=batch_temporal_mat1,
                    padding_masks2=padding_masks2,
                    batch_temporal_mat2=batch_temporal_mat2,
                    graph_dict=self.graph_dict,
                    city=getattr(self, '_current_city', None),
                    compute_mlm=(self.compute_mlm and mode != 'Test'),
                    candidate_input=batch[13] if self.config.get('local_alignment_clean_global', False) else None,
                )

                mean_loss_con = self._contrastive_loss(z_traj1, z_traj2, self.contra_loss_type)
                if predictions_l is not None:
                    targets_l, target_masks_l = targets[..., 0], target_masks[..., 0]
                    mean_loss_l, _, num_active_l = self._cal_loss(
                        predictions_l, targets_l, target_masks_l)
                    mean_loss = self.mlm_ratio * mean_loss_l + self.contra_ratio * mean_loss_con
                    total_correct_l += self._cal_acc(
                        predictions_l, targets_l, target_masks_l)
                    total_active_elements_l += num_active_l.item()
                else:
                    # Test-mode retrieval does not need MLM; the model skipped the
                    # MLM head to avoid SF-sized softmax OOM, so predictions_l is None.
                    mean_loss = self.contra_ratio * mean_loss_con

                if z_text is not None:
                    z_avg = (z_traj1 + z_traj2) / 2.0
                    cross_loss = cross_modal_contrastive_loss(
                        z_avg, z_text, logit_scale=logit_scale)
                    mean_loss = mean_loss + self.cross_ratio * cross_loss
                    if mode == 'Test':
                        all_traj_embs.append(z_avg.cpu())
                        all_text_embs.append(z_text.cpu())
                    if compute_recall:
                        local_tokens = aux.get('local_tokens') if (
                            use_local and aux) else None
                        if use_local and local_tokens is None:
                            raise RuntimeError(
                                "alignment_mode='local_unordered' but the "
                                "model's forward() did not populate "
                                "aux['local_tokens'] for an eval batch "
                                "with z_text is not None.")
                        for b, ridx in enumerate(row_inds):
                            if int(ridx) not in recall_subset_ids:
                                continue
                            recall_traj.append(z_avg[b:b + 1].cpu())
                            recall_text.append(z_text[b:b + 1].cpu())
                            if local_tokens is not None:
                                recall_traj_tok.append(
                                    local_tokens['traj_tok'][b:b + 1].cpu())
                                recall_traj_tok_mask.append(
                                    local_tokens['traj_tok_mask'][b:b + 1].cpu())
                                recall_text_tok.append(
                                    local_tokens['text_tok'][b:b + 1].cpu())
                                recall_text_tok_mask.append(
                                    local_tokens['text_tok_mask'][b:b + 1].cpu())

                if mode == 'Test' and z_text is not None:
                    z_avg_np = z_avg.cpu().numpy()
                    self.evaluator.collect({
                        'traj_emb': z_avg_np,
                        'text_emb': z_text.cpu().numpy()
                    })

                    if subset_ids is not None:
                        local_tokens = aux.get('local_tokens') if (
                            self.use_local_unordered and aux) else None
                        for b, ridx in enumerate(row_inds):
                            if int(ridx) not in subset_ids:
                                continue
                            subset_traj.append(z_avg[b:b + 1].cpu())
                            subset_text.append(z_text[b:b + 1].cpu())
                            if local_tokens is not None:
                                subset_traj_tok.append(
                                    local_tokens['traj_tok'][b:b + 1].cpu())
                                subset_traj_tok_mask.append(
                                    local_tokens['traj_tok_mask'][b:b + 1].cpu())
                                subset_text_tok.append(
                                    local_tokens['text_tok'][b:b + 1].cpu())
                                subset_text_tok_mask.append(
                                    local_tokens['text_tok_mask'][b:b + 1].cpu())
                    # Keep the ground-truth road-id sets and raw queries so the
                    # semantic evaluator can compute J@K / SR@K / signature
                    # metrics without re-loading the dataset on the server.
                    for b in range(X.shape[0]):
                        valid = padding_masks[b].bool()
                        roads = X[b, valid, 0].long().cpu().tolist()
                        all_road_sets.append(sorted(set(roads)))
                        n_seg = int(valid.sum())
                        all_num_segments.append(n_seg)
                        if n_seg > 0:
                            idxs = torch.nonzero(valid, as_tuple=False).squeeze(1)
                            ts_start = float(X[b, idxs[0], 1])
                            ts_end = float(X[b, idxs[-1], 1])
                            all_durations.append(
                                max(0.0, (ts_end - ts_start) / 60.0))
                        else:
                            all_durations.append(0.0)
                    all_texts.extend(texts)
                    all_cities.extend(
                        [getattr(self, '_current_city', None)] * X.shape[0])

                epoch_loss.append(mean_loss.item())

        epoch_loss = np.mean(epoch_loss)
        if total_active_elements_l > 0:
            total_correct_l = total_correct_l / total_active_elements_l * 100.0
        else:
            total_correct_l = 0.0
        self._logger.info("{}: expid={}, Epoch={}, avg_loss={:.4f}, loc_acc={:.2f}%".format(
            mode, self.exp_id, epoch_idx, epoch_loss, total_correct_l))
        self._writer.add_scalar('{} loss'.format(mode), epoch_loss, epoch_idx)
        self._writer.add_scalar('{} loc acc'.format(mode), total_correct_l, epoch_idx)

        if mode == 'Test':
            self.evaluator.save_result(self.evaluate_res_dir)
            if len(all_traj_embs) > 0:
                self._save_embeddings(
                    all_traj_embs, all_text_embs,
                    all_road_sets, all_texts, all_cities,
                    all_num_segments, all_durations)
            if subset_ids is not None:
                self._save_subset_recall(subset_traj, subset_text,
                                          subset_traj_tok, subset_traj_tok_mask,
                                          subset_text_tok, subset_text_tok_mask)

        if not compute_recall:
            return epoch_loss, total_correct_l

        recall1 = self._recall1_from_collected(
            recall_traj, recall_text, use_local,
            recall_traj_tok, recall_traj_tok_mask,
            recall_text_tok, recall_text_tok_mask)
        return epoch_loss, total_correct_l, recall1

    def _save_subset_recall(self, subset_traj, subset_text,
                             subset_traj_tok, subset_traj_tok_mask,
                             subset_text_tok, subset_text_tok_mask):
        """Fixed-subset Test-set Recall@K (user decision 2026-10-28).

        Computes pooled-vector Recall@K for BOTH alignment_mode values (a
        sanity check that this subset is not biased relative to the
        full-set pooled numbers already in retrieval.json), and -- only
        when alignment_mode='local_unordered' -- MaxSim Recall@K, which is
        local_unordered's real headline number (the full-set retrieval.json
        above is always pooled-vector, which local_unordered's training
        objective never directly optimizes). See __init__'s
        maxsim_test_subset_size comment for why this is a fixed subset
        rather than the full Test split.
        """
        n_sub = len(subset_traj)
        if n_sub < 2:
            self._logger.warning(
                '[_save_subset_recall] only %d rows landed in the fixed '
                'subset (requested %d) -- skipping subset Recall@K.',
                n_sub, self.maxsim_test_subset_size)
            return

        topk = [k for k in self.evaluator.topk if k < n_sub] or [1]

        def _recall_at_k(sim):
            labels = torch.arange(sim.size(0), device=sim.device)
            order = sim.argsort(dim=1, descending=True)
            out = {}
            for k in topk:
                hit = (order[:, :k] == labels.unsqueeze(1)).any(dim=1)
                out[k] = hit.float().mean().item()
            return out

        # Collected on CPU across the eval loop; subset_size is small
        # (default 3000) so moving to GPU for the matmul/argsort here is
        # cheap and avoids running it on CPU (same fix as
        # _recall1_from_collected above).
        traj = F.normalize(torch.cat(subset_traj, dim=0), dim=-1).to(self.device)
        text = F.normalize(torch.cat(subset_text, dim=0), dim=-1).to(self.device)
        pooled_t2x = _recall_at_k(traj @ text.T)
        pooled_x2t = _recall_at_k(text @ traj.T)
        result = {
            'subset_size': n_sub,
            'subset_seed': self.maxsim_test_subset_seed,
            'alignment_mode': self.alignment_mode,
            'pooled_traj2text': {f'Recall@{k}': v for k, v in pooled_t2x.items()},
            'pooled_text2traj': {f'Recall@{k}': v for k, v in pooled_x2t.items()},
        }

        if self.use_local_unordered and len(subset_traj_tok) == n_sub:
            traj_tok, traj_tok_mask = self._pad_cat_tokens(
                subset_traj_tok, subset_traj_tok_mask)
            text_tok, text_tok_mask = self._pad_cat_tokens(
                subset_text_tok, subset_text_tok_mask)
            traj_tok = traj_tok.to(self.device)
            traj_tok_mask = traj_tok_mask.to(self.device)
            text_tok = text_tok.to(self.device)
            text_tok_mask = text_tok_mask.to(self.device)
            valid = text_tok_mask.any(dim=1)
            if not valid.all():
                n_dropped = int((~valid).sum())
                self._logger.info(
                    '[_save_subset_recall] dropping %d / %d subset rows '
                    'with missing text (empty text_tok_mask) from MaxSim '
                    'subset scoring', n_dropped, valid.numel())
            if valid.sum() >= 2:
                traj_tok, traj_tok_mask = traj_tok[valid], traj_tok_mask[valid]
                text_tok, text_tok_mask = text_tok[valid], text_tok_mask[valid]
                sim = text_to_traj_maxsim_matrix(
                    traj_tok, traj_tok_mask, text_tok, text_tok_mask)
                maxsim_t2x = _recall_at_k(sim)
                maxsim_x2t = _recall_at_k(sim.T)
                result['maxsim_traj2text'] = {
                    f'Recall@{k}': v for k, v in maxsim_t2x.items()}
                result['maxsim_text2traj'] = {
                    f'Recall@{k}': v for k, v in maxsim_x2t.items()}
                result['maxsim_subset_size'] = int(valid.sum())

        os.makedirs(self.evaluate_res_dir, exist_ok=True)
        out_path = os.path.join(
            self.evaluate_res_dir,
            '{}_{}_subset_retrieval.json'.format(
                self.config['model'], self.config['dataset']))
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        self._logger.info(
            '[_save_subset_recall] alignment_mode=%s subset_size=%d -> %s',
            self.alignment_mode, n_sub, out_path)
        self._logger.info('[_save_subset_recall] %s', json.dumps(result))

    def _save_embeddings(self, traj_embs, text_embs,
                         road_sets=None, texts=None, cities=None,
                         num_segments=None, durations=None):
        """Save trajectory and text embeddings for retrieval evaluation."""
        import os
        traj_all = torch.cat(traj_embs, dim=0).numpy()
        text_all = torch.cat(text_embs, dim=0).numpy()
        save_dir = self.evaluate_res_dir
        os.makedirs(save_dir, exist_ok=True)
        import numpy as np
        import json
        np.save(os.path.join(save_dir, 'traj_embeddings.npy'), traj_all)
        np.save(os.path.join(save_dir, 'text_embeddings.npy'), text_all)
        if road_sets is not None and texts is not None:
            meta = {
                'roads': road_sets,
                'texts': texts,
                'city': cities if cities is not None else [],
                'num_segments': num_segments if num_segments is not None else [],
                'duration_min': durations if durations is not None else [],
            }
            with open(os.path.join(save_dir, 'retrieval_meta.json'), 'w',
                      encoding='utf-8') as f:
                json.dump(meta, f)
            self._logger.info(
                f'Saved retrieval meta to {save_dir}/retrieval_meta.json')
        self._logger.info(f"Saved embeddings to {save_dir}")
