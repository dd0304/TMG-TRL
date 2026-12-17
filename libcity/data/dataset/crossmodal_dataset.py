import os
import random
import math
import torch
import pandas as pd
from logging import getLogger
from libcity.data.dataset.bertlm_contrastive_split_dataset import (
    ContrastiveSplitLMDataset, TrajectoryProcessingDatasetSplitLM,
    collate_unsuperv_contrastive_split_lm
)


def _parse_numeric_payload(numeric):
    vals = []
    for x in numeric.split(','):
        try:
            vals.append(float(x))
        except Exception:
            vals.append(0.0)
    if len(vals) < 12:
        vals = vals + [0.0] * (12 - len(vals))
    return vals[:12]


def _verbalize_numeric_payload(numeric):
    """Convert the 12D numeric vector into an approximate natural-language clause.

    This is used by the `verbalized_full` diagnostic condition: the returned text
    contains no '\t', so TextEncoder._split_payload treats it as a pure sentence
    and zeros the numeric branch.
    """
    f = _parse_numeric_payload(numeric)

    hour = (math.degrees(math.atan2(f[0], f[1])) / 15.0) % 24.0
    bearing = math.degrees(math.atan2(f[6], f[7])) % 360.0
    path_km = max(0.0, f[8] * 30.0)
    straightness = max(0.0, min(1.0, f[9]))
    turn_magnitude = max(0.0, min(1.0, f[10]))
    speed_kmh = max(0.0, f[11] * 80.0)

    dirs = ["north", "northeast", "east", "southeast",
            "south", "southwest", "west", "northwest"]
    direction = dirs[int((bearing + 22.5) % 360 // 45)]

    parts = [f"heading {direction}"]
    if path_km >= 0.05:
        parts.append(f"covering about {path_km:.1f} kilometers")
    if speed_kmh >= 1.0:
        parts.append(f"moving at about {speed_kmh:.0f} kilometers per hour")

    if straightness >= 0.70:
        straight_phrase = "a mostly straight route"
    elif straightness >= 0.35:
        straight_phrase = "a moderately winding route"
    else:
        straight_phrase = "a quite winding route"
    parts.append(straight_phrase)

    if turn_magnitude >= 0.45:
        turn_phrase = "with many turns"
    elif turn_magnitude >= 0.20:
        turn_phrase = "with several turns"
    else:
        turn_phrase = "with few turns"
    parts.append(turn_phrase)

    return ", ".join(parts)


class CrossModalDataset(ContrastiveSplitLMDataset):
    """
    Cross-modal dataset that extends ContrastiveSplitLMDataset with text descriptions.
    Loads pre-generated text files (created by libcity/data/text_generator.py).
    """

    def __init__(self, config):
        super().__init__(config)
        self.collate_fn = collate_crossmodal
        # 改造 B: choose which pre-generated text corpus to align against.
        # 'structure' -> {ds}_{split}_text.csv (bare highway-class endpoints),
        # 'wk' -> {ds}_{split}_text_wk.csv (world-knowledge endpoint descriptions).
        self.text_variant = str(config.get('text_variant', 'structure')).lower()
        self.local_alignment_enabled = bool(config.get('local_alignment_enabled', False))
        self.candidate_enabled = config.get('alignment_mode', 'global') == 'candidate_full'
        self.evidence_enabled = (config.get('alignment_mode', 'global') == 'candidate_full'
                                 or self.local_alignment_enabled)
        if self.evidence_enabled and not self.add_cls:
            raise ValueError('candidate_full requires the existing CLS trajectory convention')

        # STEP6A: strict zero-shot protocol enforcement.
        # Guard only fires when config['train']=True (set by ConfigParser/
        # run_model's `train` arg) -- i.e. only blocks TRAINING runs where
        # dataset==target_city. Pure-evaluation runs (train=False, the mode
        # eval_cross_city.py / STEP6C pilots use to score the SF test split
        # with a BJ+Porto-trained checkpoint) must NOT be blocked here: V2
        # protocol requires SF test to be evaluable, only SF train/eval are
        # forbidden from training/model-selection.
        self.strict_zero_shot = config.get('strict_zero_shot', False)
        self.target_city = config.get('target_city', None)
        self.text_condition = str(config.get('text_condition', 'full')).lower()
        self.multi_positive = bool(config.get('multi_positive', False))
        # M0 (single-positive) vs A/B/C/D controlled comparison: M0 needs the
        # SAME batch construction/sample order as A to isolate the effect of
        # the positive-relation/reweight change, but must still use the
        # single-positive loss. Defaults to multi_positive so existing A/B/C/D
        # behavior is unchanged; set explicitly via --group_aware_sampler for
        # an M0 run that keeps multi_positive=False.
        self.group_aware_sampler = bool(
            config.get('group_aware_sampler', self.multi_positive))
        self.seed = int(config.get('seed', 0))
        self.is_training_run = config.get('train', True)

        if self.strict_zero_shot and self.target_city and self.is_training_run:
            dataset_lower = self.dataset.lower()
            target_lower = self.target_city.lower()
            if dataset_lower == target_lower:
                raise RuntimeError(
                    f"[STRICT ZERO-SHOT VIOLATION] Target city '{self.target_city}' "
                    f"detected in a TRAINING run (dataset='{self.dataset}', "
                    f"config['train']=True). Strict protocol: target city data "
                    f"may only be loaded during evaluation (train=False), never "
                    f"for training/fine-tuning/MLM/checkpoint selection. This "
                    f"guard does not block evaluation runs -- if you intended "
                    f"to evaluate on SF test, pass train=False (e.g. via "
                    f"eval_cross_city.py) rather than run_crossmodal.py."
                )

    def _gen_dataset(self):
        train_dataset, eval_dataset, test_dataset = super()._gen_dataset()

        train_dataset = self._wrap_with_text(train_dataset, 'train')
        eval_dataset = self._wrap_with_text(eval_dataset, 'eval')
        if test_dataset is not None:
            test_dataset = self._wrap_with_text(test_dataset, 'test')

        return train_dataset, eval_dataset, test_dataset

    def _gen_dataloader(self, train_dataset, eval_dataset, test_dataset):
        """Use a group-aware sampler for the train loader when multi-positive
        is enabled (or group_aware_sampler is explicitly forced, e.g. for an
        M0 batch-matched control), so batches contain shared semantic
        signatures."""
        if not self.group_aware_sampler:
            if self.local_alignment_enabled:
                from torch.utils.data import DataLoader
                train_generator = torch.Generator()
                train_generator.manual_seed(self.seed)
                train_dataloader = DataLoader(
                    train_dataset, batch_size=self.batch_size, num_workers=self.num_workers,
                    shuffle=True, generator=train_generator,
                    collate_fn=lambda x: self.collate_fn(
                        x, max_len=self.seq_len, vocab=self.vocab, add_cls=self.add_cls))
                eval_dataloader = DataLoader(
                    eval_dataset, batch_size=self.batch_size, num_workers=self.num_workers,
                    shuffle=False, collate_fn=lambda x: self.collate_fn(
                        x, max_len=self.seq_len, vocab=self.vocab, add_cls=self.add_cls))
                return train_dataloader, eval_dataloader, None
            if self.candidate_enabled:
                from torch.utils.data import DataLoader
                return tuple(DataLoader(ds, batch_size=self.batch_size,
                                        num_workers=self.num_workers, shuffle=(i == 0),
                                        collate_fn=lambda x: self.collate_fn(
                                            x, max_len=self.seq_len, vocab=self.vocab, add_cls=self.add_cls))
                             if ds is not None else None
                             for i, ds in enumerate((train_dataset, eval_dataset, test_dataset)))
            return super()._gen_dataloader(
                train_dataset, eval_dataset, test_dataset)

        from torch.utils.data import DataLoader
        from libcity.data.group_aware_sampler import GroupAwareBatchSampler

        train_sampler = GroupAwareBatchSampler(
            train_dataset.sig_keys, self.batch_size, shuffle=True,
            drop_last=False, seed=self.seed)
        train_dataloader = DataLoader(
            train_dataset, batch_sampler=train_sampler,
            num_workers=self.num_workers,
            collate_fn=lambda x: self.collate_fn(
                x, max_len=self.seq_len, vocab=self.vocab, add_cls=self.add_cls))
        eval_dataloader = DataLoader(
            eval_dataset, batch_size=self.batch_size,
            num_workers=self.num_workers, shuffle=not self.candidate_enabled,
            collate_fn=lambda x: self.collate_fn(
                x, max_len=self.seq_len, vocab=self.vocab, add_cls=self.add_cls))
        test_dataloader = DataLoader(
            test_dataset, batch_size=self.batch_size,
            num_workers=self.num_workers, shuffle=False,
            collate_fn=lambda x: self.collate_fn(
                x, max_len=self.seq_len, vocab=self.vocab, add_cls=self.add_cls)) if test_dataset is not None else None
        return train_dataloader, eval_dataloader, test_dataloader

    def _wrap_with_text(self, base_dataset, split):
        dataset_lower = self.dataset.lower()
        # 改造 B: '_text_wk' for world-knowledge, '_text_clean' for the
        # leakage-controlled clean semantic corpus, '_text' otherwise.
        if self.text_variant == 'wk':
            suffix = '_text_wk'
        elif self.text_variant in ('clean_semantic', 'clean'):
            suffix = '_text_clean'
        else:
            suffix = '_text'
        if dataset_lower == 'porto':
            text_path = 'raw_data/porto/porto_{}{}.csv'.format(split, suffix)
        elif dataset_lower == 'bj':
            text_path = 'raw_data/bj/bj_{}{}.csv'.format(split, suffix)
        else:
            text_path = 'raw_data/{}/{}_{}{}.csv'.format(
                self.dataset, self.dataset, split, suffix)
        texts = []
        if os.path.exists(text_path):
            text_df = pd.read_csv(text_path, encoding='utf-8')
            raw_texts = text_df['text'].fillna('').tolist()
            self._logger.info(f'Loaded {len(raw_texts)} text descriptions from {text_path}')

            # STEP6A: text_condition switching (semantic/numeric/full)
            texts = self._apply_text_condition(raw_texts)
        else:
            self._logger.warning(
                f'Text file not found: {text_path}. '
                f'Run libcity/data/text_generator.py to generate it. '
                f'Using empty strings as fallback.'
            )
            texts = [''] * len(base_dataset)

        if self.candidate_enabled and len(texts) != len(base_dataset):
            raise ValueError('candidate_full requires exact text/path row correspondence; no padding/truncation')
        if self.candidate_enabled and not os.path.exists(text_path):
            raise FileNotFoundError(text_path)
        if len(texts) < len(base_dataset):
            texts = texts + [''] * (len(base_dataset) - len(texts))
        elif len(texts) > len(base_dataset):
            texts = texts[:len(base_dataset)]

        base_dataset.texts = texts
        base_dataset.__class__ = CrossModalSubDataset
        base_dataset._shuffle_clean = (self.text_condition == 'shuffled_clean')
        base_dataset._shuffle_step = 0
        base_dataset.candidate_enabled = self.candidate_enabled
        base_dataset.evidence_enabled = self.evidence_enabled
        if self.candidate_enabled:
            if self.text_condition != 'semantic_only':
                raise ValueError('candidate_full road projection requires semantic_only text')
            from libcity.data.road_order_relation import load_road_meta
            from libcity.data.candidate_schema import verify_encoded_paths
            raw = pd.read_csv(base_dataset.data_path, sep=';')
            if not len(raw) == len(base_dataset.traj_list) == len(base_dataset.traj_list1) == len(base_dataset.traj_list2):
                raise ValueError('candidate requires equal raw/clean/augmented row counts; legacy min-length fallback is not allowed')
            if 'traj_id' in text_df and 'traj_id' in raw:
                from libcity.data.candidate_schema import canonical_trajectory_id
                if raw['traj_id'].map(canonical_trajectory_id).tolist() != text_df['traj_id'].map(canonical_trajectory_id).tolist():
                    raise ValueError('candidate text/trajectory ID order mismatch')
            base_dataset.candidate_complete_by_row = verify_encoded_paths(
                raw['path'].tolist(), raw['tlist'].tolist(), base_dataset.traj_list, self.vocab, self.add_cls)
            road_meta = load_road_meta(dataset_lower)
            class_by_index = {}
            prefix = getattr(self.vocab, 'city_prefix', None)
            for gid, cls in road_meta.items():
                key = f'{prefix}_{gid}' if prefix is not None else gid
                if key in self.vocab.loc2index:
                    class_by_index[self.vocab.loc2index[key]] = cls
            base_dataset.candidate_class_by_index = class_by_index
            if not class_by_index:
                raise ValueError('candidate road metadata has no mapping to current vocabulary')
            self._logger.info('[candidate] road_projection_v1 split=%s rows=%d mapped_roads=%d; '
                              'facts use visible clean path; labels never enter neural scoring',
                              split, len(texts), len(class_by_index))
        from libcity.data.semantic_signature import parse_semantic_signature
        base_dataset.sig_keys = [parse_semantic_signature(t) for t in texts]
        return base_dataset

    def _apply_text_condition(self, raw_texts):
        """STEP6A: extract semantic/numeric/full from raw text files.

        Raw format: "<semantic description>\t<12D numeric features>"

        text_condition modes:
        - 'full': keep both (default, backward compatible)
        - 'semantic_only': only semantic description (pure world-knowledge)
        - 'numeric_only': only 12D numeric features (pure trajectory fingerprint)
        - 'structure': semantic part from *_text.csv (not *_text_wk.csv)

        This ensures all 4 conditions use identical trajectory splits.
        """
        # NOTE: TextEncoder._split_payload (BERT.py) routes payloads by
        # presence of '\t': "sentence\tf1,f2,..." -> sentence to frozen SBERT,
        # numerics to the trainable MLP; a bare string with NO '\t' is treated
        # entirely as a sentence (even if it looks like "-0.25,0.96,..."),
        # which would silently feed numeric_only's digits through SBERT instead
        # of the numeric channel. So numeric_only must emit "\t<numerics>"
        # (empty sentence -> zero semantic vector, per TextEncoder's own
        # missing-text handling) and semantic_only/structure must emit a bare
        # sentence with NO trailing '\t' (so _split_payload's `if not sep or
        # not feat_str` branch correctly zeros the numeric channel instead of
        # parsing an empty numeric string).
        processed = []
        for raw in raw_texts:
            if '\t' in raw:
                semantic, numeric = raw.split('\t', 1)
            else:
                semantic, numeric = raw, ''
            semantic, numeric = semantic.strip(), numeric.strip()

            if self.text_condition == 'semantic_only':
                processed.append(semantic)
            elif self.text_condition == 'numeric_only':
                processed.append('\t' + numeric)
            elif self.text_condition == 'shuffled_wk':
                # Diagnostic condition: keep the numeric payload aligned with the
                # trajectory, but randomly permute the semantic sentence across the
                # current split. This isolates whether the language content itself
                # carries correspondence information beyond the 12D numeric channel.
                # Deterministic within a split so repeated eval runs are comparable.
                pass
            elif self.text_condition == 'shuffled_clean':
                # Train-clean control: keep the bare clean semantic sentence but
                # permute it across the split, so training sees trajectory-text
                # pairs with no true correspondence.
                processed.append(semantic)
            elif self.text_condition == 'verbalized_full':
                # Pure-language version of `full`: keep the existing semantic
                # sentence, then verbalize the 12D numeric payload as an extra
                # natural-language clause. No '\t' is emitted, so the trainable
                # numeric branch receives zeros and the query is text-only.
                verbalized = _verbalize_numeric_payload(numeric)
                processed.append(f'{semantic} {verbalized}.')
            elif self.text_condition == 'structure':
                # For structure mode, semantic part is the structure template
                # (user should set text_variant='structure' to load *_text.csv,
                # but if they accidentally set text_variant='wk', at least strip numeric)
                processed.append(semantic)
            elif self.text_condition == 'full':
                processed.append(raw)
            else:
                raise ValueError(
                    f'Unknown text_condition: {self.text_condition}')

        if self.text_condition == 'shuffled_wk':
            semantic_parts, numeric_parts = [], []
            for raw in raw_texts:
                if '\t' in raw:
                    semantic, numeric = raw.split('\t', 1)
                else:
                    semantic, numeric = raw, ''
                semantic_parts.append(semantic.strip())
                numeric_parts.append(numeric.strip())
            rng = random.Random(42)
            shuffled_semantic = semantic_parts[:]
            rng.shuffle(shuffled_semantic)
            processed = [
                (f'{sem}\t{num}' if num else sem)
                for sem, num in zip(shuffled_semantic, numeric_parts)
            ]
        self._logger.info(f'Applied text_condition={self.text_condition}')
        return processed


class CrossModalSubDataset(TrajectoryProcessingDatasetSplitLM):
    """Wraps TrajectoryProcessingDatasetSplitLM to include text."""

    def __getitem__(self, ind):
        base_items = super().__getitem__(ind)
        if getattr(self, '_shuffle_clean', False) and hasattr(self, 'texts') and self.texts:
            n = len(self.texts)
            self._shuffle_step = getattr(self, '_shuffle_step', 0) + 1
            j = (ind + self._shuffle_step * 2654435761) % n
            text = self.texts[j]
        else:
            text = self.texts[ind] if hasattr(self, 'texts') and ind < len(self.texts) else ''
        # Row index into the split's original CSV, appended (not inserted) so
        # existing unpacking of base_items + (text,) elsewhere keeps working.
        # Needed by positive_relation_mode='verified_road_order' (A/B/C/D plan)
        # to look up the offline road-order relation cache by row index.
        if getattr(self, 'evidence_enabled', False):
            facts = None
            if getattr(self, 'candidate_enabled', False):
                from libcity.data.candidate_schema import path_facts
                visible = base_items[0][:self.seq_len]
                offset = int(self.add_cls)
                facts = path_facts(visible[offset:, 0].tolist(), self.candidate_class_by_index,
                                   complete=(len(base_items[0]) <= self.seq_len
                                             and self.candidate_complete_by_row[ind]))
            return base_items + (text, ind, facts)
        return base_items + (text, ind)


def collate_crossmodal(data, max_len=None, vocab=None, add_cls=True):
    """
    Collate function for cross-modal batches.
    Returns all trajectory data plus a list of text strings plus a list of
    the original per-row CSV indices (see CrossModalSubDataset.__getitem__).
    """
    candidate = len(data[0]) == 12
    if candidate:
        facts = [row[-1] for row in data]
        data = [row[:-1] for row in data]
    *traj_data, texts, inds = zip(*data)
    traj_batch = collate_unsuperv_contrastive_split_lm(
        list(zip(*traj_data)), max_len=max_len, vocab=vocab, add_cls=add_cls)
    result = traj_batch + (list(texts), list(inds))
    if candidate:
        # Preserve the unmasked, unaugmented view for ordered evidence.
        # Do not reconstruct it from MLM targets (partial) or trim/shift views.
        shape = traj_batch[6].shape
        clean = torch.zeros(shape, dtype=torch.long)
        temporal = torch.zeros_like(traj_batch[10])
        for i, row in enumerate(data):
            end = min(len(row[0]), shape[1])
            clean[i, :end] = row[0][:end]
            temporal[i, :end, :end] = row[2][:end, :end]
        result += ({'clean': clean, 'mask': traj_batch[9].clone(),
                    'temporal': temporal, 'facts': facts},)
    return result
