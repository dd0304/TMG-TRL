"""Group-aware batch sampler for one-to-many contrastive training.

Sorts indices by semantic signature so each batch concentrates samples from
the same signature group, giving multi-positive loss a meaningful positive set
instead of mostly singleton batches.
"""

import math
import random
from collections import defaultdict

from torch.utils.data import Sampler


class GroupAwareBatchSampler(Sampler):
    def __init__(self, sig_keys, batch_size, shuffle=True, drop_last=False,
                 seed=0, max_group_samples=None):
        groups = defaultdict(list)
        for i, s in enumerate(sig_keys):
            groups[s].append(i)
        self.group_sizes = [len(g) for g in groups.values()]
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.max_group_samples = max_group_samples or max(1, batch_size // 8)
        self._rng = random.Random(seed)
        self._groups = list(groups.values())

    def __iter__(self):
        groups = list(self._groups)
        if self.shuffle:
            self._rng.shuffle(groups)
        # Split each group into bounded chunks so a batch mixes several
        # groups instead of containing a single signature (which collapses).
        chunks = []
        for g in groups:
            gg = list(g)
            if self.shuffle:
                self._rng.shuffle(gg)
            for s in range(0, len(gg), self.max_group_samples):
                chunks.append(gg[s:s + self.max_group_samples])
        if self.shuffle:
            self._rng.shuffle(chunks)
        flat = [i for c in chunks for i in c]
        for start in range(0, len(flat), self.batch_size):
            batch = flat[start:start + self.batch_size]
            if self.drop_last and len(batch) < self.batch_size:
                break
            yield batch

    def __len__(self):
        n = sum(len(g) for g in self._groups)
        if self.drop_last:
            return n // self.batch_size
        return math.ceil(n / self.batch_size)
