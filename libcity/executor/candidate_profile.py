"""Opt-in synchronized wall timing; never enable for throughput reporting."""
import time
from collections import defaultdict
import torch


class CandidateProfile:
    def __init__(self, device, warmup=5):
        self.device = device
        self.warmup = warmup
        self.index = -1
        self.samples = defaultdict(list)
        self.last = self.now()

    def now(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def mark(self, name):
        current = self.now()
        if self.index >= self.warmup:
            self.samples[name].append(current - self.last)
        self.last = current

    def report(self):
        means = {k: sum(v) / len(v) for k, v in self.samples.items() if v}
        total = sum(means.values())
        return {'warmup_batches': self.warmup,
                'measured_batches': len(self.samples.get('forward', [])),
                'synchronized_seconds_per_step': total,
                'mean_seconds': means,
                'percent': {k: 100*v/total for k, v in means.items()} if total else {},
                'note': 'Synchronization adds overhead; forward/backward include FP32 structural work. Not a BF16 speed measurement.'}


class CandidateThroughput:
    """Whole-window throughput; synchronize only at the two boundaries."""
    def __init__(self, device, warmup=10):
        self.device, self.warmup = device, warmup
        self.seen = self.batches = self.rows = 0
        self.started = None

    def now(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def step_end(self, rows):
        self.seen += 1
        if self.seen == self.warmup:
            self.started = self.now()
        elif self.seen > self.warmup:
            self.batches += 1
            self.rows += rows

    def report(self):
        if not self.batches:
            return {'warmup_batches': self.warmup, 'measured_batches': 0}
        elapsed = self.now()-self.started
        return {'warmup_batches': self.warmup, 'measured_batches': self.batches,
                'measured_rows': self.rows, 'seconds': elapsed,
                'seconds_per_step': elapsed/self.batches, 'rows_per_second': self.rows/elapsed,
                'scope': 'Train window including data wait/logging; excludes startup, warmup, eval, checkpoint I/O. Boundary synchronization only.'}
