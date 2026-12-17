"""CPU-only route alignment and timing-label audit primitives.

No file discovery or model imports. Family generation is complete for the stated
LCS coverage predicate; prefix filtering only removes impossible matches.
"""
from __future__ import annotations

from bisect import bisect_left
from collections import Counter, defaultdict
from functools import lru_cache
import math


def required_overlap(length, percent):
    return (length * percent + 99) // 100


def occurrence_tokens(roads):
    """Represent a multiset as a set; road IDs are nonnegative integers."""
    seen = Counter()
    result = []
    for road in roads:
        result.append(road * 128 + seen[road])
        seen[road] += 1
    return result


def lcs_length(left, right_masks):
    # Bit-parallel dynamic programming; repeated roads retain their positions.
    state = 0
    for road in left:
        x = state | right_masks.get(road, 0)
        state = x & ~(x - ((state << 1) | 1))
    return state.bit_count()


def road_masks(roads):
    masks = {}
    for position, road in enumerate(roads):
        masks[road] = masks.get(road, 0) | (1 << position)
    return masks


def lcs_alignment(a, b):
    """Deterministic maximum monotone alignment, including duplicate roads."""
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, road in enumerate(a, 1):
        previous, current = dp[i - 1], dp[i]
        for j, other in enumerate(b, 1):
            current[j] = (previous[j - 1] + 1 if road == other
                          else max(previous[j], current[j - 1]))
    i, j = len(a), len(b)
    matched = []
    while i and j:
        if a[i - 1] == b[j - 1]:
            matched.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return list(reversed(matched))


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))
        self.size = [1] * size

    def find(self, x):
        while x != self.parent[x]:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def route_edges(routes, percent=80, progress=None, use_native=False):
    """Yield ALL pairs with LCS / max(lengths) >= percent / 100.

    routes must be sorted by length. Multiset overlap upper-bounds LCS.
    Under one global token ordering, overlapping sets of lengths m,n with
    overlap >= max(ceil(p*m), ceil(p*n)) must share a token in their respective
    prefixes of lengths m-ceil(p*m)+1 and n-ceil(p*n)+1. Thus this index has
    no approximate hashes, posting caps, or probabilistic recall loss.
    """
    if not 1 <= percent <= 100:
        raise ValueError("percent must be in [1, 100]")
    if any(len(a) > len(b) for a, b in zip(routes, routes[1:])):
        raise ValueError("routes must be sorted by length")
    frequency = Counter()
    for roads in routes:
        frequency.update(occurrence_tokens(roads))
    lengths = [len(route) for route in routes]
    index = defaultdict(list)
    comparisons = edges = 0
    native = None
    if use_native:
        from local_time_audit_native import NativeLCS
        native = NativeLCS(routes)
        if progress:
            progress({"phase": "native_cpu_lcs_index_ready", "routes": len(routes)})

    @lru_cache(maxsize=20000)
    def masks(i):
        return road_masks(routes[i])

    for i, roads in enumerate(routes):
        threshold = required_overlap(len(roads), percent)
        tokens = occurrence_tokens(roads)
        tokens.sort(key=lambda token: (frequency[token], token))
        prefix = tokens[:len(roads) - threshold + 1]
        minimum_index = bisect_left(lengths, threshold)
        candidates = set()
        for token in prefix:
            posting = index[token]
            candidates.update(posting[bisect_left(posting, minimum_index):])
        comparisons += len(candidates)
        candidates_and_lengths = (native.accepted(roads, candidates, threshold)
                                  if native is not None else
                                  ((j, lcs_length(roads, masks(j))) for j in sorted(candidates)))
        for j, matched in candidates_and_lengths:
            if matched >= threshold:
                edges += 1
                yield j, i, matched
        for token in prefix:
            index[token].append(i)
        if progress and (i + 1) % 25000 == 0:
            progress({"phase": "route_families", "routes_done": i + 1,
                      "routes_total": len(routes), "prefix_candidates": comparisons,
                      "accepted_edges": edges})
    if progress:
        progress({"phase": "route_families_complete", "routes_done": len(routes),
                  "prefix_candidates": comparisons, "accepted_edges": edges})


def choose_anchor(a, b, alignment):
    """One label-independent unique central anchor; preserve endpoint control."""
    if a[0] != b[0] or a[-1] != b[-1]:
        return None
    count_a, count_b = Counter(a), Counter(b)
    choices = []
    for k, (i, j) in enumerate(alignment):
        if not (0 < i < len(a) - 1 and 0 < j < len(b) - 1):
            continue
        if count_a[a[i]] != 1 or count_b[b[j]] != 1:
            continue
        ra, rb = i / (len(a) - 1), j / (len(b) - 1)
        if not (0.4 <= ra <= 0.6 and 0.4 <= rb <= 0.6):
            continue
        # Count matched points including the anchor on each side.
        front_cov = min((k + 1) / (i + 1), (k + 1) / (j + 1))
        back_cov = min((len(alignment) - k) / (len(a) - i),
                       (len(alignment) - k) / (len(b) - j))
        if min(front_cov, back_cov) < 0.85:
            continue
        choices.append(((max(abs(ra - 0.5), abs(rb - 0.5)),
                         abs(ra - rb), a[i], i, j), i, j, front_cov, back_cov))
    return min(choices) if choices else None


def error(front, back, target_front, target_back, delta=0):
    return abs(front + delta - target_front) + abs(back - delta - target_back)


def error_extrema(front, back, target_front, target_back, low, high):
    candidates = [low, high]
    for kink in (target_front - front, back - target_back):
        candidates.append(min(high, max(low, kink)))
    values = [error(front, back, target_front, target_back, d) for d in candidates]
    return min(values), max(values)


def trajectory_margin_min(front, back, correct, wrong, low, high):
    candidates = [low, high]
    for first, second in (correct, wrong):
        candidates.extend(min(high, max(low, kink))
                          for kink in (first - front, back - second))
    return min(error(front, back, *wrong, d) - error(front, back, *correct, d)
               for d in candidates)


def timing_margins(a, b, first_seconds, second_seconds):
    """Nominal and midpoint-bracket worst-case margins in all four directions.

    a/b have front_seconds, back_seconds and optional split_left/right_gap.
    Start and end observed timestamps are held fixed. This is a sampling
    sensitivity model, not a calibrated physical-time error guarantee.
    """
    targets = ((first_seconds, second_seconds), (second_seconds, first_seconds))
    rows = (a, b)
    errors = [[error(row["front_seconds"], row["back_seconds"], *t)
               for t in targets] for row in rows]
    nominal = {
        "text_a_margin_seconds": errors[1][0] - errors[0][0],
        "text_b_margin_seconds": errors[0][1] - errors[1][1],
        "trajectory_a_margin_seconds": errors[0][1] - errors[0][0],
        "trajectory_b_margin_seconds": errors[1][0] - errors[1][1],
    }
    extrema = []
    trajectory_robust = []
    for i, row in enumerate(rows):
        low = -row.get("split_left_gap", 0)
        high = row.get("split_right_gap", 0)
        extrema.append([error_extrema(row["front_seconds"], row["back_seconds"],
                                      *t, low, high) for t in targets])
        trajectory_robust.append(trajectory_margin_min(
            row["front_seconds"], row["back_seconds"], targets[i], targets[1 - i], low, high))
    robust = {
        "bracket_text_a_margin_seconds": extrema[1][0][0] - extrema[0][0][1],
        "bracket_text_b_margin_seconds": extrema[0][1][0] - extrema[1][1][1],
        "bracket_trajectory_a_margin_seconds": trajectory_robust[0],
        "bracket_trajectory_b_margin_seconds": trajectory_robust[1],
    }
    return {**nominal, **robust,
            "min_text_margin_seconds": min(nominal["text_a_margin_seconds"], nominal["text_b_margin_seconds"]),
            "min_four_margin_seconds": min(nominal.values()),
            "min_bracket_four_margin_seconds": min(robust.values())}


def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    def q(fraction):
        return values[round((len(values) - 1) * fraction)]
    return {"n": len(values), "min": values[0], "p05": q(0.05),
            "median": q(0.5), "p95": q(0.95), "max": values[-1]}
