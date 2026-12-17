"""Optional exact CPU LCS batch accelerator using the installed Numba runtime.

Two 64-bit words cover all model-eligible sequences (at most 127 positions).
The Python implementation remains the tested reference; no GPU is involved.
"""
import numpy as np
from numba import njit


@njit
def popcount(value):
    value = value - ((value >> np.uint64(1)) & np.uint64(0x5555555555555555))
    value = (value & np.uint64(0x3333333333333333)) + ((value >> np.uint64(2)) & np.uint64(0x3333333333333333))
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((value * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit
def batch_lcs(left, candidates, offsets, road_ids, mask_low, mask_high):
    lengths = np.empty(len(candidates), dtype=np.int64)
    for k in range(len(candidates)):
        j = candidates[k]
        begin, end = offsets[j], offsets[j + 1]
        state_lo, state_hi = np.uint64(0), np.uint64(0)
        for road in left:
            low, high = begin, end
            while low < high:
                middle = (low + high) // 2
                if road_ids[middle] < road:
                    low = middle + 1
                else:
                    high = middle
            if low < end and road_ids[low] == road:
                match_lo, match_hi = mask_low[low], mask_high[low]
            else:
                match_lo, match_hi = np.uint64(0), np.uint64(0)
            xlo, xhi = state_lo | match_lo, state_hi | match_hi
            ylo = (state_lo << np.uint64(1)) | np.uint64(1)
            yhi = (state_hi << np.uint64(1)) | (state_lo >> np.uint64(63))
            borrow = np.uint64(1) if xlo < ylo else np.uint64(0)
            state_lo = xlo & ~(xlo - ylo)
            state_hi = xhi & ~(xhi - yhi - borrow)
        lengths[k] = popcount(state_lo) + popcount(state_hi)
    return lengths


class NativeLCS:
    def __init__(self, routes):
        if any(len(route) > 127 for route in routes):
            raise ValueError("Native LCS supports at most 127 points")
        maximum = sum(len(route) for route in routes)
        self.offsets = np.empty(len(routes) + 1, dtype=np.int64)
        self.roads = np.empty(maximum, dtype=np.int64)
        self.low = np.empty(maximum, dtype=np.uint64)
        self.high = np.empty(maximum, dtype=np.uint64)
        position = 0
        for i, route in enumerate(routes):
            masks = {}
            for j, road in enumerate(route):
                masks[road] = masks.get(road, 0) | (1 << j)
            self.offsets[i] = position
            for road, mask in sorted(masks.items()):
                self.roads[position] = road
                self.low[position] = mask & ((1 << 64) - 1)
                self.high[position] = mask >> 64
                position += 1
        self.offsets[-1] = position

    def accepted(self, route, candidates, threshold):
        indices = np.asarray(sorted(candidates), dtype=np.int64)
        lengths = batch_lcs(np.asarray(route, dtype=np.int64), indices,
                            self.offsets, self.roads, self.low, self.high)
        keep = lengths >= threshold
        return zip(indices[keep].tolist(), lengths[keep].tolist())
