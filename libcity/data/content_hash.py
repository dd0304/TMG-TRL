"""Shared content-hashing helper.

Used by scripts/export_fixed_anchor_weights.py (to record what text/sig_ids
content a fixed-coefficient file was built from) and
libcity/executor/crossmodal_executor.py (to verify, at load time, that a
fixed-coefficient file's row order still matches the current dataset) --
a single shared implementation so the two sides can never silently compute
the hash differently.
"""

import hashlib


def sha256_of_strings(strings):
    h = hashlib.sha256()
    for s in strings:
        h.update(s.encode('utf-8'))
        h.update(b'\x00')
    return h.hexdigest()
