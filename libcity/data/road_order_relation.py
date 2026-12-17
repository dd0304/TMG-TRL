"""Minimal, independently-implemented road-order claim/real-path extraction.

Used to build a verified positive-relation matrix for the C/D training runs
(see 方向调整提案 section 1.2, A/B/C/D design). This module is deliberately
NOT an import of scripts/audit_m2_positive_pairs.py: that script is the
diagnostic tool that discovered and measured the road-order conflict rate,
and keeping this production-facing extraction as a separate minimal
implementation avoids the same code acting as both the judge and the
subject when a relation matrix built from this module is later spot-checked
against the audit script's independent sampling.

Only road order is handled here (per the frozen A/B/C/D design, C's first
round fixes road order only -- not direction, not turn count, not time
phrases).
"""

import ast
import re
from pathlib import Path

import pandas as pd

HIGHWAY_NAMES = {
    0: "motorway", 1: "trunk", 2: "primary", 3: "secondary", 4: "tertiary",
    5: "unclassified", 6: "residential", 7: "motorway_link", 8: "trunk_link",
    9: "primary_link", 10: "secondary_link", 11: "tertiary_link",
    12: "living_street", 13: "road",
}
ROAD_META_GEO = {
    "bj": "raw_data/bj_roadmap_edge_bj_True_1_merge/"
          "bj_roadmap_edge_bj_True_1_merge_withdegree.geo",
    "porto": "raw_data/porto_roadmap_edge_porto_True_1_merge/"
             "porto_roadmap_edge_porto_True_1_merge_withdegree.geo",
    "sf": "raw_data/sf_roadmap_edge_sf_inductive/"
          "sf_roadmap_edge_sf_inductive.geo",
}

# text_generator._CLS_BARE's English display name for each internal class
# key. Kept in sync manually with libcity/data/text_generator.py -- most
# classes display unchanged, 'unclassified' displays as 'minor' and
# 'living_street' displays as 'living-street'.
CLS_BARE_DISPLAY_TO_KEY = {
    "motorway": "motorway", "trunk": "trunk", "primary": "primary",
    "secondary": "secondary", "tertiary": "tertiary",
    "minor": "unclassified", "residential": "residential",
    "living-street": "living_street", "road": "road",
}


def _base_class(name):
    return re.sub(r"_link$", "", name)


def _safe_literal_list(val):
    if not isinstance(val, str):
        return None
    s = val.strip()
    if not s:
        return None
    try:
        parsed = ast.literal_eval(s)
        return parsed if isinstance(parsed, list) else None
    except Exception:
        return None


def load_road_meta(dataset):
    """Return (geo_id -> base road class) for the given dataset's road
    network metadata file."""
    path = Path(ROAD_META_GEO[dataset])
    geo = pd.read_csv(path, usecols=["geo_id", "highway"])
    hw = {}
    for _, row in geo.iterrows():
        gid = int(row["geo_id"])
        try:
            code = int(float(row["highway"]))
        except Exception:
            code = 13
        hw[gid] = _base_class(HIGHWAY_NAMES.get(code, "road"))
    return hw


def real_road_sequence(path_list, hw_map):
    """Full (untruncated) consecutive-dedup base-class sequence along the
    real path, needed to test subsequence membership of a claimed order."""
    seq = []
    for gid in path_list:
        cls = hw_map.get(gid)
        if cls is None:
            continue
        if not seq or seq[-1] != cls:
            seq.append(cls)
    return seq


def parse_order_claim(text):
    """Return the claimed ordered road-class sequence from a clean_semantic
    sentence, or None if the sentence makes no explicit order claim.

    Order claims use the "passing through X then Y then Z roads" phrasing
    (text_generator._assemble_clean_semantic, emitted when
    len(trans_keys) >= 2). The unordered "mostly along X roads" branch makes
    no order claim.
    """
    tl = str(text).lower()
    m = re.search(r"passing through (.+?) roads", tl)
    if not m:
        return None
    display_tokens = [s.strip() for s in m.group(1).split(" then ")]
    return [CLS_BARE_DISPLAY_TO_KEY.get(tok, tok) for tok in display_tokens]


def is_subsequence(claim, real):
    """True if `claim` (a short ordered list of road classes) appears as a
    subsequence of `real` (the full real road-class sequence) -- claim items
    must occur in the same relative order in `real`, but need not be
    adjacent. This is a relative-order check, not an adjacency check: a
    query that only asserts "X then Y" is satisfied even if other classes
    appear between X and Y in the real path.
    """
    it = iter(real)
    return all(x in it for x in claim)


def extract_row_facts(texts, paths_raw, dataset):
    """For each row i, return a dict with:
      - has_order_claim: bool
      - claimed_road_seq: list[str] | None (only when has_order_claim)
      - real_road_seq: list[str] (full untruncated real road-class sequence)

    `texts` and `paths_raw` must be aligned by the same positional row index
    used elsewhere in the pipeline (CrossModalDataset._wrap_with_text's
    `sig_keys`, scripts/audit_m2_positive_pairs.py's `get_real`).
    """
    hw_map = load_road_meta(dataset)
    facts = []
    for text, raw_path in zip(texts, paths_raw):
        claimed = parse_order_claim(text)
        path_list = _safe_literal_list(raw_path) or []
        real_seq = real_road_sequence(path_list, hw_map)
        facts.append({
            "has_order_claim": claimed is not None,
            "claimed_road_seq": claimed,
            "real_road_seq": real_seq,
        })
    return facts


def judge_pair(anchor_fact, positive_fact):
    """Decide whether `positive_fact`'s real road sequence satisfies
    `anchor_fact`'s claimed order (if any).

    Returns one of 'satisfied', 'violated', 'undecidable':
      - 'undecidable' if the anchor makes no order claim, or the positive's
        real sequence could not be computed (empty).
      - 'violated' if the anchor claims an order and the positive's real
        sequence does not contain it as a subsequence.
      - 'satisfied' otherwise.
    """
    if not anchor_fact["has_order_claim"]:
        return "undecidable"
    if not positive_fact["real_road_seq"]:
        return "undecidable"
    if is_subsequence(anchor_fact["claimed_road_seq"], positive_fact["real_road_seq"]):
        return "satisfied"
    return "violated"
