"""Minimal, independently-implemented endpoint-claim/real-endpoint
extraction for the "starting on {s_cls} and ending on {e_cls}" clause
(text_generator._assemble_clean_semantic / _assemble, emitted when both
`s_cls` and `e_cls` are non-empty -- i.e. when both endpoint road classes
are known). This is an independent position-constraint claim, separate
from the "passing through A then B then C roads" order claim handled by
road_order_relation.py: it asserts ONLY the two endpoint classes, makes no
claim about anything in between, and its false-claim construction is a
swap of the two endpoint labels, not a reversal of a multi-step sequence.

Does NOT touch road_order_relation.py, judge_pair, the C/D conflict
cache, or any training code. This module exists purely to support the
read-only endpoint-binding diagnostic (scripts/diagnose_endpoint_binding.py)
extending the order-binding gap investigation (方向调整提案) to a second,
independent claim type. Scope frozen per 用户 instruction (2026-10-27):
diagnosis-coverage expansion only, not a fix to any existing training
component -- C/D's conflict cache and judge_pair are intentionally
unmodified and continue to cover road order only.
"""

import ast
import re

# text_generator._CLS_PHRASE's English display phrase for each internal
# class key, reversed. Kept in sync manually with libcity/data/
# text_generator.py -- these are the WORDS actually emitted by
# "starting on {s_cls} and ending on {e_cls}", not the bare class names
# used by road_order_relation.CLS_BARE_DISPLAY_TO_KEY (different table,
# different source dict in text_generator.py: _CLS_PHRASE, not _CLS_BARE).
CLS_PHRASE_DISPLAY_TO_KEY = {
    "a motorway": "motorway",
    "a trunk road": "trunk",
    "a primary road": "primary",
    "a secondary road": "secondary",
    "a tertiary road": "tertiary",
    "an unclassified road": "unclassified",
    "a residential street": "residential",
    "a living street": "living_street",
    "a road": "road",
}
# The reverse direction, used only to render diagnostic query sentences
# in the same words the real corpus uses for this clause.
CLS_KEY_TO_PHRASE = {v: k for k, v in CLS_PHRASE_DISPLAY_TO_KEY.items()}

# Matches text_generator._assemble_clean_semantic / _assemble's own
# "starting on {s_cls} and ending on {e_cls}" clause verbatim (both
# functions use the identical literal string, confirmed by reading
# text_generator.py lines ~401 and ~446). None of the _CLS_PHRASE values
# contain a comma or " and ", so capturing non-greedily up to the next
# comma/period/end-of-string cannot run past the intended phrase
# boundary, and is used instead of a fixed alternation of all phrases.
_ENDPOINT_CLAUSE_RE = re.compile(
    r"starting on (.+?) and ending on (.+?)(?:,|\.|$)")


def parse_endpoint_claim_from_text(text):
    """Parse the (start_key, end_key) claim OUT OF the actual rendered
    sentence `text` (e.g. a row's real clean_semantic/_text.csv `text`
    column) -- NOT derived from this trajectory's own path. Returns None
    if the clause is absent, or if the captured phrase does not match any
    known CLS_PHRASE_DISPLAY_TO_KEY entry exactly (reported by the caller
    as a parse failure, not silently coerced to the nearest known key).
    """
    if not isinstance(text, str):
        return None
    m = _ENDPOINT_CLAUSE_RE.search(text)
    if not m:
        return None
    start_phrase, end_phrase = m.group(1).strip(), m.group(2).strip()
    start_key = CLS_PHRASE_DISPLAY_TO_KEY.get(start_phrase)
    end_key = CLS_PHRASE_DISPLAY_TO_KEY.get(end_phrase)
    if start_key is None or end_key is None:
        return None
    return (start_key, end_key)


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


def real_endpoint_classes(path_list, hw_map):
    """Base road class of the trajectory's own ACTUAL first/last raw path
    points, read directly off `path_list[0]` / `path_list[-1]`.

    Deliberately NOT derived from road_order_relation.real_road_sequence's
    first/last element: that sequence silently drops gids whose class is
    unknown (not in hw_map) and collapses consecutive repeats, so its
    first/last entry can be a DIFFERENT point than the path's true first/
    last point whenever the true endpoint's own class is unknown -- which
    would misrepresent "endpoint class unknown" as some other point's
    known class. Per 用户 instruction, this must not happen: an unknown
    endpoint class returns None here (treated as "no claim"/undecidable,
    same as text_generator's own `start_key`/`end_key is None` behavior
    that suppresses the clause), not silently substituted.

    Returns (start_class, end_class), either element None if that
    endpoint's gid is missing from hw_map or `path_list` is empty.
    """
    if not path_list:
        return None, None
    start_cls = hw_map.get(path_list[0])
    end_cls = hw_map.get(path_list[-1])
    return start_cls, end_cls


def parse_endpoint_claim_from_phrase(start_key, end_key):
    """Build the (start_key, end_key) claim tuple the same way
    text_generator._assemble_clean_semantic decides whether to emit the
    clause at all: both keys must be non-empty/known. Returns None if
    either is missing (mirrors `if s_cls and e_cls:` in text_generator.py)."""
    if not start_key or not end_key:
        return None
    return (start_key, end_key)


def judge_endpoint_pair(anchor_claim, positive_start, positive_end):
    """Decide whether `positive`'s real (start, end) classes satisfy
    `anchor_claim` = (start_key, end_key) (or None if the anchor makes no
    endpoint claim).

    Returns one of 'satisfied', 'violated', 'undecidable':
      - 'undecidable' if the anchor makes no endpoint claim, or the
        positive's own start/end class could not be determined.
      - 'violated' if the anchor claims (s, e) and the positive's real
        (start, end) is not exactly (s, e) -- this is an exact-match
        check on both ends, not a subsequence/containment check, since
        the claim is a position constraint on the two endpoints only.
      - 'satisfied' otherwise.
    """
    if anchor_claim is None:
        return "undecidable"
    if positive_start is None or positive_end is None:
        return "undecidable"
    s_claim, e_claim = anchor_claim
    if positive_start == s_claim and positive_end == e_claim:
        return "satisfied"
    return "violated"


def extract_row_endpoint_facts(paths_raw, dataset_hw_map):
    """For each row, return a dict with:
      - has_endpoint_claim: bool
      - claimed_endpoints: (start_key, end_key) | None
      - real_start, real_end: the row's own actual first/last point class
        (None if undeterminable), read via `real_endpoint_classes`.

    `paths_raw` is the raw `path` column (string-encoded list of gids),
    aligned by positional row index the same way road_order_relation.
    extract_row_facts aligns `texts`/`paths_raw`.
    """
    facts = []
    for raw_path in paths_raw:
        path_list = _safe_literal_list(raw_path) or []
        start_cls, end_cls = real_endpoint_classes(path_list, dataset_hw_map)
        claim = parse_endpoint_claim_from_phrase(start_cls, end_cls)
        facts.append({
            "has_endpoint_claim": claim is not None,
            "claimed_endpoints": claim,
            "real_start": start_cls,
            "real_end": end_cls,
        })
    return facts
