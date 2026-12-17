"""Shared clean semantic signature used for one-to-many supervision."""

TIME_PHRASES = [
    "morning rush-hour", "mid-morning", "afternoon", "evening", "late-night",
]
DIRECTIONS = [
    "northwest", "northeast", "southwest", "southeast",
    "north", "south", "east", "west",
]
ROAD_TOKENS = [
    "living street", "unclassified", "residential", "secondary", "tertiary",
    "primary", "trunk", "motorway",
]


def parse_semantic_signature(text):
    """Return a stable string key from the clean sentence fields only."""
    t = str(text).lower()
    time_bin = next((p for p in TIME_PHRASES if p in t), "unknown")
    direction = next((d for d in DIRECTIONS if d in t), "unknown")
    road_set = tuple(sorted({r for r in ROAD_TOKENS if r in t}))
    n_turns = t.count(" turn")
    turn_bin = "0" if n_turns == 0 else "1" if n_turns == 1 else (
        "2" if n_turns == 2 else "3+")
    return "|".join([
        time_bin, direction, ",".join(road_set) or "-", turn_bin,
    ])
