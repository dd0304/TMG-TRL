#!/usr/bin/env python3
"""Build a small, reproducible zero-shot local-time development set.

The builder uses exact road-sequence matches as a strict route control. It does
not score a model and writes only row identifiers and derived timing metadata.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


PROTOCOL = {
    "version": "local_time_diag_dev_v1",
    "route_match": "exact road-id sequence, same city",
    # seq_len=128 includes the leading CLS token in the current checkpoint.
    "max_model_points": 127,
    "min_points": 8,
    "min_total_duration_seconds": 180,
    "min_each_half_seconds": 60,
    "max_gap_at_midpoint_seconds": 60,
    "midpoint": "index len(path)//2; same exact path guarantees the same road position",
    "max_total_duration_relative_difference": 0.10,
    "min_opposing_front_fraction_gap": {"bj": 0.25, "porto": 0.20},
    "bj_max_length_relative_difference": 0.10,
    "shared_text_time_tolerance_seconds": 45,
    "text_rounding": "cross-pair mean rounded to nearest minute, half up",
    "one_pair_per_exact_route": True,
    "same_user_pairs": "excluded",
    "timestamp_policy": "nondecreasing; repeated timestamps allowed",
    "development_only": True,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rel_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def round_minute(seconds: float) -> int:
    return int(math.floor(seconds / 60.0 + 0.5))


def load_city(path: Path, city: str):
    grouped = defaultdict(list)
    rejected = Counter()
    row_ids = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter=";")
        required = {"id", "path", "tlist", "usr_id"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            try:
                roads = ast.literal_eval(row["path"])
                times = [float(x) for x in ast.literal_eval(row["tlist"])]
                if len(roads) != len(times):
                    rejected["path_time_length_mismatch"] += 1
                    continue
                if len(roads) < PROTOCOL["min_points"]:
                    rejected["too_few_points"] += 1
                    continue
                if len(roads) > PROTOCOL["max_model_points"]:
                    rejected["would_be_truncated_by_model"] += 1
                    continue
                if any(b < a for a, b in zip(times, times[1:])):
                    rejected["decreasing_timestamps"] += 1
                    continue
                duration = times[-1] - times[0]
                if duration < PROTOCOL["min_total_duration_seconds"]:
                    rejected["total_duration_under_180s"] += 1
                    continue
                mid = len(roads) // 2
                if roads.count(roads[mid]) > 1:
                    rejected["ambiguous_repeated_midpoint_road"] += 1
                    continue
                if max(times[mid] - times[mid - 1], times[mid + 1] - times[mid]) > PROTOCOL["max_gap_at_midpoint_seconds"]:
                    rejected["midpoint_time_gap_over_60s"] += 1
                    continue
                front = times[mid] - times[0]
                back = times[-1] - times[mid]
                if min(front, back) < PROTOCOL["min_each_half_seconds"]:
                    rejected["half_duration_under_60s"] += 1
                    continue
                row_id = str(row["id"])
                if row_id in row_ids:
                    raise ValueError(f"{path}: duplicate row id {row_id}")
                row_ids.add(row_id)
                try:
                    length = float(row.get("length") or 0)
                except ValueError:
                    length = 0.0
                grouped[tuple(roads)].append({
                    "row_id": row_id,
                    "user_id": str(row["usr_id"]),
                    "roads": roads,
                    "front_seconds": front,
                    "back_seconds": back,
                    "duration_seconds": duration,
                    "length": length,
                })
            except (ValueError, SyntaxError, TypeError, IndexError, KeyError):
                rejected["parse_or_invalid_row"] += 1
    return grouped, rejected, row_ids


def pair_quality(a, b, city: str):
    if a["user_id"] == b["user_id"]:
        return None
    if rel_diff(a["duration_seconds"], b["duration_seconds"]) > PROTOCOL["max_total_duration_relative_difference"]:
        return None
    if city == "bj":
        if min(a["length"], b["length"]) <= 0:
            return None
        if rel_diff(a["length"], b["length"]) > PROTOCOL["bj_max_length_relative_difference"]:
            return None
    fa = a["front_seconds"] / a["duration_seconds"]
    fb = b["front_seconds"] / b["duration_seconds"]
    if (fa - 0.5) * (fb - 0.5) >= 0:
        return None
    if abs(fa - fb) < PROTOCOL["min_opposing_front_fraction_gap"][city]:
        return None

    # Choose common values for both descriptions so the number multiset is
    # identical. Text A has the slower first half; text B swaps the two facts.
    if fa < fb:
        a, b = b, a
        fa, fb = fb, fa
    first_target = round_minute((a["front_seconds"] + b["back_seconds"]) / 2)
    second_target = round_minute((a["back_seconds"] + b["front_seconds"]) / 2)
    first_s, second_s = first_target * 60, second_target * 60
    errors = (
        abs(a["front_seconds"] - first_s),
        abs(b["back_seconds"] - first_s),
        abs(a["back_seconds"] - second_s),
        abs(b["front_seconds"] - second_s),
    )
    tolerance = PROTOCOL["shared_text_time_tolerance_seconds"]
    if max(errors) > tolerance or first_target == second_target:
        return None
    return a, b, first_target, second_target, max(errors), rel_diff(a["duration_seconds"], b["duration_seconds"])


def build_pairs(grouped, city):
    pairs = []
    counters = Counter()
    for roads, rows in grouped.items():
        best = None
        for i, left in enumerate(rows):
            for right in rows[i + 1:]:
                counters["same_route_row_combinations"] += 1
                candidate = pair_quality(left, right, city)
                if candidate is None:
                    continue
                a, b, first, second, max_error, total_rel_diff = candidate
                tie_key = (max_error, total_rel_diff, a["row_id"], b["row_id"])
                if best is None or tie_key < best[0]:
                    best = (tie_key, a, b, first, second, max_error, total_rel_diff)
        if best is not None:
            _, a, b, first, second, max_error, total_rel_diff = best
            route_hash = hashlib.sha256(json.dumps(roads, separators=(",", ":")).encode()).hexdigest()
            unit_a = "minute" if first == 1 else "minutes"
            unit_b = "minute" if second == 1 else "minutes"
            text_a = f"On this route, the first half took about {first} {unit_a} and the second half about {second} {unit_b}."
            text_b = f"On this route, the first half took about {second} {unit_b} and the second half about {first} {unit_a}."
            pairs.append({
                "city": city,
                "case_id": route_hash[:16],
                "route_sha256": route_hash,
                "source_row_a": a["row_id"],
                "source_row_b": b["row_id"],
                "text_a": text_a,
                "text_b": text_b,
                "text_a_correct_for": "A",
                "text_b_correct_for": "B",
                "target_a_front_minutes": first,
                "target_a_back_minutes": second,
                "target_b_front_minutes": second,
                "target_b_back_minutes": first,
                "actual_a_front_seconds": round(a["front_seconds"], 3),
                "actual_a_back_seconds": round(a["back_seconds"], 3),
                "actual_b_front_seconds": round(b["front_seconds"], 3),
                "actual_b_back_seconds": round(b["back_seconds"], 3),
                "total_a_seconds": round(a["duration_seconds"], 3),
                "total_b_seconds": round(b["duration_seconds"], 3),
                "max_text_time_error_seconds": round(max_error, 3),
                "total_duration_relative_difference": round(total_rel_diff, 6),
                "road_count": len(roads),
            })
    return sorted(pairs, key=lambda x: x["case_id"]), counters


def find_data_root(start: Path) -> Path:
    roots = [p for p in start.iterdir() if p.is_dir()
             and (p / "bj" / "bj_eval.csv").is_file()
             and (p / "porto" / "porto_eval.csv").is_file()]
    if not roots:
        raise FileNotFoundError("Could not find a data directory containing bj/bj_eval.csv and porto/porto_eval.csv")
    return max(roots, key=lambda p: (p / "bj" / "bj_eval.csv").stat().st_size
               + (p / "porto" / "porto_eval.csv").stat().st_size)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--bj-eval", type=Path,
                        help="Explicit BJ eval CSV path; useful when city data use mixed-case directories")
    parser.add_argument("--porto-eval", type=Path,
                        help="Explicit Porto eval CSV path; useful when city data use mixed-case directories")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    start_dir = args.start_dir.resolve()
    if args.data_root and (args.bj_eval or args.porto_eval):
        parser.error("use either --data-root or explicit --bj-eval/--porto-eval paths")
    if bool(args.bj_eval) != bool(args.porto_eval):
        parser.error("--bj-eval and --porto-eval must be provided together")
    explicit_sources = ({
        "bj": args.bj_eval.resolve(),
        "porto": args.porto_eval.resolve(),
    } if args.bj_eval else None)
    data_root = (args.data_root or (None if explicit_sources else find_data_root(start_dir)))
    if data_root is not None:
        data_root = data_root.resolve()
    output_dir = (args.output_dir or start_dir / "cache" / PROTOCOL["version"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    summary = {"protocol": PROTOCOL,
               "data_root": str(data_root) if data_root is not None else None,
               "cities": {}}
    for city in ("bj", "porto"):
        source = (explicit_sources[city] if explicit_sources
                  else data_root / city / f"{city}_eval.csv")
        grouped, rejected, _ = load_city(source, city)
        pairs, counters = build_pairs(grouped, city)
        out = output_dir / f"{city}_pairs.csv"
        fields = list(pairs[0]) if pairs else ["city", "case_id", "source_row_a", "source_row_b"]
        with out.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(pairs)
        summary["cities"][city] = {
            "source": str(source),
            "source_bytes": source.stat().st_size,
            "source_sha256": sha256(source),
            "candidate_rows_after_single_trajectory_filters": sum(map(len, grouped.values())),
            "exact_road_sequences": len(grouped),
            "exact_road_sequences_with_multiple_rows": sum(len(rows) > 1 for rows in grouped.values()),
            "candidate_cases_one_per_exact_route": len(pairs),
            "route_groups": len(pairs),
            "rejected_rows": dict(rejected),
            "pair_search": dict(counters),
            "cases_csv": str(out),
        }
    (output_dir / "protocol.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": "development_pairs_built", "output_dir": str(output_dir),
                      "cases": {city: info["candidate_cases_one_per_exact_route"]
                                for city, info in summary["cities"].items()}}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
