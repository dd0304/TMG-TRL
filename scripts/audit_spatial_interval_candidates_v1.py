#!/usr/bin/env python3
"""CPU-only phrase-to-road-interval candidate audit on train/eval.

The script never opens test, text-augmented files, checkpoints, or model code.
It freezes route-family edges at LCS/max(route lengths) >= 95%, then assigns any
family touching eval to eval and quarantines its train trajectories.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from local_time_audit_core import UnionFind, lcs_alignment, route_edges  # noqa: E402

RUN = "local_alignment_audit_v1_20261113"
CACHE = ROOT / "cache1" / RUN
LOG = ROOT / "log1" / RUN
THRESHOLD = 95
MIN_ROADS, MAX_ROADS = 8, 127

HIGHWAY_NAMES = {
    0: "motorway", 1: "trunk", 2: "primary", 3: "secondary", 4: "tertiary",
    5: "unclassified", 6: "residential", 7: "motorway link", 8: "trunk link",
    9: "primary link", 10: "secondary link", 11: "tertiary link",
    12: "living street", 13: "road",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def parse_seq(value):
    x = ast.literal_eval(value)
    if not isinstance(x, (list, tuple)) or any(type(v) is not int or v < 0 for v in x):
        raise ValueError("invalid path")
    return tuple(x)


def log(msg):
    msg = {"elapsed_seconds": round(time.monotonic() - START, 1), **msg}
    line = json.dumps(msg, ensure_ascii=False)
    with (LOG / "spatial_candidate_audit.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def load_city(data_root, map_root, city):
    split_rows, source_info = {}, {}
    sequences = set()
    for split in ("train", "eval"):
        path = data_root / city / f"{city}_{split}.csv"
        before = sha256(path)
        rows = []
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter=";")
            for record in reader:
                try:
                    roads = parse_seq(record["path"])
                except (ValueError, SyntaxError, TypeError, KeyError):
                    continue
                if not MIN_ROADS <= len(roads) <= MAX_ROADS:
                    continue
                rows.append({"row_id": str(record.get("id", len(rows))), "roads": roads,
                             "split": split})
                sequences.add(roads)
        if sha256(path) != before:
            raise RuntimeError(f"source changed while reading: {path}")
        split_rows[split] = rows
        source_info[split] = {"path": str(path), "sha256": before,
                              "bytes": path.stat().st_size, "eligible_rows": len(rows)}
    geo_path = map_root / f"{city}_roadmap_edge_{city}_True_1_merge" / f"{city}_roadmap_edge_{city}_True_1_merge.geo"
    geo = pd.read_csv(geo_path)
    highway = {}
    for _, row in geo[["geo_id", "highway"]].iterrows():
        try:
            highway[int(row.geo_id)] = int(float(row.highway))
        except (TypeError, ValueError):
            continue
    return split_rows, source_info, sorted(sequences, key=lambda x: (len(x), x)), highway, geo_path


def family_index(routes):
    uf = UnionFind(len(routes))
    edges = 0
    near = []
    for i, j, lcs in route_edges(routes, percent=THRESHOLD, use_native=True):
        uf.union(i, j)
        edges += 1
        denom = max(len(routes[i]), len(routes[j]))
        cov = lcs / denom
        if cov < 0.97:
            near.append((i, j, lcs, cov))
    root_to_id, route_family = {}, {}
    for idx in range(len(routes)):
        root = uf.find(idx)
        root_to_id.setdefault(root, hashlib.sha256(json.dumps(routes[root], separators=(",", ":")).encode()).hexdigest()[:16])
        route_family[routes[idx]] = root_to_id[root]
    counts = Counter(route_family.values())
    return route_family, counts, edges, near


def classes_and_runs(roads, highway):
    classes = [highway.get(r) for r in roads]
    if any(v is None for v in classes):
        return classes, []
    runs = []
    start = 0
    for i in range(1, len(classes) + 1):
        if i == len(classes) or classes[i] != classes[start]:
            runs.append({"class": classes[start], "start": start, "end": i,
                         "previous_class": classes[start - 1] if start else None})
            start = i
    return classes, runs


def build_questions(city, split_rows, route_family, highway):
    questions = []
    reasons = Counter()
    family_rows = defaultdict(Counter)
    covered = total = 0
    for split in ("train", "eval"):
        for row in split_rows[split]:
            family = route_family[row["roads"]]
            owner = "eval" if family_rows[family]["eval"] or split == "eval" else "train"
            # Ownership is finalized in a separate pass below; this loop only
            # records candidate questions and is filtered after all rows load.
            _, runs = classes_and_runs(row["roads"], highway)
            if not runs:
                reasons[(split, "unknown_highway_class")] += 1
                continue
            prev_to_targets = defaultdict(list)
            class_runs = defaultdict(list)
            for run in runs:
                class_runs[run["class"]].append(run)
                if run["previous_class"] is not None:
                    prev_to_targets[(run["previous_class"], run["class"])].append(run)
            row_q = 0
            for (a, b), positives in prev_to_targets.items():
                distractors = [r for r in class_runs[b] if r["previous_class"] != a]
                if not distractors:
                    reasons[(split, "no_same_target_class_hard_negative")] += 1
                    continue
                total += 1
                covered += len(positives) > 0
                row_q += 1
                name_a = HIGHWAY_NAMES.get(a, f"road class {a}")
                name_b = HIGHWAY_NAMES.get(b, f"road class {b}")
                questions.append({"city": city, "source_split": split, "row_id": row["row_id"],
                                  "route_family_id": family, "class_a": a, "class_b": b,
                                  "class_a_name": name_a, "class_b_name": name_b,
                                  "positive_intervals": [[r["start"], r["end"]] for r in positives],
                                  "hard_negative_intervals": [[r["start"], r["end"]] for r in distractors],
                                  "candidate_interval_count": len(class_runs[b]),
                                  "unique_solution": len(positives) == 1,
                                  "multi_solution": len(positives) > 1,
                                  "template": f"Which {name_b} road stretch occurs immediately after a {name_a} road stretch?",
                                  "alternate_template": f"After the {name_a} road section, identify the following road section of class {name_b}.",
                                  "map_rule_prediction": [[r["start"], r["end"]] for r in positives],
                                  "map_rule_hit": True,
                                  "candidate_coverage": True})
            family_rows[family][split] += row_q
    # Any route family touching eval is eval-owned.
    eval_families = {route_family[row["roads"]] for row in split_rows["eval"]}
    for q in questions:
        q["owner_split"] = "eval" if q["route_family_id"] in eval_families else "train"
        q["quarantined_train_overlap"] = q["source_split"] == "train" and q["owner_split"] == "eval"
    return questions, reasons, eval_families


def main():
    global START
    START = time.monotonic()
    LOG.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    roots = [p for p in ROOT.glob("raw_data*") if p.is_dir()]
    data_root = next(p for p in roots if (p / "BJ-").exists())
    results, all_q, manual = {}, [], []
    for city in ("bj", "porto"):
        map_root = data_root
        split_rows, source_info, routes, highway, geo_path = load_city(data_root, map_root, city)
        log({"phase": "loaded", "city": city, "train_eval_rows": {k: len(v) for k, v in split_rows.items()},
             "unique_routes": len(routes)})
        route_family, family_sizes, edge_count, near = family_index(routes)
        questions, reasons, eval_families = build_questions(city, split_rows, route_family, highway)
        owned = defaultdict(list)
        for q in questions:
            owned[q["owner_split"]].append(q)
        split_summary = {}
        for split in ("train", "eval"):
            qs = owned[split]
            fam_counts = Counter(q["route_family_id"] for q in qs)
            unique = sum(q["unique_solution"] for q in qs)
            multi = sum(q["multi_solution"] for q in qs)
            split_summary[split] = {
                "source_trajectory_rows": len(split_rows[split]),
                "effective_trajectory_rows_after_family_isolation": sum(
                    1 for row in split_rows[split]
                    if split == "eval" or route_family[row["roads"]] not in eval_families),
                "train_rows_quarantined_due_to_eval_family": sum(
                    1 for row in split_rows["train"]
                    if route_family[row["roads"]] in eval_families) if split == "train" else 0,
                "route_family_count": len({route_family[r["roads"]] for r in split_rows[split] if split == "eval" or route_family[r["roads"]] not in eval_families}),
                "effective_question_count": len(qs), "unique_location_count": unique,
                "multi_solution_count": multi,
                "multi_solution_rate": multi / len(qs) if qs else None,
                "candidate_coverage_rate": sum(q["candidate_coverage"] for q in qs) / len(qs) if qs else None,
                "map_rule_hit_rate": sum(q["map_rule_hit"] for q in qs) / len(qs) if qs else None,
                "largest_family_question_share": max(fam_counts.values(), default=0) / len(qs) if qs else None,
                "after_drop_largest_family_questions": len(qs) - max(fam_counts.values(), default=0),
                "after_drop_largest_family_rule_hit_rate": 1.0 if len(qs) > max(fam_counts.values(), default=0) else None,
                "unanswerable_or_excluded": {reason: n for (s, reason), n in reasons.items() if s == split},
            }
        results[city] = {"sources": source_info, "road_map": {"path": str(geo_path), "sha256": sha256(geo_path)},
                         "route_groups": {"unique_routes": len(routes), "family_count": len(family_sizes),
                                          "edge_count_at_95pct": edge_count,
                                          "largest_family_routes": max(family_sizes.values(), default=0),
                                          "near_threshold_edge_count_95_to_97pct": len(near),
                                          "eval_owned_families": len(eval_families)},
                         "splits": split_summary}
        all_q.extend(questions)
        # Export candidate boundary examples for a required manual spot check.
        for i, j, lcs, cov in sorted(near, key=lambda x: abs(x[3] - 0.95))[:100]:
            alignment = lcs_alignment(routes[i], routes[j])
            manual.append({"city": city, "route_a": i, "route_b": j, "lcs_points": lcs,
                           "coverage_max_denominator": cov, "route_len_a": len(routes[i]),
                           "route_len_b": len(routes[j]),
                           "route_a_road_ids": json.dumps(routes[i]),
                           "route_b_road_ids": json.dumps(routes[j]),
                           "aligned_road_id_pairs": json.dumps([[routes[i][a], routes[j][b]] for a, b in alignment]),
                           "manual_review": "pending"})
        log({"phase": "city_complete", "city": city, "route_groups": results[city]["route_groups"],
             "splits": split_summary})
    (CACHE / "spatial_candidate_audit_summary.json").write_text(json.dumps({
        "protocol": "spatial_phrase_to_interval_candidate_audit_v1",
        "route_family_rule": "LCS length / max(sequence lengths) >= 0.95; all qualifying edges; transitive components; eval-owned component quarantines its train rows",
        "route_threshold_status": "frozen for this audit; selected between 90% and exact-route only after observed 90% bridge chains and 95% sensitivity results",
        "language_templates": {
            "template": "Which {B} road stretch occurs immediately after a {A} road stretch?",
            "alternate_template": "After the {A} road section, identify the following road section of class {B}.",
            "direction_scope": "Traversal order only; no compass-direction wording.",
        },
        "language_split_status": "fixed alternate wording only; not an independently authored or held-out rewrite set",
        "class_lexicon_status": "OSM highway code names use the established mapping in scripts/audit_m2_positive_pairs.py; verify wording during manual QC",
        "candidate_coverage_interpretation": "generator self-consistency only: candidates and labels are derived from the same road-class sequence; this is not independent gold annotation recall",
        "map_rule_interpretation": "deterministic class-transition rule defines the same synthetic labels, so 100% is a pipeline ceiling and shows these first templates are too directly answerable by the map rule",
        "test_access": False, "checkpoint_loaded": False, "training_started": False,
        "cities": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (CACHE / "spatial_candidate_questions.jsonl").open("w", encoding="utf-8") as f:
        for row in all_q:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    pd.DataFrame(manual).to_csv(CACHE / "route_similarity_boundary_review.csv", index=False)
    log({"phase": "complete", "summary": str(CACHE / "spatial_candidate_audit_summary.json"),
         "questions": len(all_q), "boundary_review_examples": len(manual),
         "manual_qc_status": "pending"})


if __name__ == "__main__":
    main()
