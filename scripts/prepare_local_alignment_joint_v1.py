#!/usr/bin/env python3
"""Freeze train/dev supervision manifests for the local alignment joint run.

Reads only spatial train/eval audit output, local-time train-pair CSVs, and the
existing local-time dev diagnostic. It never opens test files or checkpoints.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache1" / "local_alignment_joint_v1_20261113"
SPATIAL = ROOT / "cache1" / "local_alignment_audit_v1_20261113" / "spatial_candidate_questions.jsonl"
TRAIN_TIME = ROOT / "cache1" / "local_time_train_pairs_v1"
DEV_TIME = ROOT / "cache1" / "local_time_diag_dev_v1" / "local_time_diag_dev_v1_server2"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_jsonl(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def source_index(value):
    # Some server CSV downloads serialize integer row IDs as e.g. "123.0".
    number = float(value)
    if not number.is_integer():
        raise ValueError(f"non-integral source row index: {value!r}")
    return int(number)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    spatial_train, spatial_eval = [], []
    if not SPATIAL.is_file():
        raise FileNotFoundError(SPATIAL)
    with SPATIAL.open(encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            split = q.get("owner_split")
            if split not in ("train", "eval"):
                continue
            positives = q.get("positive_intervals", [])
            negatives = q.get("hard_negative_intervals", [])
            state = "evidence_insufficient" if not positives else (
                "unique" if len(positives) == 1 else "multiple")
            item = {
                "city": q["city"], "split": split,
                "source_split": q.get("source_split", split),
                "quarantined_train_overlap": q.get("quarantined_train_overlap", False),
                "route_family_id": q["route_family_id"],
                "row_id": str(q["row_id"]),
                "query": q["template"], "alternate_query": q.get("alternate_template"),
                "class_a": q["class_a"], "class_b": q["class_b"],
                "positive_intervals": positives,
                "negative_intervals": negatives,
                "candidate_intervals": positives + negatives,
                "label_state": state,
            }
            (spatial_train if split == "train" else spatial_eval).append(item)

    time_train, time_eval = [], []
    source_paths = [SPATIAL]
    for city in ("bj", "porto"):
        p = TRAIN_TIME / f"{city}_train_disjoint_serverdata" / f"{city}_train_pairs.csv"
        rows = read_csv(p)
        source_paths.append(p)
        for r in rows:
            time_train.append({"city": city, "case_id": r["case_id"],
                               "route_sha256": r["route_sha256"],
                               "source_row_a": source_index(r["source_row_a"]),
                               "source_row_b": source_index(r["source_row_b"]),
                               "text_a": r["text_a"], "text_b": r["text_b"],
                               "text_a_correct_for": r["text_a_correct_for"],
                               "text_b_correct_for": r["text_b_correct_for"],
                               "target_a_front_minutes": float(r["target_a_front_minutes"]),
                               "target_a_back_minutes": float(r["target_a_back_minutes"]),
                               "target_b_front_minutes": float(r["target_b_front_minutes"]),
                               "target_b_back_minutes": float(r["target_b_back_minutes"])})
        dev = DEV_TIME / city / "pairs.csv"
        if dev.is_file():
            source_paths.append(dev)
            for r in read_csv(dev):
                time_eval.append({"city": city, "split": "eval", **r})

    write_jsonl(OUT / "spatial_train.jsonl", spatial_train)
    write_jsonl(OUT / "spatial_eval.jsonl", spatial_eval)
    write_jsonl(OUT / "time_train.jsonl", time_train)
    write_jsonl(OUT / "time_eval.jsonl", time_eval)
    states = Counter(x["label_state"] for x in spatial_train + spatial_eval)
    city_counts = {
        city: {
            "spatial_train": sum(x["city"] == city for x in spatial_train),
            "spatial_eval": sum(x["city"] == city for x in spatial_eval),
            "time_train": sum(x["city"] == city for x in time_train),
            "time_eval": sum(x["city"] == city for x in time_eval),
        } for city in ("bj", "porto")
    }
    manifest = {
        "version": "local_alignment_joint_v1_20261113",
        "test_access": False,
        "source_hashes": {str(p.relative_to(ROOT)): sha(p) for p in source_paths},
        "output_hashes": {p.name: sha(p) for p in OUT.glob("*.jsonl")},
        "counts": {"city": city_counts, "spatial_label_states": dict(states)},
        "notes": [
            "Spatial labels are generated from the frozen structured map rules; language semantics were not independently human-verified.",
            "Temporal train examples are exact-route same-trip pairs; temporal dev is the existing strict real-trip diagnostic and must be reported as small-sample evidence.",
            "The global-control and joint-local arms must consume identical global pairs and update budgets.",
        ],
    }
    (OUT / "data_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "prepared", "output": str(OUT), "counts": city_counts,
                      "spatial_label_states": dict(states), "test_access": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
