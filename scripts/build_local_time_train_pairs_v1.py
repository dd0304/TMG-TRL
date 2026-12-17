#!/usr/bin/env python3
"""Mine training-only local-time pairs after exact-route dev leakage removal.

This is a CPU data-preparation step. It reads only the original train and eval
files, never test, and writes a fresh experiment-specific cache directory.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from build_local_time_diag_pairs import PROTOCOL, build_pairs, load_city, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", choices=("bj", "porto"), required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--dev", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    train_path, dev_path = args.train.resolve(), args.dev.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)

    train_groups, train_rejected, _ = load_city(train_path, args.city)
    dev_groups, dev_rejected, _ = load_city(dev_path, args.city)
    overlap = set(train_groups).intersection(dev_groups)
    eligible_train_groups = {route: rows for route, rows in train_groups.items()
                             if route not in overlap}
    pairs, pair_search = build_pairs(eligible_train_groups, args.city)

    pair_path = output / f"{args.city}_train_pairs.csv"
    fields = list(pairs[0]) if pairs else ["city", "case_id", "source_row_a", "source_row_b"]
    with pair_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(pairs)

    pair_protocol = dict(PROTOCOL)
    pair_protocol["version"] = "local_time_train_pairs_v1"
    pair_protocol["development_only"] = False
    pair_protocol["scope"] = "train split only; dev used only for exact-route leakage removal"
    summary = {
        "version": "local_time_train_pairs_v1",
        "city": args.city,
        "protocol": pair_protocol,
        "split_policy": "train exact road-sequence groups overlapping any valid dev group are removed",
        "test_access": False,
        "train_source": str(train_path),
        "train_source_bytes": train_path.stat().st_size,
        "train_source_sha256": sha256(train_path),
        "dev_source": str(dev_path),
        "dev_source_bytes": dev_path.stat().st_size,
        "dev_source_sha256": sha256(dev_path),
        "train_valid_rows": sum(map(len, train_groups.values())),
        "dev_valid_rows": sum(map(len, dev_groups.values())),
        "train_exact_route_groups": len(train_groups),
        "dev_exact_route_groups": len(dev_groups),
        "overlapping_exact_route_groups_excluded": len(overlap),
        "train_groups_after_overlap_removal": len(eligible_train_groups),
        "training_pairs_one_per_exact_route": len(pairs),
        "train_rejected_rows": dict(train_rejected),
        "dev_rejected_rows": dict(dev_rejected),
        "pair_search": dict(pair_search),
        "pairs_csv": str(pair_path),
        "pairs_sha256": sha256(pair_path),
        "route_group_sha256": hashlib.sha256("\n".join(
            sorted(pair["route_sha256"] for pair in pairs)).encode()).hexdigest(),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"phase": "train_pairs_built", "city": args.city,
                      "pairs": len(pairs), "dev_overlap_removed": len(overlap),
                      "output_dir": str(output)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
