# Required data and private artifacts

Run from the repository root. The expected layout is:

```text
raw_data/
  bj/bj_{train,eval,test}.csv
  porto/porto_{train,eval,test}.csv
  bj/bj_{train,eval,test}_text_clean.csv
  porto/porto_{train,eval,test}_text_clean.csv
  BJ/BJ_data/BJ_{train,eval,test}.csv       # separate Beijing binary classification split
  bj_roadmap_edge_bj_True_1_merge/...
  porto_roadmap_edge_porto_True_1_merge/...
data/supervision/
  bj/{spatial_train,spatial_eval,time_train,time_eval}.jsonl
  bj/data_manifest.json
  porto/{spatial_train,spatial_eval,time_train,time_eval}.jsonl
  porto/data_manifest.json
```

The text filenames above describe the default clean-text corpus; the dataset's `text_variant=clean_semantic` selects the exact reader path. Consult `libcity/data/dataset/crossmodal_dataset.py` and `scripts/build_clean_semantic_text.py` for conversion and validation; do not replace missing text with a trajectory-derived fallback during evaluation.

Raw trajectory CSV files use semicolon delimiters and Python-list fields `path`, `tlist`, and `usr_id`; direct evaluation additionally needs `id`. `path` contains road IDs; `tlist` contains nondecreasing Unix timestamps. Beijing binary classification uses its own labels; Porto trajectory classification predicts driver/user categories. Downstream tasks have different target construction and minimum-length requirements; use `TaskData` rather than manually treating them as identical classification datasets.

Road directories require original `.geo`/`.rel` files, transition probabilities, vocabulary and graph features matching the configuration. Inference requires previously generated `{roadnetwork}_node_features_degree_shared.npy` and `{roadnetwork}_regions_256.npy`. The graph/vocabulary checks intentionally reject incompatible replacement assets. `setup_vocab.py`, `trans_prob.py` and `build_region_cache.py` are included as preparation utilities; generating fresh assets is not equivalent to restoring the exact historical ones. Review their `--help` and the upstream dataset documentation before use.

Each supervision manifest must contain `output_hashes`, mapping the four JSONL filenames above to their SHA256 values. Restore the final historical supervision per city for exact reproduction. The release changes only the label directory lookup to `data/supervision/{city}`; alternatively set `TMG_SUPERVISION_ROOT` to the parent directory containing `bj/` and `porto/`.

Spatial labels specify road-relation descriptions, candidate intervals and a set of valid intervals. Temporal labels use actual same-route trips with their original source IDs and segment duration values. Do not mix a generated label file with a different raw CSV ordering/ID system.

## Supervision preparation utilities

`scripts/audit_spatial_interval_candidates_v1.py`, `build_local_time_diag_pairs.py`, `build_local_time_train_pairs_v1.py` and `prepare_local_alignment_joint_v1.py` preserve the historical label-building logic. Their legacy default directories are intentionally not silently run. For a new preparation run use `tools/prepare_labels.py` with explicit paths; it invokes these implementations under `cache2/` and `log2/`. See `python tools/prepare_labels.py --help`.

Preparation from new inputs can change route families, sample counts and hashes, particularly the city-specific Porto source repair. It does not recreate missing historical server artifacts by assumption. The label packager expects spatial questions from the spatial audit, training pair CSVs under `{city}_train_disjoint_serverdata/{city}_train_pairs.csv`, and validation pair CSVs under `{city}/pairs.csv`. The generic temporal diagnostic builder emits `{city}_pairs.csv`; arrange these explicitly before packaging. The combined pack can be split per city with `tools/prepare_labels.py split`.

## Frozen direct evaluation

Restore the following private artifacts without committing them:

```text
data/direct_test/frozen_manifest.json
data/direct_test/cases/{bj,porto}_{spatial,temporal}.jsonl
cache2/downstream_ablation_v1_20261122/{city}/{arm}/s{seed}/formal/upstream/completed.json
# and the checkpoints referenced by each receipt
```

The receipt path is part of the historical run contract. Retain checkpoint paths relative to this repository, or restore their historical location. The evaluator can relocate paths containing `/START/`. It does not scan unrelated checkpoints or substitute missing weights. Model loading requires exactly compatible state dictionaries, initial-state metadata, original feature hashes and the frozen generic text backbone.

Fixed test cases must preserve source IDs, candidate order, positive sets, phrase templates and subset membership. This source release contains no historical score matrices, no numerical reconstruction, and no promise that previously inspected cases are independently unseen tests.
