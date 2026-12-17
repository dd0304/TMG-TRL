# Final experiment code scope

The supported training entry is `scripts/run_downstream_ablation_v1.py`. It covers Random/G/GS/GT/GST, Beijing/Porto and cla/tte/dp. `tools/run_direct_eval.sh` is the forward-only symmetric S/T entry. Label builders and synthetic self-checks are retained because they prepare/validate these final experiments.

Removed: empty runtime output folders; semantic anchors; strict-LOCO config; legacy top-level launchers; unrelated probe, frozen-relation and alternative downstream executors; unused task/config registrations; older standalone training/evaluation entry points inside helper scripts.

Retained helper roles:

|File|Used by final experiment|
|---|---|
|run_upstream_joint_retrain_v1.py|Final configuration preparation and retrieval-metric hook|
|eval_upstream_final_v1.py|Native feature tensors, graph/vocab context and strict checkpoint loading|
|train_upstream_joint_downstream_v1.py|TaskData, collation, Adaptation, task loss and evaluation|
|score_downstream_unified_v1.py|Metric formulas imported by saved-prediction scorer|
|tools/direct_eval/vendor/direct_test.py|Spatial/temporal forward scoring and JSONL helpers only|

Core `BERT.py`, `local_phrase_interval.py`, `local_alignment_hook.py` and final training orchestrator are not rewritten. Their direct dependency modules remain, including base contrastive classes and the candidate mixin imported by CrossModalExecutor. Inactive internal branches are preserved to avoid changing parameter initialization/state layout; no early experiment launcher or config is provided for them.

Exact source fingerprints differ after cleanup; existing historical receipts are not rewritten. Compatibility and real-data reproduction still require server validation. The original START research tree is unchanged. Removed files are backed up outside the public repository in the local release work area.
