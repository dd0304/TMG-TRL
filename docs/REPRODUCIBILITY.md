# Protocol and release boundaries

## Final experiment implementation

`run_downstream_ablation_v1.py` is the final orchestrator. `run_upstream_joint_retrain_v1.py` remains an imported configuration/metric helper; its older standalone 50-epoch/dev-selection entry has been removed from this final-only release. Use the ablation orchestrator, which installs the fixed 47-epoch loop. Random skips learned trajectory pretraining; G uses whole-trajectory alignment; GS/GT add one local target; GST adds both.

Spatial weight is 0.5 when enabled; temporal weight is 1.0 when enabled. Formal temporal updates occur every 16 global batches. The same shared interval head is used for local tasks. Generic frozen SBERT initialization is distinct from the randomly initialized trainable trajectory encoder/projections/local head. Local-loss RNG isolation and disabled-branch behavior are preserved.

Downstream tasks are cla/tte/dp. Default fine-tuning uses batch64, evaluation batch32, AdamW learning rate2e-4, weight decay0.01, warmup4 and gradient clipping5. TTE uses30 epochs, Beijing DP80, other tasks50, with dev-based downstream selection/early stopping as implemented. Beijing classification is binary; Porto classification is multiclass user prediction. DP targets original final roads, not the end of an arbitrarily truncated prefix.

Travel-time errors are measured in minutes; MAPE is a ratio in saved metrics. The reported batch RMSE is the equal-weight mean of per-batch RMSE with evaluation batch32, including the final partial batch. It is not global RMSE. Scripts retain both where available. Scaling to percentages should happen in presentation, not in raw metric files.

## Direct mechanism tests

Spatial queries use the fixed candidate list and multiple valid positives. Hit@K is an any-positive hit; positive Recall@K is the fraction of valid positives covered. Route-macro averaging precedes seed mean/sample SD. Temporal matrices compare two same-route trips and two descriptions; report trip-to-text, text-to-trip and assignment accuracies separately. Ties within1e-8 receive half credit. The strict subset and equal-rounded-text-total subset are different sample constructions; equal text totals do not imply identical actual total duration.

All four arms retain their own checkpoint head. A head staying at initialization (especially G) is not equivalent to a jointly trained public probe. Report the per-model head-change metadata, and describe these as full-model direct evaluations. Do not claim that this protocol isolates the encoder alone.

Unified-time controls report score gaps/ties and remaining non-time differences. Identical-input checks compare matrix rows, not text columns. Complete timestamp swapping changes departure, total duration and internal timing jointly. Preference flips alone do not prove correct time matching or isolate a single temporal factor.

## Release checks and limitations

The source inventory records inherited/copied paths, release path adaptation, final-only registrations and removal of historical standalone helper entry points. No original trajectory data, checkpoints, case labels, historical score matrices or illustrative reconstructed values are packaged. No paper figure containing reconstructed numbers is included. Readers must not treat a synthetic fixture or an empty example as a measured benchmark result.

Real CUDA/data reproduction is not performed by source assembly. The environment requirements are a starting specification, not a verified historical package lock. Exact reproduction requires the original processed splits, label manifests, graph/vocabulary assets, pretrained text backbone and checkpoint receipts. New label generation must not be claimed to preserve historical sample counts without verification.

Existing case reuse preserves the earlier test-development history; it does not create independence. Comparisons to numbers reported by external papers are not unified-protocol reruns unless independently reproduced. Three seeds reuse the same cases, so do not multiply the independent test sample count by three or infer significance from mean ranking alone.

The final-only cleanup changes source fingerprints while preserving core encoder/loss implementations. Old downstream receipts with exact code fingerprint contracts may reject this cleaned source; preserve historical receipts and use the archived research tree for that check. No fingerprint bypass is provided.
