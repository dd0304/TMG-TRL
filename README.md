# TMG-TRL

Text-guided multi-granularity trajectory representation learning. The model combines whole-trajectory text alignment (**G**), multi-positive spatial interval grounding (**S**) and same-route segment travel-time matching (**T**). Downstream prediction uses trajectory inputs alone.

This release collects the implementation used by the final G/GS/GT/GST experiments, together with the Random control, downstream adaptation and forward-only direct evaluation. It is built on [START](https://github.com/aptx1231/START); the original MIT notice is preserved in [LICENSE](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md).

## Installation

Use Linux and a CUDA-enabled PyTorch installation for training and checkpoint inference. Python 3.11 is recommended because the experiment tools use modern Python and PyTorch serialization APIs. This is not an exact export of the historical server environment.

```bash
# Install the CUDA build of PyTorch suitable for your machine first.
python -m pip install -r requirements.txt
python tools/check_release.py
python scripts/selfcheck_downstream_ablation_v1.py
python tools/direct_eval/selftest.py
```

The last two commands use synthetic fixtures and do not establish real-data reproduction. Download/cache `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` separately; some inference utilities intentionally run offline. The frozen generic text backbone is not included in trajectory checkpoint state dictionaries.

## Data and artifacts

Raw trajectories, road networks, user identifiers, supervision instances, model weights, logs and historical score files are **not distributed in this source release**. Obtain datasets from the original providers under their terms. See [data layout](docs/DATA.md) before running an experiment. Supplying only the public raw trajectories is not sufficient to reproduce the exact historical checkpoints: the processed splits, vocabulary/graph caches and supervision manifests must also match.

```bash
python tools/check_data.py --city bj
python tools/check_data.py --city porto
```

## Training and downstream evaluation

All commands run from the repository root. There is no training on clone or import. The following are explicit opt-in training commands:

```bash
# Data/label checks, without opening test contents:
python scripts/run_downstream_ablation_v1.py --city bj --arm gst --seed 20261119 --gpu-id 0 --mode preflight

# Small training smoke check:
python scripts/run_downstream_ablation_v1.py --city bj --arm gst --seed 20261119 --gpu-id 0 --mode smoke --stage all

# Full fixed-budget pretraining, downstream fine-tuning and final evaluation:
python scripts/run_downstream_ablation_v1.py --city bj --arm gst --seed 20261119 --gpu-id 0 --mode formal --stage all
```

Use `--city porto` for Porto; `--arm random|g|gs|gt|gst` selects the ablation. Historical seeds are `20261119`, `20261120`, `20261121`. Formal pretraining uses 47 epochs and selects epoch46 by the fixed budget. The original experiment namespace `downstream_ablation_v1_20261122` is retained because downstream paths and receipts refer to it. Outputs go to `cache2/` and `log2/`; existing completed runs are checked, not silently replaced. Do not run two processes for the same city/arm/seed/output directory.

The `formal --stage all` command includes downstream training and final test scoring; it is not inference-only. See [reproduction protocol](docs/REPRODUCIBILITY.md) for settings and interpretation limits.

## Frozen S/T direct evaluation

The symmetric evaluator evaluates **G, GS, GT and GST on both spatial and temporal tasks**, using each checkpoint's own local scoring head. It never trains or fills in missing head parameters. Restore the existing frozen receipts, checkpoints and fixed direct-test cases first, as described in [data layout](docs/DATA.md).

```bash
# Inference only; Beijing on GPU0, Porto on GPU1.
bash tools/run_direct_eval.sh 0 1
```

This outputs per-case scores, seed-level metrics, seed mean/sample standard deviation and eight paired contrasts. Temporal conditions are original time, unified time, swapped complete time inputs and identical inputs. Strict and equal-text-total subsets are reported separately. Reusing these cases does not make them a new unseen test set.

## Code map

| Component | File |
|---|---|
| Trajectory/text encoders and projection | `libcity/model/trajectory_embedding/BERT.py` |
| Local scorer and spatial/temporal losses | `libcity/model/local_phrase_interval.py` |
| Local supervision integration | `libcity/executor/local_alignment_hook.py` |
| Whole-trajectory alignment executor | `libcity/executor/crossmodal_executor.py` |
| Final training/ablation orchestrator | `scripts/run_downstream_ablation_v1.py` |
| Downstream task data, heads and evaluation | `scripts/train_upstream_joint_downstream_v1.py` |
| Fixed model/data configuration | `config/local_alignment_scratch_v1/` |
| Symmetric frozen direct evaluation | `tools/direct_eval/evaluate.py` |
| Source-file inventory and release changes | `docs/SOURCE_MANIFEST.json` |

Only the final model/dataset/executor/evaluator are registered. Shared base classes and directly imported utility modules are retained as implementation dependencies; unrelated experiment entry points and configurations have been removed. Experimental trial launchers, temporal training-pool expansion/retraining tools, manuscript drafts, private audits and figure scripts with embedded/reconstructed results are excluded. No benchmark result is asserted by this source-only package.

## Attribution

Please cite the START paper when using the inherited encoder/framework. Publication metadata for TMG-TRL is not supplied in this working source release; no DOI, author list or publication status is invented. The inherited license and third-party dependency terms remain applicable.

## Final-only source layout

`cache2/` and `log2/` are runtime output folders and are not shipped. Commands create them when needed. Early experiment launchers, spatial anchor configuration, LOCO configuration, unused framework registrations and unrelated probe modules are removed. Historical-named helper files retain only definitions imported by the final runner; their older standalone experiments are removed. Shared model/executor files retain inactive internal branches where removing them could change checkpoint architecture or initialization order; these are not separate supported experiments.

Refactoring source files changes historical `engine()` code fingerprints. Existing receipts should not be edited to pretend that the cleaned source has the same historical fingerprint. For byte-for-byte historical receipt validation use the archived research source; the cleaned final runner may reject old downstream receipts by design. Frozen direct evaluation still checks checkpoint contents, initial state and graph/vocabulary metadata. Real checkpoint compatibility after pruning has not been tested locally.
