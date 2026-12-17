# Source release checks (2026-12-17)

The following checks were run locally against the assembled release:

- Python AST parsing, JSON parsing, copied-file inventory and unchanged-source verification for files marked `changes=none`.
- Source-only packaging checks, credential-like literal scan and machine-specific user-path scan in Python files. These targeted scans are not a formal security certification.
- The original CPU synthetic downstream self-check: 30 city/arm/task combinations using a synthetic encoder and fixtures, dev selection, saved prediction rescoring including partial final batches, completed-run reuse and changed-source rejection.
- Local S/T hook CPU fixtures: spatial and temporal losses, gradient flow to the local head and trajectory tokens, dev evaluation and hook state restoration.
- Direct-evaluation synthetic self-check: full 24-model symmetric matrix including GT spatial results, all eight paired comparisons, input-control metrics, result-file integrity rejection and export.
- CLI help checks for training and label preparation. The data checker correctly reports absent raw data and supervision in this source-only tree.

No real trajectories, real checkpoint inference, real CUDA training, downstream rerun or historical paper-result validation was performed as part of release assembly. The dependency list is not a frozen reproduction environment. Model/data assets must be restored before real reproduction.

No generated benchmark tables or reconstructed scores are bundled. Synthetic checks do not supply missing empirical results.
