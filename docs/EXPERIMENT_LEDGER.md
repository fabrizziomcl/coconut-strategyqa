# Experiment ledger

An engineering check is not evidence that the paper has replicated. See the [original target and budget](ORIGINAL_REPLICATION_BUDGET.md) and [registered protocol](PROTOCOL_REGISTRATION.md).

| ID | Classification | Evidence | Result |
|---|---|---|---|
| COC-ENG-CPU-01 | Synthetic CPU reference | [Commands, environment and measurements](CPU_SMOKE.md) | 10 unit/CLI tests passed; end-to-end explicit/latent training, gradients, and exact fresh-process reload passed. |
| COC-ORIG-DATA-01 | Official generator CPU attempt | Python 3.12, NumPy 2.3.5, SciPy 1.17.0; pinned generator and Meta README command; PYTHONHASHSEED=0 | Timed out at 100 s; emitted ontology warnings and left a 0-byte JSON. [Upstream issue #21](https://github.com/facebookresearch/coconut/issues/21) reports the same warning pattern. No data or GPU run accepted. |
| COC-ORIG-DATA-02 | Exact generator diagnostic (CPU) | Same pinned source/settings except 100 requested trials; two independent repetitions | 100/100 proofs passed the upstream checker; labels 49 true, 51 false. Identical SHA-256 `47ea010dc43eaa8dbce9f729481af4ab70eb2f03a8211d637979027cd101cde0`. Warnings are not proof of failure; generator writes only on completion. Not accepted as the full source. |
| COC-ORIG-DATA-03 | Full original data generation (CPU) | Same pins and options, 10,000 trials | Executor interruption after about seven minutes, before the final write. No training data accepted; add durable CPU progress without changing generation semantics. |
| COC-ORIG-L4-PILOT | One-L4 hardware-adapted calibration | Pending authorization and exact launch checks | Not run. |
| COC-ORIG-PRONTO-S0 | Original full ProntoQA, seed 0 | Pending measured pilot | Not run; no reproduction score yet. |
| COC-EXT-L4 | Reduced-model extensions | Pending original anchor and measured re-estimate | Not run. |

For every new attempt record date/time, GPU type/count, environment and code SHA, pinned data and model revisions, seed and schedule, validation/model-selection rule, outputs/checkpoint hashes, cost and runtime, and completion/failure or resumption status. Link sanitized logs and immutable manifests.
