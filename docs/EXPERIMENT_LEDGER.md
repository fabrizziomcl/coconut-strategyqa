# Experiment ledger

An engineering check is not evidence that the paper has replicated. See the [original target and budget](ORIGINAL_REPLICATION_BUDGET.md) and [registered protocol](PROTOCOL_REGISTRATION.md).

| ID | Classification | Evidence | Result |
|---|---|---|---|
| COC-ENG-CPU-01 | Synthetic CPU reference | [Commands, environment and measurements](CPU_SMOKE.md) | 10 unit/CLI tests passed; end-to-end explicit/latent training, gradients, and exact fresh-process reload passed. |
| COC-ORIG-A100-PILOT | Original recipe calibration | Pending authorization and exact launch checks | Not run. |
| COC-ORIG-PRONTO-S0 | Original full ProntoQA, seed 0 | Pending measured pilot | Not run; no reproduction score yet. |
| COC-EXT-L4 | Reduced-model extensions | Pending original anchor and measured re-estimate | Not run. |

For every new attempt record date/time, GPU type/count, environment and code SHA, pinned data and model revisions, seed and schedule, validation/model-selection rule, outputs/checkpoint hashes, cost and runtime, and completion/failure or resumption status. Link sanitized logs and immutable manifests.
