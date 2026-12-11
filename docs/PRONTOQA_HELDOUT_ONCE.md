# Held-out ProntoQA evaluation after frozen scientific selection

The test-only command is deliberately separate from training and development checkpoint selection. It was tested only with **synthetic held-out rows**. No real held-out path was used in this acceptance, no dispatch occurred, and the calibration artifacts were not touched.

## Local gate

```sh
python -IBS scripts/test_prontoqa_heldout_once.py check \
  --run-dir <private-completed-run> --data-dir <sealed-test-directory> \
  --protocol-sha <precommitted-protocol-sha> --selection-sha <externally-approved-selection-sha>
```

`check` reads protocol, frozen selection, chained 50 immutable epoch receipts, selected checkpoint bytes and test manifest digest. It never reads test.json, never recomputes the winner and never starts the model. It rejects an alternate epoch or pathname, changed receipts/checkpoint, invalid manifest, or a selection not locked before any test samples were read.

The separately approved `evaluate` mode adds explicit `--assets`, `--receipt-sha`, `--device`, `--authorization approved-single-heldout-evaluation`, and offline settings. It must use the identical frozen runtime receipt; any selected checkpoint bytes are verified again before strict model load. Local checkout must be isolated and invoke with `-IBS` as above. No model/test compute was authorized or performed here.

1. Atomically create exclusive `test-once.claim.json` in the canonical run folder **before** loading an executor or reading test.json. The claim remains permanently after success, failure, interruption, or even a crash before test access.
2. Verify the actual held-out file hash against the original pinned manifest/selection and require 800 unique stable normalized IDs. Score exactly those 800 rows once using **raw stage 8 / cap six** prompts, greedy batch one, up to 128 new generated tokens, and the pinned exact string parser. The selected training epoch does not change the test prompt stage. Test exact match and mean returned new-token length are documented; no second pass or reselection.
3. Atomically write `test-once.result.json` with full predictions and digest only after all 800 are accounted for. On a handled failure, write `test-once.failed.json` with cause class and partial count but **no partial predictions**. A hard crash can leave just the claim; that is incomplete and fails closed. Never delete the claim to retry. Do not call a price/budget controller or publish from this script.

## Remaining gates

Local atomic hardlink publication is not a proven cross-host Modal Volume or distributed lease. Future provider deployment must use independent compare-and-set and a durable claim checked before the test split is accessible, never mount test during training, add external CPU/GPU/time/budget limits, and demonstrate private checkpoint and result durability. Treat a forked/swapped run directory as a different trust boundary; code does not claim protection against an operator copying a run or corrupting private storage. Keep raw test rows, predictions and checkpoint private. CUDA/path compatibility remains unverified; the current adapter consumes the single-device scientific checkpoint format and is not the upstream four-rank FSDP evaluation runner. No official 800-example result exists from this change.
