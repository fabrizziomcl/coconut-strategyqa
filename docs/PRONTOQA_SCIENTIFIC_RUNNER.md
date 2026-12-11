# 50-epoch GPT-2 ProntoQA scientific controller

This entry point is separate from the timing/calibration artifacts. See [verified run progress](PRONTOQA_RUN_STATUS.md) for the actual Modal training ledger and [the faithful-first gap audit](PRONTOQA_FAITHFUL_GAP_AUDIT.md) for protocol departures. An approval string in a CLI is not a spend control.

## Implementation and boundaries

- Native **single-device L4 adaptation** (not exact four-rank FSDP): pinned original GPT-2 and Meta code, original 50 epochs, one fresh AdamW each epoch, standard stage projection, 9,000 real train IDs with 70×128 + 40, all 200 dev greedy with exact parser, zero test reads. Frozen protocol includes exact runtime receipt, code file digest and explicit independent labels. Existing ordered pilot/checkpoint is rejected as ancestry. No mode reuses it.
- For each epoch, it calls pinned Hugging Face `Dataset.shuffle()` without passing a seed, on an IDs-only dataset, then builds four PyTorch `DistributedSampler` rank streams with seed zero and no `set_epoch()`, as the upstream order operations do. Single-device batches preserve equal rank-local means with microbatch active-target weighting. NumPy/host/CUDA RNG is persisted and restored; dev generation preserves RNG snapshot. The upstream full-feature mapping / dataset cache consumption is not verified bit-identical; capture golden full-feature shuffle/rank plans before a fidelity claim. Single-device microbatch padding and dropout trajectories differ from native FSDP.
- The local `Journal` binds every accepted epoch to prior receipt SHA, protocol SHA, deterministic stage, sample order SHA, checkpoint bytes hash, and complete dev results. If interrupted after a valid post-training marker, a new process loads that exact checkpoint and skips retraining, then finishes dev and writes an immutable receipt. Completed epochs never rescore. If failed mid-epoch before the checkpoint, reconstruct from the most recent durable epoch and replay that incomplete epoch from its start. If a checkpoint exists without a matching ready marker, fail closed for operator recovery; no orphan overwrite. AdamW full state is saved for evidence, but the next epoch resets it intentionally.
- The epoch receipts are accepted by `select_prontoqa_checkpoint.py`. That selector locks maximum dev exact with earliest tie. It still does not open the held-out split. The separate [held-out evaluator](PRONTOQA_HELDOUT_ONCE.md) has a local one-shot claim. Its provider deployment, original FSDP parity, dev teacher-forced loss/CoT EM reporting, and inference export are not verified. Cross-worker continuation was exercised for the first completed boundary of the active run; see the run ledger. A timeout limit in this CLI is cooperative only, not a billable wall-clock guard.

## Entry points

Freeze and inspect an immutable local run plan (stdout is its SHA-256):

```sh
python -IBS scripts/run_prontoqa_scientific_epochs.py freeze \
  --run-dir <new-private-directory> --data-dir <verified-train-dev-directory> \
  --receipt-sha <independently-pinned-runtime-ready-sha>
```

The distinct `train` mode requires approved exact runtime assets, expected protocol digest, absolute epoch target, positive work limit, offline settings (`HF_HUB_OFFLINE=1`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), and explicit local approval flag. It is **not** a Modal launcher or a licensed paid command. Run with `-IBS` to keep system site-packages off the startup path. A remote runner must additionally enforce external kill, provider scope and storage limits. Before starting, set `--retain-best-and-latest` only after confirming checkpoint lifecycle and provider retention. Local optional pruning retains latest and earliest best, so it never consumes an unbounded 50 full optimizer states. On a shared filesystem, replace/verify local flock and atomic hardlink behavior with a provider-reviewed one-shot compare-and-set and durable commit receipt.

After all 50 development receipts are committed, run the independent checkpoint selector. Do not supply test rows to the training or selection command. An eventual test-only worker must use fixed raw stage 8 (six effective latents) from the pinned ProntoQA evaluation config, not the winning training stage. It must consume exactly 800 records once only after an independent test lease; this controller intentionally does not implement that.

## Offline acceptance

Tested the actual `freeze` CLI on verified train/dev files in a directory without `test.json`. Training without separate inputs/approval is refused. Local tests drive a simulated interruption after an authentic journal checkpoint marker, reopen the journal, recover without retraining that epoch, emit all 50 compatible receipts, verify best/latest retention and pass through the independent selector. A fixture proving a protocol contract is not a real 50-epoch training run. Tests also compare rank interleave against a CPU Torch generator and verify replay of HF shuffle through restored NumPy RNG.
