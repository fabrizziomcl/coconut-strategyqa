# Bounded Modal calibration

Historical small pilot design, not a launch instruction for the current study. A later full-data stage-zero calibration was completed separately; see the [experiment ledger](EXPERIMENT_LEDGER.md). The small pilot described below is engineering-only. It uses one NVIDIA L4 with 4 physical CPU cores and 16 GiB RAM, a default 25-minute worker deadline, no retries and a single dispatch lease. At the verified list rates the default compute is about $0.44 and the 35-minute provider cap is about $0.62 before ancillary costs; check total scope against the approved $2 ceiling. The provider deadline is a fail-safe, not a reason to extend an approved default run.

Use the dedicated private Modal Volume `coconut-small-artifacts`. Upload only the verified manifest and train/validation/test JSON under `/datasets/<data-id>/`; do not put raw data or trained weights in Git. Cross-check source hashes, split counts and deduplicated rows. Check authorization, billing capacity, and no other research run overlap before launching. A fresh path and an atomic project lease prevent replay.

```bash
modal run --detach --env main scripts/modal_prontoqa_pilot.py \
  --run-id <unique-run> --data-id <verified-data> --manifest-sha <signed-off-sha256> \
  --minutes 25 --micro-batch 16 --measured-steps 3 --authorized
```

Timed stage 0 and stage 6 use pinned Meta Coconut and GPT-2, fixed FP32 settings, physical batch 16 and effective batch 128. The later stage is timed with an engineering-only warm start, never used as a paper result. Check the committed report for measured VRAM, throughput and strict checkpoint/inference round trip before using any projection. Do not treat the pilot checkpoint as a trained result.

Validation before dispatch: 16 CPU tests passed and import checked against Modal SDK 1.2.4. This describes the acceptance status of the historical pilot design, not the status of the ongoing scientific seed.


## Official Modal documentation check

- [Detached Apps](https://modal.com/docs/guide/apps): submit one `spawn()` with `modal run --detach`. Capture the function-call and app IDs. A clean local CLI exit is not proof that the remote job finished.
- [Timeouts](https://modal.com/docs/guide/timeouts) and [preemption](https://modal.com/docs/guide/preemption): the timeout is per attempt; provider preemption can restart a GPU function even if configured retries are disabled. The remote worker now holds a separate persistent execution claim and refuses to start the subprocess again on the same run ID. A restarted container can still incur small overhead; the claim is not a billing cap.
- [Volumes](https://modal.com/docs/guide/volumes): commit explicitly after meaningful output, verify from outside the writer and use separate run paths. Do not treat a final file as durable until it is visible and checksum-verified. 
- [Budgets](https://modal.com/docs/guide/budgets), [resources](https://modal.com/docs/guide/resources), [rates](https://modal.com/pricing): CPU and memory limits are fixed in the decorator. The $0.62 calculation is for priced GPU/CPU/RAM during a 35-minute execution, not an invoice guarantee. Check credits and ancillary storage/build costs before launch; do not edit shared workspace limits.
- [ProntoQA provenance](PRONTOQA_DATA_PROVENANCE.md): full-size ordered export passed the existing data gate; manifest SHA-256 `96bb0b10bbf9e3f56757002ce37770467428f480cc59634ce5c464debd63f282`. Raw training data and weights are excluded from Git.
