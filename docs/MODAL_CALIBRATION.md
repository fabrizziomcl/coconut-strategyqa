# Bounded Modal calibration

Engineering only. This runs before any research training. It uses one NVIDIA L4 with 4 physical CPU cores and 16 GiB RAM, a default 25-minute worker deadline, no retries and a single dispatch lease. At the verified list rates the default compute is about $0.44 and the 90-minute provider cap is about $1.59 before ancillary costs; check total scope against the approved $2 ceiling. The provider deadline is a fail-safe, not a reason to extend an approved default run.

Use the dedicated private Modal Volume `coconut-small-artifacts`. Upload only the verified manifest and train/validation/test JSON under `/datasets/<data-id>/`; do not put raw data or trained weights in Git. Cross-check source hashes, split counts and deduplicated rows. Check authorization, billing capacity, and no other research run overlap before launching. A fresh path and an atomic project lease prevent replay.

```bash
modal run --detach --env main scripts/modal_prontoqa_pilot.py \
  --run-id <unique-run> --data-id <verified-data> --manifest-sha <signed-off-sha256> \
  --minutes 25 --micro-batch 16 --measured-steps 3 --authorized
```

Timed stage 0 and stage 6 use pinned Meta Coconut and GPT-2, fixed FP32 settings, physical batch 16 and effective batch 128. The later stage is timed with an engineering-only warm start, never used as a paper result. Check the committed report for measured VRAM, throughput and strict checkpoint/inference round trip before using any projection. Do not treat the pilot checkpoint as a trained result.

Validation before dispatch: 14 CPU tests passed and import checked against Modal SDK 1.2.4. The CUDA experiment has not yet been dispatched.
