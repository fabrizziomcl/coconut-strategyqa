# GPT-2 Coconut on ProntoQA: protocol and run status

This is a **personal replication and extension**, not an ML Intern submission.
The target is Table 1 of [Coconut v4](https://arxiv.org/abs/2412.06769v4).
The upstream recipe is pinned to [Meta's reference revision](https://github.com/facebookresearch/coconut/tree/27273cb8cca4bb763c041a63b036d0c3b7cbbb48).

| Item | This run |
| --- | --- |
| Base model | [GPT-2 small at 607a30d](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e); snapshot hashes are enforced by the runner |
| Dataset | Regenerated ProntoQA; 9,000 train / 200 dev / 800 sealed test |
| Training | Seed 0, 50 epochs, AdamW reset each epoch, 71 updates per epoch |
| Hardware | One Modal NVIDIA L4; four logical rank-local batches, not four-device FSDP |
| Checkpoint selection | Best dev exact match, earliest epoch breaks ties; select only after all 50 receipts |
| Held-out evaluation | Separate one-shot evaluator, raw curriculum stage 8 (six effective latents), greedy batch 1, at most 128 new tokens |

## Verified progress

Snapshot checked on **2026-12-11 at 15:44 Lima**. Epochs 1–5 completed; the second
tranche resumed the same seed at epoch 6 and targets epoch 24. The latest
verified durable checkpoint was epoch 15, recorded at 15:36 Lima. No test
examples were read. The first tranche used US$1.17 in Modal credits;
second-tranche cost is not a final number.

| Epoch | Effective training latents | Dev exact match | Mean newly generated token IDs (dev) |
| --- | ---: | ---: | ---: |
| 10 | 1 | 199/200 | 75.2 |
| 11 | 2 | 144/200 | 57.9 |
| 15 | 2 | 196/200 | 58.2 |

These are intermediate **dev** measurements, not the paper's held-out
accuracy or token count. The drop coincides with a curriculum change;
it does not establish a causal explanation or the final quality. Do not
quote these values as a reproduced Table 1 result.

## Run locally or adapt to a provider

- [Data provenance](PRONTOQA_DATA_PROVENANCE.md) and
  [faithful-first audit](PRONTOQA_FAITHFUL_GAP_AUDIT.md).
- [Scientific runner and entry points](PRONTOQA_SCIENTIFIC_RUNNER.md).
  The checked-in runner, lockfiles, checkpoint journal, and provider-neutral
  bridge are the portable code. The original one-off Modal dispatch scripts and
  machine-specific mounts are not portable entry points and are not included.
- Segment boundaries (zero-based half-open): `[0,5)`, `[5,24)`, `[24,39)`,
  `[39,50)`. Check the live boundary receipt, protocol hash, retained checkpoint
  hashes and single-writer lease before resuming. A completed epoch is not replayed.
  No automatic dispatch is configured in this repo.
- CPU-only checks (run from the repository root in an environment with the pinned dependencies):

  ```sh
  PYTHONPATH=scripts:src:tests python -m unittest test_prontoqa_provider_bridge test_prontoqa_scientific_epochs test_prontoqa_model_selection test_heldout_prontoqa_once
  ```

- [Held-out gate](PRONTOQA_HELDOUT_ONCE.md). The test stays separate from training;
  the test-only provider deployment still needs validation.
- [Hugging Face artifact index](huggingface/ARTIFACT_INDEX.md).
