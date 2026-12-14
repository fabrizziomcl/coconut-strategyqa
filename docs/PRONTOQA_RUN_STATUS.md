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

Snapshot checked on **2026-12-11 at 20:24 Lima (UTC−05)**. Seed 0 has
**24 of 50 epochs durably committed**. Both tranches ran on one NVIDIA L4.
The second resumed from the end of epoch 5 and exited after committing epoch
24. No training job was active at the check, and no test examples were read.

| Tranche | Epochs (1-based) | Wall time | Modal credits (USD) |
| --- | --- | ---: | ---: |
| First | 1–5 | 1 h 06 min | 1.17 |
| Second | 6–24 | 7 h 28 min | 7.88 |
| Scientific run to date | 1–24 | 8 h 34 min | 9.06 |

Costs are rounded from Modal's app-level billing records. The total is rounded
after summing unrounded values and excludes engineering and calibration runs.

| Epoch | Effective training latents | Dev exact match |
| --- | ---: | ---: |
| 10 | 1 | 199/200 |
| 11 | 2 | 144/200 |
| 15 | 2 | 196/200 |
| 20 | 3 | 195/200 |
| 21 | 4 | 174/200 |
| 22 | 4 | 199/200 |
| 23 | 4 | 200/200 |
| 24 | 4 | 200/200 |

Epoch 21 was the first epoch at four effective training latents. Dev accuracy
fell at that transition and recovered over the next two epochs. This single
trajectory does not establish why. Epoch 23 is the earliest best dev checkpoint
so far; **epoch 24** is the checkpoint for resuming training. Neither is a
final model selection. The dev measurements are not comparable to the paper's
held-out Table 1 result.

The third tranche targeted epochs 25–39 and resumed the same seed from the
verified epoch-24 boundary with the test split unmounted. Checkpoint selection
and held-out evaluation remain gated on all 50 complete epoch receipts.

## Third tranche: interrupted after epoch 30

Verified on **2026-12-12 at 11:51 Lima (UTC−05)**: epochs 25–30 are committed
on one L4. Epoch 30 committed at 02:48:21 Lima. During epoch 31 the runner
received `SIGTERM` (exit 143) at 03:22:36 Lima. The call returned a
single-writer claim error at 03:23:23 Lima; the original cause of the signal
is not established. No epoch-31 progress receipt or third-tranche terminal
receipt exists. The held-out test remains unread.

Modal app billing records US$4.11 for this attempt (about 3 h 54 min wall
clock from dispatch to the call error), and US$13.17 for scientific tranches
1–3 combined, excluding engineering and calibration. The epoch-30 index and
receipt matched their content hashes. Epoch 30 is the latest candidate for
resume; epoch 23 remains the provisional earliest best dev checkpoint.
Before dispatching again, verify the checkpoint and the old attempt's claim
and test that a single recovery worker resumes at epoch 31 without replaying
a committed epoch. A terminal boundary cannot be inferred from a partial run.

| Epoch | Effective training latents | Dev exact match | Mean newly generated token IDs (dev) |
| --- | ---: | ---: | ---: |
| 25 | 4 | 199/200 | 23.63 |
| 26 | 5 | 98/200 | 7.97 |
| 27 | 5 | 190/200 | 8.22 |
| 28 | 5 | 199/200 | 8.21 |
| 29 | 5 | 197/200 | 8.20 |
| 30 | 5 | 199/200 | 8.21 |

The first epoch at five latent steps was accompanied by a temporary drop in
development accuracy and fewer generated token IDs. The next epoch recovered
most of the accuracy without returning to the longer outputs. The final three
five-step epochs stayed at 197–199/200 with about 8.2 tokens on average.
This is one seed's development trajectory, not evidence for a held-out result.

## Recovery v2: resumed from epoch 30

Checked on **2026-12-12 at 20:13 Lima (UTC−05)**. The Modal CPU import and mount check passed before a single L4 worker resumed from epoch 30. Epochs 31–39 have committed snapshot indexes and receipts whose content hashes matched. Each receipt links to its predecessor, records 71 updates and scores 200 unique development examples. The recovery call returned successfully and the terminal receipt confirmed 39 committed epochs, resuming from epoch 30. The held-out test remains sealed.

| Epoch | Effective training latents | Dev exact match |
| --- | ---: | ---: |
| 31 | 6 | 126/200 |
| 32 | 6 | 134/200 |
| 33 | 6 | 195/200 |
| 34 | 6 | 199/200 |
| 35 | 6 | 200/200 |
| 36 | 6 | 199/200 |
| 37 | 6 | 200/200 |
| 38 | 6 | 200/200 |
| 39 | 6 | 200/200 |

Dev exact match returned to the epoch-30 level by epoch 34, after the first two epochs at six latent steps. Epoch 35 matched but did not replace epoch 23 under the earliest-epoch tie rule. These are intermediate development results from one seed. Epoch 39 committed at 19:56 Lima. The recovery cost US$6.05 in Modal credits and took about 5 h 44 min from dispatch to the last epoch commit. Ep. 39 is the checkpoint for the next segment; the remaining epochs 40–50 did not start.

## Final training tranche: epochs 40–50

Checked on **2026-12-13 at 14:28 Lima (UTC−05)**. The CPU check passed before one L4 worker resumed from the epoch-39 checkpoint. The content-addressed receipts for epochs 40 and 41 link to the preceding receipts and record 71 optimizer updates each. Both epochs scored 200/200 exact match on development data with six effective latent steps. The job was still active, with US$1.99 posted in provisional Modal charges. The held-out set remains sealed.

The 17:45 Lima check verified the epoch-47 snapshot and the linked receipts for epochs 45–47. All three scored 200/200 on development data with six latent steps. The final boundary had not been written. Provisional app usage was US$5.62; the held-out split remained sealed.

The 18:28 Lima check verified the epoch-48 snapshot and its receipt. Epoch 48 also scored 200/200 at six latent steps. Provisional app usage reached US$6.21. Two training epochs remained, and no test data was read.

## Training closeout: 50 committed epochs

Modal confirmed the segment-three call succeeded and epoch 50 committed at
**19:30:45 Lima on 2026-12-13**. The final tranche took about 7 h 05 min from
dispatch and used US$7.49 in credits (US$9.50 ceiling). Scientific training
apps total US$26.72, including the interrupted tranche and completed recovery
but excluding the startup-only attempt, engineering, calibration and storage.

The terminal index and boundary matched their SHA-256 digests. All 50
content-addressed epoch receipts were checked against the index and form an
unbroken chain rooted in the protocol digest. Each records 9,000 training
rows, 71 updates, 200 unique dev records, and no test access. Epochs 40–50
scored 200/200 except epochs 43 and 49 (199/200 each).

The registered maximum-dev-accuracy, earliest-epoch rule nominates **epoch
23** (200/200 at four effective latent steps), not the epoch-50 checkpoint
(200/200 at six). These development measurements use the curriculum's
latent-step counts. The planned test protocol is separately fixed at six
latent steps. The selected checkpoint matches the digest previously verified
at recovery; no weights were downloaded in this closeout. Before scoring,
verify the checkpoint bytes again and materialize the immutable selection
and protocol. The 800-example test remains sealed. These dev results do not
establish replication of Table 1.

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
