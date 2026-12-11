# GPT-2 / ProntoQA faithful-first implementation audit

**Scope:** one full original Coconut arm, from the frozen base GPT-2, 50 epochs. The ordered stage-zero engineering calibration is timing evidence only and is not a scientific start checkpoint. No paid compute, Modal interaction, publication or test scoring was part of this audit.

## Pinned upstream rules

The audit uses local Git objects at `27273cb8cca4bb763c041a63b036d0c3b7cbbb48` for `args/prontoqa_coconut.yaml`, `dataset.py`, `run.py`, README, and `args/prontoqa_coconut_eval.yaml`.

- The YAML specifies GPT-2 without a warm-start checkpoint, seed 0, FP32, AdamW (1e-4, weight decay 0.01), 50 epochs, five per stage, maximum six latent positions, one thought per removed step. The pinned training loop reconstructs AdamW **every epoch**, not only upon stage transitions. Raw stages 0–9 map to 0–6 latent positions; at raw stage >6 all explicit proof steps are dropped. Model weights continue across epochs.
- Upstream rank zero maps then calls Hugging Face `Dataset.shuffle()` anew **without an explicit seed**; the pinned runner then constructs `DistributedSampler(shuffle=True)` every epoch and does not call `set_epoch`. Do not substitute an epoch-seeded sampler, stable-ID hash sort, raw source order, or assume the rank sampler alone generates epoch variation. A faithful runner must pin Python/NumPy/datasets/PyTorch versions, capture the actual shuffled permutation and sampler rank/group ordering, and verify golden rank batches by instrumenting upstream. Any raw sample ordering departure must be labeled.
- Four ranks receive 2,250 train samples each, batch size 32 → 70 full groups plus a final four ×10, one update per group (3,550 total). The objective averages four rank-local token means. In single-device emulation, split a logical rank only with active-label weighted sublosses, then equal rank weights; this does not reproduce rank dropout streams, RNG, FSDP collective arithmetic, collator alignment across different microbatch compositions, hardware or timing. Classified as adaptation, not the primary faithful branch unless evidence justifies equivalence.
- Development uses the current training stage, 200 held-out rows, exact answer parsing after last `#`, comma removal and trim, batch-one greedy up to 128 tokens. The README recommends the highest validation accuracy; earliest epoch on ties is our predeclared deterministic rule. The README ProntoQA paragraph links the ProsQA eval command by mistake; pinned actual ProntoQA eval YAML points to test and fixes scheduled stage 8 via `resume: 40`: six latent positions independently of the selected training epoch. An early-stage checkpoint therefore still receives the fixed stage-eight test prompt if selected. This preserves pinned primary protocol, not a post hoc max-stage choice. Report selected checkpoint hash, selected training epoch, test configuration and both exact denominators.

## Historical pre-launch readiness and acceptance checks

This is the pre-launch audit. For completed gates and current limitations,
read the [dated run report](PRONTOQA_RUN_STATUS.md).

| Layer | Present | Required before a scientific launch |
|---|---|---|
| Data | Verified regenerated 9,000/200/800 manifest and official-source step harmonization | Immutable split mounts (train/dev only for training; withhold test bytes operationally), declare regenerated provenance |
| Model | Pinned real GPT-2/Meta training and restore proved on two tiny CPU samples; runtime overlay and isolated ordered stage-zero launcher | Start scientific run from original GPT-2 weights hash, separate scientific namespace, confirm four-rank environment or preapproved emulation label |
| Curriculum | 50-epoch registry and offline tiny orchestration | Real 50-epoch CLI with audited RNG/order schedule and upstream-compatible logical rank collator behavior; prove first epoch and transition 4→5 (zero-indexed) |
| Resume | Genuine CPU nonempty AdamW/RNG exact replay; isolated engineering GPU mechanisms | Durable epoch/rolling manifest with CUDA/per-rank RNG, optimizer reset after completed transition, sampler/cursor, deduped dev receipt commit, immutable selected-inference artifact, fresh-container mid-epoch/transition parity and private retention. Retain only rolling state and current best plus any predeclared boundary checkpoints; keep receipts for all 50 epochs. |
| Selection | New offline selector and immutable SHA-indexed selection receipt | Have the real runner emit the exact journal schema with per-epoch contents, independent sample-order digest and evidence backed by real files; require 50/50 dev receipts before any test worker |
| Final test | Pinned protocol known; selector reserves test digest without reading split | New isolated test-only executor must pin selection receipt and checkpoint digest, acquire external one-shot compare-and-set lease, then validate/open precisely 800 test rows once (never reselect checkpoint). Failed/incomplete test is reported as such; no automatic rerun or hidden access. |
| Billability | Previously bounded calibration design | New independent budget/approval; full epoch data on actual hardware, staged IO and fail-safe provider policy; no ability to infer a fixed full-training cost from an engineering stage-zero run |

### New offline selector

`python scripts/select_prontoqa_checkpoint.py --run-dir <private-run> --data-dir <verified-train-dev> --protocol-sha <precommitted-file-sha>`

It validates the immutable `protocol.json` pin, all 50 zero-indexed/stage-accurate epoch receipts chained by preceding file SHA, exact unique dev IDs and recomputed accuracy, and the real selected checkpoint bytes before atomically writing (never overwriting) `selection.json`. Test SHA is copied from the already pinned manifest, no test file opened. Epoch logs belong at `epochs/epoch-NNN.json`, candidate weights at `checkpoints/epoch-NNN.pt`; complete schema is explicit in `verified_plan`/`pick`. This is a trusted-runner receipt consumer, not proof that metadata corresponds to actual GPU execution; independent provenance review remains necessary. POSIX/NTFS atomic hardlink creation works locally; test the actual remote filesystem or use its compare-and-set mechanism instead before launch. The next focused implementation should emit epoch receipts from a pinned scientific runner and add a distinct test-only executor and one-shot lease. Current selector never grants compute authority and never opens test data.
