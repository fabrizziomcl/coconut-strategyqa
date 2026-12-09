# Original Coconut replication first: scope and Modal budget

This decision supersedes the reduced-GPT-2-first ordering in the initial small-model proposal. **First scientific experiment: original GPT-2 and full ProntoQA, with the official training budget.** Tiny CPU and short GPU calibration are engineering checks, not substitutes for the original recipe. Small-model transfer and new data follow after this anchor is interpreted.

## Original: cheapest published task

[Table 3](https://arxiv.org/html/2412.06769v4#A3) gives ProntoQA 9,000 train / 200 validation / 800 test, versus 17,886 train for ProsQA and 385,620 augmented train for GSM8K. The first target is one preregistered seed from the [pinned official ProntoQA configuration](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/args/prontoqa_coconut.yaml): GPT-2 small (124M nominal), no preloaded CoT checkpoint, 50 epochs, five epochs per stage, stages 0–6 then final stage, one continuous thought per removed step, LR 1e-4, optimizer reset on stage changes, batch 32 per GPU, one accumulation step, BF16 disabled. Keep the exact four A100 80 GB arrangement for the primary fidelity run; use the pinned evaluation config, greedy decode, choose by validation, and document regenerated data provenance (generator/options/RNG/split/hash). Keep a separate deduplicated diagnostic metric when it differs from the paper-compatible score. Retain best by validation and final weights plus stage-boundary resumable state.

Published Coconut reference: 99.8% ± 0.2 and 9.0 tokens. Also report CoT (98.8%, 92.5 tokens) and No-CoT (93.8%, 3.0 tokens) as published reference rows; to call the comparison replicated, independently rerun stated controls with predeclared settings and seeds. The one-seed result only checks closeness, not variability. Report observed differences in percentage points, exact numerator/denominator and visible token count, and compare Appendix B latencies separately. Do not claim exact replication when preprocessing, configs, checkpoints or seed definitions differ.

## Cost model

[Modal price sheet](https://modal.com/pricing), checked 2026-12-09: 4 × A100-80GB + 4 physical CPU + 16 GiB = **US$11.07/hour of elapsed job time** ($10.76 GPU alone; $0.32 CPU/RAM at that allocation). CPU/RAM are costing assumptions to verify at pilot, not a measured resource requirement. 1 × L4 + 4 CPU + 16 GiB = **US$1.06/hour**. Gross before credits; no other project's budget applies.

| Milestone | Elapsed time | GPU-hours | Incremental USD, gross |
|---|---:|---:|---:|
| Original calibration: same 4 × A100, sample stage 0 and late stage | 0.2–0.4 h | 0.8–1.6 | 2–5 |
| ProntoQA original Coconut, one seed, checkpoint + official eval | 1.5–4.3 h | 6–17.2 | 17–48 |
| **Original entry point including calibration** | **1.7–4.7 h** | **6.8–18.8** | **19–53** |
| Original ProntoQA three-arm comparison (Coconut + CoT + No-CoT), one seed each, including calibration | ~5–14 h sequential | ~20–56 | **55–155 total** |
| Extensions: reduced GPT-2 bridge, SmolLM2 and Qwen3 with matched controls, short L4 pilots and evaluation | 18–30 h sequential | 18–30 | **19–32 additional** |
| Optional ProofWriter on one passing backbone | 8–16 h sequential | 8–16 | **8–17 additional** |

Basis: 50 × ceil(9000 / 128) = 3,550 optimizer steps. Scenario: 1–3 seconds per step plus ~0.5–1.3 hours for validation, checkpoint I/O, startup and final evaluation. The band is not a GPU measurement. Before scaling, record measured steps/second and evaluation throughput by curriculum stage, data/token counts, peak VRAM and actual pricing. No uncapped runs or unattended retries. The comparable two extra controls are provisional until their exact recipe and throughput are pinned.

**Not the entire paper:** the single original Coconut row over all three datasets is roughly 161,000 steps if GSM8K uses the released 25+25-stage-0-plus-Coconut epochs and batch 128, and each logical benchmark uses 50; that is a scenario of ~45–135 elapsed training hours / ~180–540 GPU-hours / ~US$500–1,500 before validation/storage and before controls, ablations or multiple seeds. GSM8K and ProsQA may have different throughput; this is an order-of-magnitude scenario, not a spending proposal or an estimate for all paper experiments. Price the complete Table 1 / appendices only after identifying original per-row recipes and measuring each workload. The strict small entry point is ProntoQA.

**Recommended authorization:** calibration only; four A100-80GB, at most 24 minutes elapsed, up to US$5 gross/credits, no more than one launch, stop on an environment, forward/eval or checkpoint gate failure. Requote from real timings before committing to all 50 epochs or any extension. Storage/checkpoint plan is in [the main plan](COCONUT_SMALL_MODELS_PLAN.md). No paid job has been launched for this project.


## Cost-optimized primary option: one L4

The narrower scope is one GPT-2 Coconut arm on full original ProntoQA, the two small-model extensions, and ProofWriter on one backbone. With the previous four-A100 reference it sums to $46–102. Prefer benchmarking **one 24 GB L4** first. Keep the original model, dataset, 50 epochs, curriculum, LR, validation-selection rule and effective batch 128. Start at physical batch 16 × 8 accumulation (or 8 × 16 if memory requires). Leave BF16 disabled initially to match the upstream configuration; record actual precision/TF32 settings. Audit gradient-accumulation normalization, epoch-tail batches and optimizer-step count before comparing. Single-device hardware and microbatching are deviations: label this a configuration-matched replication, not an exact systems reproduction. Preserve the four-A100 setup only as an optional comparator.

At the same 4 CPU / 16 GiB, estimate $1.058/h L4, $0.857/h T4, $1.307/h A10. A T4 is cheaper per completed step only at >=81% of L4 throughput and needs to fit 16 GB; it lacks native BF16. An A10 must provide >23% more throughput than L4 at equal settings to pay for itself. Keep one GPU family unless real same-settings measurements or memory suggest otherwise. Measure early and late curriculum steps, time per effective optimizer step, max VRAM, eval and checkpoint I/O. Prefer the lowest projected total cost among the feasible configurations, not the lowest sticker hourly rate. See [rates](https://modal.com/pricing) and [NVIDIA hardware comparison](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf#page=40).

Budget scenario, not a timing measurement: 3,550 optimizer steps at 4–12 s on L4 plus ~1 h validation/I/O gives ~5–13 h ($5–14), plus up to $2 for L4 calibration. Extensions ($19–32) and ProofWriter ($8–17) give **~$34–65 gross all in**, roughly **32–61 GPU-hours** sequential including calibration. Prevent a silent budget change; requote from real timing if outside that band. Do not launch until official ProntoQA source/hash and checkpoint gates are closed and new compute is approved. No new benchmark was run to produce this quote.
