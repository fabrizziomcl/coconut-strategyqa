# Coconut on small models: reproduction and continuation plan

Status: protocol and budget proposal; no paid jobs launched. Reviewed 2026-12-09.

**Execution order superseded by the [original-replication decision](ORIGINAL_REPLICATION_BUDGET.md):** run the full original GPT-2 / ProntoQA recipe first, after engineering and calibration; the reduced sequence and estimates below are subsequent extensions.
Personal replication and extension; independent of ML Intern.

## Research question and scope

Can an independently checked implementation reproduce Coconut's **training mechanism** with small decoder-only models, and does it improve accuracy or efficiency over matched controls? Distinguish three tracks: (1) a reduced-scale GPT-2 / ProntoQA anchor against the published implementation; (2) an architecture transfer to SmolLM2 and Qwen3 on the same benchmark; (3) an optional small independent deduction task. Only the original data, GPT-2, full schedule, seeds and comparability checks can support a direct Table 1 replication. No result from StrategyQA or a compressed curriculum substitutes for that.

- Paper: [Hao et al., arXiv:2412.06769v4](https://arxiv.org/html/2412.06769v4), §§3–5, Appendix A and Table 1.
- Official implementation: [facebookresearch/coconut @ 27273cb8cca4bb763c041a63b036d0c3b7cbbb48](https://github.com/facebookresearch/coconut/tree/27273cb8cca4bb763c041a63b036d0c3b7cbbb48), [ProntoQA train config](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/args/prontoqa_coconut.yaml), original [data generator @ f0145b867b3c106285ec9ea1941a3f6eb7c6162d](https://github.com/asaparov/prontoqa/tree/f0145b867b3c106285ec9ea1941a3f6eb7c6162d).
- Existing adaptation: [coconut-strategyqa @ 8cd453c](https://github.com/fabrizziomcl/coconut-strategyqa/tree/8cd453c05130a81d1f4fde577ddad1ade5b51dbe). Keep historical logs separate; the old distributed evaluation counted 230 for 229 StrategyQA rows. The existing quantized path also loads into the base before wrapping, while saving wrapper-keyed weights. Neither issue should carry into the new runner.

In ProntoQA, published Coconut reached **99.8% / 9.0 tokens**, versus **98.8% / 92.5** for CoT and **93.8% / 3.0** for No-CoT. The no-thought control reached **99.9%**, so accuracy there does not establish that latent thoughts beat the strongest control. ProsQA is a later harder original benchmark (published Coconut 97.0%, CoT 77.5%, iCoT 98.2%), not part of this budget.

## Models and compatibility
| Role | Base model | Rationale |
|---|---|---|
| Reference | [GPT-2](https://huggingface.co/openai-community/gpt2), nominal 124M | Existing architecture and official code path. |
| First transfer | [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | Smallest SmolLM2 base; near GPT-2 in size, not smaller than GPT-2. |
| Second transfer | [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | Small recent verified standard text-only base; use the base, not the post-trained thinking checkpoint. |
| Optional separate port | [Qwen3.5-0.8B-Base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base) | Newer compact option with hybrid attention/state and a multimodal wrapper; not a drop-in replacement for legacy KV slicing. Qwen2.5-0.5B is smaller but older. |

Pin model and tokenizer revisions, dataset hashes and the lockfile before measuring. Keep the original GPT-2 environment separate from the adapter environment (Qwen3 requires a newer Transformers API). Start full fine-tuning in BF16 on L4, with microbatching/accumulation and activation checkpointing if needed; keep precision and optimization regime fixed among arms on each backbone. Prefer one common hardware type. If Qwen does not fit or is too slow, recalibrate or stop; do not silently substitute 4-bit LoRA. LoRA/4-bit later is an efficiency ablation only, with the same adaptation recipe on all its arms.

Implement a short, no-cache correctness reference first, then incremental caching by tested architecture. A latent thought must feed the preceding final hidden state back through `inputs_embeds`, stay in the gradient graph during training and be bounded by dedicated markers. Validate token IDs and embedding/output ranges and save the augmented tokenizer; check target shifting and masking, gradients through at least two thoughts, padding/positions, no-cache versus optimized logits with dtype-aware tolerances, batch versus single generation, correct dataset row counts and checkpoint round-trip in a fresh process. Test saving and loading both ordinary and wrapped states; prefer explicit manifest plus model/wrapper state. No paid training until CPU checks pass.

## Experimental sequence
1. **Smoke and calibration.** A tiny CPU fixture and a short Colab run first if available. Modal pilot is one L4, 1–2 GPU-hours in aggregate at most, with 100–300 real optimizer steps across representative long/short batches plus generation, eval and checkpoint round-trip. Save steps/s, padded tokens/s, peak VRAM, validation cost and checkpoint I/O. Rebudget before main runs; stop on failure or if projected time exceeds the ceiling.
2. **Reduced ProntoQA mechanism anchor.** Generate official five-hop examples and reproduce documented preprocessing, then freeze a 2,000-train / 200-validation / 400-test subset sampled from their respective splits. Preserve data IDs, stratify labels and check proof validity and overlap. Start with a shorter curriculum (stage 0 through 6, two epochs per stage, one thought per replaced step, no test-driven tuning). Published recipe uses five epochs/stage and runs to 50 epochs; reducing examples and stages' dwell time is a material deviation. Report as a mechanism check, not Table 1 parity.
3. **Transfer.** Run SmolLM and then Qwen on the same frozen split if the earlier gates pass. Core minimum per backbone: CoT, No-CoT, Coconut and matched-curriculum no-thought. Reuse the measured CoT stage-0 initialization where specified; report actual shared compute and independent per-arm compute. Report optimizer steps, examples, padding, VRAM and runtime. Start one seed per model; prioritize repeating the strongest within-backbone comparison, not broad sweeps. A confirmatory accuracy claim requires paired repeats; budget optional.
4. **Small separate dataset, after the core.** [ProofWriter](https://aclanthology.org/2021.findings-acl.317/): target 1,200 train / 200 validation / 400 test at proof depths 1–3, with proved entailment and proved negation (exclude unknown rather than fabricate proof steps). Convert each verified proof DAG into stable topological steps and retain source IDs; check data terms before redistribution. Keep all questions from a theory in one source split, balance label/depth, include a majority baseline, and optionally hold out depth 4–5 as a separate extrapolation test. Never tune on held-out tasks. Keep legacy StrategyQA and latent-search extensions secondary until the primary comparison is sound.

## Evaluation and acceptance
Select checkpoints using only validation accuracy. Evaluate greedy answers with both an upstream-protocol score (when possible) and a separately labeled deduplicated exact/normalized answer score. Write one per-example record keyed by stable dataset ID, including raw answer, parse status, expected answer, visible tokens, latent steps and run ID; reject padded duplicates rather than counting them as extra examples. Compare per-backbone correctness and paired uncertainty; add per-depth and error-type breakdowns. Record peak VRAM and batch-1 median/p95 latency on the same GPU with warmup and synchronization; count visible generated tokens, latent forward passes and wall time separately. A reduced run supports portability only after determinism/round-trip checks and a usable comparison; no blanket win if accuracy and speed disagree, or if validation and test have been mixed.

## Durable checkpoints and inference artifacts
Use a dedicated Modal Volume (proposed `coconut-small-artifacts`), not the container filesystem or PFM storage. Per run commit at every curriculum transition and at least every 30 minutes; keep latest resumable state, one stage-boundary checkpoint per completed stage while needed, and best-by-validation; verify from a fresh container and rotate temporary copies only after verification. Save optimizer, scheduler, precision scaler if used, RNG, seed, sampler epoch/position (or explicitly resume at the saved epoch boundary), model state, tokenizer, config/revisions, split IDs and metrics. Use an atomic manifest and checksums; record interruption and continuation in the ledger. Keep secrets out of GitHub, logs and model cards.

Proposed **private Hugging Face model repo**: `fabrizziomcl/coconut-small-checkpoints` (not yet created). Export milestone inference artifacts only: CoT initialization and best/final validated weights in safetensors, tokenizer with markers, adapter + pinned base if relevant, wrapper/config, readme/model card, and a pinned inference example. Reload by HF commit in a fresh container before calling an export usable. Keep optimizer/RNG and raw logs in Modal; don't duplicate full resumable checkpoints in HF. Target <10 GB HF and ~20–40 GiB peak Modal, inspect account quotas first, no new subscription or public sharing. See [Hub storage limits](https://huggingface.co/docs/hub/en/storage-limits) and [Modal Volumes](https://modal.com/docs/guide/volumes).

## Documentation and artifact release

This is an independent personal research project, not an ML Intern or hackathon entry. The GitHub repository is the canonical scientific record, in English Markdown. Hugging Face is for versioned artifacts and their corresponding cards, not a substitute for the methods or run ledger. Keep code, prose, and cards in sync at exact Git and Hub revisions.

| Location | Required contents |
|---|---|
| GitHub README | Abstract, research question, project status, attribution to Coconut, quickstart commands for a smoke check and real benchmark, expected outputs, index to protocol, evidence, and cards. |
| GitHub methods/report | Paper-style introduction and related work, published baselines and citation, original protocol vs. deviations, architecture and latent recurrence, data/proof conversion, splits, curriculum, controls, evaluation, seed-level results and uncertainty, limitations, conclusion and reproducibility appendix. Write reported, measured, and proposed results separately. |
| GitHub experiment ledger | One entry per attempt, including failures, with exact code/model/data revisions, launch config, seed, environment, hardware, wall time and cost, checkpoint lineage, logs, metric definitions, result files and stage outcomes. Preserve config and manifest with every run. |
| Hugging Face model card | Base model and exact revision, license, tags and language metadata as applicable, training and intended use, limitations, evaluation protocol/results, checkpoint type and provenance, tokenizer and latent markers, required Coconut wrapper and tested inference example. Link the GitHub methods and precise variant/seed/revision. |
| Hugging Face dataset card (only if terms permit a release) | Source and version, license and attribution, schema with examples, proof-linearization rules, split/grouping/deduplication, counts by label and depth, intended uses, limitations, and versioned preprocessing. If redistribution is not permitted, provide only the fetch/prepare procedure and a split/hash manifest. |

Before handoff, run the documented startup and inference examples against pinned revisions in a clean environment; verify that reported tables match the run manifests and that links resolve for their intended audience. Keep HF artifacts private at first. Do not expose raw logs, secrets, or private data. Public release of weights/data is a separate decision.

## Modal cost, gross estimate before credits
One L4, 4 physical cores, 16 GiB, sequential. [Modal public list rates, checked 2026-12-09](https://modal.com/pricing): GPU $0.7416/h, CPU $0.18864/h, RAM $0.127872/h; **$1.058112/h** at those allocations. Calibration is required; these are planning ranges, not measured throughput.

| Work | L4 GPU-hours | Gross USD |
|---|---:|---:|
| Smoke, calibration, one bounded debugging allowance | 1–2 | 1.06–2.12 |
| GPT-2 reduced reference | 3–5 | 3.17–5.29 |
| SmolLM2, core controls | 5–8 | 5.29–8.46 |
| Qwen3, core controls | 7–12 | 7.41–12.70 |
| Held-out scoring, timing and fresh inference checks | 2–3 | 2.12–3.17 |
| **Core total** | **18–30** | **19.05–31.74** |
| Optional ProofWriter on one passing backbone | +8–16 | +8.46–16.93 |

Recommend approving **pilot only first: $3 credits, one L4, stop at 2 GPU-hours or the first failed gate**. Then decide whether to authorize the core at a **$35 gross ceiling**, maximum 32 L4 GPU-hours and a small I/O reserve. No overlap, automatic retries or use of another project's budget. Remaining provider/storage charges are not assumed zero: the Modal volume is generally included within its listed allowance, otherwise $0.09/GiB-month; egress may cost $0.04/GiB before allowances; running inference later is separate. This excludes an exact full 4×A100-80GB reproduction; on current list rates the four GPUs alone cost ~$10.76 per wall-hour, and total runtime must be measured. Do not mix the two estimates.
