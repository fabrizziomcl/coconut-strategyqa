# Coconut: independent reproduction and small-model extension

**Protocol status:** frozen decision record for the engineering milestone. The [original ProntoQA ordering and budget](ORIGINAL_REPLICATION_BUDGET.md) take precedence over reduced extensions. This is a personal research project, not a challenge submission. The full experimental protocol and priced stages are in [COCONUT_SMALL_MODELS_PLAN.md](COCONUT_SMALL_MODELS_PLAN.md).

## Fixed sources

- [Paper, v4](https://arxiv.org/html/2412.06769v4); [original code](https://github.com/facebookresearch/coconut/tree/27273cb8cca4bb763c041a63b036d0c3b7cbbb48), SHA `27273cb8cca4bb763c041a63b036d0c3b7cbbb48`.
- Generation source: [ProntoQA generator](https://github.com/asaparov/prontoqa/tree/f0145b867b3c106285ec9ea1941a3f6eb7c6162d), SHA `f0145b867b3c106285ec9ea1941a3f6eb7c6162d`. Use the upstream ProntoQA preprocessor and `args/prontoqa_coconut_eval.yaml` rather than the ProsQA evaluation link in the upstream README.
- [GPT-2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e), [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2), [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd). Revisions verified against model metadata; weights were not trained or benchmarked by the act of pinning them.

## Decisions before evidence

1. Primary engineering claim: the next latent embedding is the preceding hidden state and the answer loss backpropagates through the latent substitutions. Verify cached and uncached paths before using any optimized path; a passing synthetic test is not a claim about accuracy.
2. For the subsequent extensions, reduced data and schedule are explicit: 2,000 / 200 / 400, stage 0 through 6, nominally two epochs per stage. Record the actual per-stage limits and split hashes before launch; do not vary them using test results. Use one standard base per family and a no-thought curriculum control alongside CoT and No-CoT. Any QLoRA port is separate.
3. Results require one prediction per unique test ID, no sampler duplicates, a validation-selected checkpoint, per-example output and exact split hashes. Interpret differences paired within a backbone, include absolute values, and report raw runtime separately from token counts. Claim no gain if the strongest matched control wins or evidence is mixed.
4. Move to actual public-data training only after the engineering smoke, dependency lock, real-model load/tokenizer/embedding and save–resume gates. Record an unchanged-phase rerun check at a pinned commit. Pilot estimates are not measurements. No public release of model weights or data is implied by this protocol.

## Audit package

A clean clone should be able to run the smoke commands and scoring tools without access to a private account. The experiment ledger records local/CPU evidence, benchmark attempts, failures and checkpoint verification separately. The [model card draft](huggingface/MODEL_CARD.md) and [dataset card draft](huggingface/DATASET_CARD.md) define release metadata; they are not live Hub artifacts.
