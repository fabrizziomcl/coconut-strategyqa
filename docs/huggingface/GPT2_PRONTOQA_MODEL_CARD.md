---
base_model: openai-community/gpt2
pipeline_tag: text-generation
tags:
- coconut
- latent-reasoning
- prontoqa
- research
---

# Coconut GPT-2 on ProntoQA

Private research artifact for an independent reproduction of [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769v4). This is the full learned state dictionary of the Coconut wrapper, not a LoRA adapter and not a drop-in Transformers GPT-2 checkpoint. A generic text-generation pipeline will not execute the continuous latent steps.

- Base: `openai-community/gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e`.
- Coconut implementation: `facebookresearch/coconut` at `27273cb8cca4bb763c041a63b036d0c3b7cbbb48`.
- Candidate: seed 0 on a single NVIDIA L4 with four logical ranks, 50 training epochs, 9,000 regenerated 5-hop fictional ProntoQA train examples and a 200-example development split. Epoch 23 was selected by highest development exact match, then earliest epoch.
- Source checkpoint SHA-256: `2cf24bc8de58508e5595dc12b9b345e54325759671967afbfc03562f60b9f6ed`. The inference archive excludes optimizer state, RNG state and examples.

### Local command

Install `torch`, `safetensors`, `transformers==4.46.2` and `tokenizers==0.20.3` in a separate environment. Clone Meta Coconut and check out the pinned revision above. Download the inference assets and pass the snapshot directory to the loader:

```bash
python scripts/infer_prontoqa_hub.py --snapshot ./model-snapshot --upstream ./coconut-meta --max-new-tokens 8 --question 'Every maple is a tree. Is a maple a tree?'
```

This checks the path and generates a sample; it is not a scored evaluation.

## Evaluation

| Metric | This run | Paper Table 1 |
|---|---:|---:|
| Held-out ProntoQA exact match | 797/800 (99.625%) | 99.8 ± 0.2% |
| Mean generated token IDs | 23.87375 | 9.0 reported tokens |

Single scored pass: raw stage 8, six latent positions, greedy batch 1, maximum 128 newly returned tokens; the local count excludes the prompt, inserted latent positions and EOS. Token-count parity with the paper is not established. One seed and a single-device adaptation do not establish equivalence with the original distributed experiment or general reasoning capability.

## Inference contract

Do not use Transformers 4.57.1 for this wrapper: the native checkpoint loaded strictly, but generation failed because that GPT-2 version expects a cache object and the pinned wrapper passes a legacy list. The CPU parity check passed on Torch 2.9.1+cpu, Transformers 4.46.2 and tokenizers 0.20.3: both synthetic prompts returned exactly the same token IDs from the original checkpoint and the exported weights. No benchmark rows were opened.

Use the exact Meta Coconut wrapper, the expanded GPT-2 config and tokenizer shipped with the inference package, and strict loading of `coconut.safetensors`. Marker IDs: start 50257, end 50258, latent 50259. Add six latent markers for the evaluated protocol. Treat the training resume checkpoint as a distinct private artifact. Verify the model-package hashes before loading.

[Protocol and scored evaluation](https://github.com/fabrizziomcl/coconut-strategyqa/blob/review/coconut-prontoqa-hub-20261211/docs/PRONTOQA_HELDOUT_ONCE.md) · [Artifact status and hashes](https://github.com/fabrizziomcl/coconut-strategyqa/blob/review/coconut-prontoqa-hub-20261211/docs/huggingface/ARTIFACT_INDEX.md)

Intended for research reproduction. No independent validation beyond the documented benchmark and smoke tests. Keep private pending distribution and license review; no ProntoQA examples or predictions are included.
