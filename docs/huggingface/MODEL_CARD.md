---
pipeline_tag: text-generation
tags:
- coconut
- latent-reasoning
- research
---

# Coconut small-model checkpoints — card template

**Draft only. No model is linked to this template.** Make one instantiated card per released base/variant or clearly index each revision in a multi-variant repository. Set the exact base_model and license metadata after reviewing upstream model terms.

## Overview
Describe the base and exact revision, latent reasoning wrapper, run ID, recipe, seed, train/test domain, and whether the artifact contains full weights or an adapter. Distinguish reproduced baselines from a new architecture transfer. Credit the original paper and link the GitHub report and code commit.

## Usage
List the exact environment and required wrapper entry point for inference. Provide the pinned Hub revision, the tokenizer/latent markers and a minimal verified run command and deterministic expected output. Do not imply compatibility with ordinary text-generation pipelines unless tested.

## Training and evaluation
Link the frozen dataset and config hashes, curriculum, optimizer and precision, hardware and cost/runtimes. Include separate original and reproduced values, per-seed and split results, accuracy, visible tokens, latent steps, warmup and batch timing. Point to evidence and limitations; never turn an engineering smoke into a model capability claim.

## Limitations and provenance
State benchmark coverage, reduced settings, known failure modes, licensing and allowed/unsupported use. Upload only inference artifacts: safetensors, tokenizer/config, inference code reference and a checksum manifest. Do not upload optimizer state, raw logs, personal info or secrets.
