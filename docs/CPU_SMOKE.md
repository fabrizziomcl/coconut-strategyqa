# Offline CPU smoke protocol

## Objective

Check a minimal end-to-end installation for the Coconut no-cache reference without internet access, pretrained models, or a GPU. This is an engineering test, not a replication of any paper accuracy or efficiency measurement.

## Method

A local randomly initialized causal Transformer (one layer, width 16, two attention heads) runs on one CPU thread with seed 31 and deterministic PyTorch operations. The fixed fixture has two hand-made sequences. Four AdamW updates first train on visible intermediate tokens, then another four train with two serial hidden-state feedback positions and a supervised answer. The smoke checks both latent states for finite, nonzero gradients. It also checks that replacing the feedback path with static marker embeddings changes logits; this is an activation sanity check, not an accuracy comparison.

After optimization, the script greedily generates three tokens while excluding reserve markers, records logits bytes from the same prompt, and stores the wrapped weights, optimizer, and CPU RNG state. It starts a fresh process, strictly reloads the model via `torch.load(weights_only=True)` on CPU, and requires an exact match of both the logits hash and greedy token IDs. The smoke verifies inference restoration only; storing optimizer and RNG is not evidence of a numerical training-resume parity test.

## Run and artifacts

From the repository root, use Python 3.11+ with PyTorch 2.5.1 (CPU is sufficient):

```bash
python scripts/smoke_coconut.py --output-dir /tmp/coconut-smoke-output
```

Choose a **new path**. Without `--output-dir` the examples and assertions still run but the checkpoint/result are temporary. Outputs are `smoke-result.json` (losses, gradient norm, output checks, SHA-256) and `tiny-coconut-smoke.pt` (the fixture checkpoint, not research weights). Do not publish the fixture weights as model evidence.

## Acceptance criteria and scope exclusion

- Finite supervised loss and nonzero trainable gradients in both stages.
- Nonzero gradient through each of the two feedback states.
- Feedback changes logits versus static placeholders.
- Strict fresh-process reload and bit-for-bit matching CPU logits on the fixed prompt, plus identical greedy IDs.

This does not measure accuracy, latent-vs-text usefulness, timing on real backbones, the complete original curriculum, or resumption parity across containers. A validated real-model calibration and independent held-out experiment are required before research claims.

## Measured fixture result

Executed on CPU with Python 3.12, PyTorch 2.5.1+cpu, seed 31, 3,363 trainable parameters. Both phases used four optimizer steps. Explicit loss was 3.6598 at the first step and 2.2720 at the fourth; latent loss was 2.6900 and 1.7701, respectively. The minimum latent-state gradient norm across all eight observed states was 0.007450. The largest absolute logit difference against static placeholders was 0.50168. Fresh-process reload reproduced all logits on the fixed prompt byte-for-byte (SHA-256 `73793555297681e1d135ed06a45ed0bb44ee408f8063c2d586445c1d84f92472`) and all three greedy tokens (`[9, 10, 10]`). These are synthetic fixture outputs only.
