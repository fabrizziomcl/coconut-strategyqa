# Coconut artifacts on Hugging Face

GitHub is the source of truth for code, configs, dependency locks, run manifests
and aggregate findings. Hugging Face Hub is the distribution home for versioned
model artifacts. Modal Volumes remain the live checkpoint store during training;
do not upload from an active writer or put weights in GitHub or Git LFS.

| Artifact | Destination | Status |
| --- | --- | --- |
| GPT-2 ProntoQA inference | [Private Hub snapshot](https://huggingface.co/fabrizziomcl/coconut-gpt2-prontoqa/tree/47f48e8ef613f0c9e97896658cd2933c658b439a) | Available at `47f48e8ef613f0c9e97896658cd2933c658b439a`; remote SHA-256 verified and CPU generation matched the native checkpoint |
| GPT-2 ProntoQA resume snapshots | [Private backup snapshot](https://huggingface.co/fabrizziomcl/coconut-gpt2-prontoqa-checkpoints/tree/9932ae2a4f6f9ffcd2a694f54064ac0243ac640c) | Available; selected epoch 23 and final epoch 50 both verified by remote SHA-256 and exact size |
| SmolLM and Qwen extensions | Separate Hub model repos or separately identified model variants | Not run; no artifacts |
| ProntoQA / extensions | Official data and generation sources linked from GitHub | Do not redistribute examples before license and split-handling review |

Unlinked repository IDs above are proposed destinations, not download links.
For each uploaded artifact, replace its pending entry with the exact Hub
commit URL, files, checksum manifest and linked GitHub code revision. Use
immutable Hub revisions in commands and reports rather than `main`.

## Selected GPT-2 inference export

- Checkpoint: epoch 23 (zero-based epoch 22), SHA-256 `2cf24bc8de58508e5595dc12b9b345e54325759671967afbfc03562f60b9f6ed`.
- `coconut.safetensors`: 806,583,336 bytes, SHA-256 `f314d6b0c8e3aca5f28f7a734094ba1f3a10b1c54fe041cc591c7ec6a22dde0d`. Full Coconut wrapper state dictionary; no optimizer, RNG, data or predictions.
- Reopened the export and verified the same keys, shapes, dtypes and exact tensor values against the frozen checkpoint. A separate CPU test with Transformers 4.46.2 generated exactly matching token sequences on two synthetic prompts; the included offline loader also ran successfully. The private Hub revision retains the same weight digest. No test rows were opened.

## Checkpoint backups

The private Hub revision `9932ae2a4f6f9ffcd2a694f54064ac0243ac640c` stores `selected-epoch-023.pt` (`2cf24bc8de58508e5595dc12b9b345e54325759671967afbfc03562f60b9f6ed`) and `final-epoch-050.pt` (`d50acafea81de0db519a8e14e9eca83c5491200b905a7d57f00c6861493f16a9`), each 1,802,285,194 bytes. Both include model, optimizer and RNG state. The portable selection and checkpoint manifest are included; no held-out rows or predictions were uploaded. Remote size and SHA-256 were verified; resuming a new Modal job from a fresh Hub download was not tested. The original Modal journal remains the source of truth for continuation.

## Artifact contracts

**Inference release.** Package model weights as `safetensors`, plus the tokenizer,
its added latent markers and IDs, model and generation configs, exact base
revision, compatible Coconut loader revision, an English model card and file
checksums. Record whether weights are full or adapters. The GPT-2 wrapper changes
the forward and generation path; plain Transformers text generation is not a
substitute for a tested Coconut loader. Verify the exported artifact against
the source checkpoint on deterministic dev inputs before release. Do not claim
equivalence until that check passes.

**Private training resume.** Export only a closed, verified boundary: the
retained latest and best checkpoints as applicable, protocol/selection references
and the required journal and checksum metadata. Preserve optimizer and RNG
state if needed for exact resume. Keep these artifacts private by default,
verify uploaded bytes from a fresh authenticated reader, and run a resume
acceptance test before relying on the copy. Native PyTorch resume containers may
contain serialized state; never load an untrusted checkpoint. Exclude raw data,
held-out predictions, per-example dev predictions and credentials from public
artifacts. If a private restart genuinely requires embedded validation receipts,
keep them private and verify that they contain only approved material.

**Metadata.** Record the seed, epoch, split and protocol digests, source checkpoint
digest, storage revision, software/loader compatibility, license, and verified
usage in each [model card](MODEL_CARD.md). Report held-out scores only after the
separate evaluation succeeds.

References: [Hub model uploads](https://huggingface.co/docs/hub/en/models-uploading)
and [model cards](https://huggingface.co/docs/hub/en/model-cards).
