# Held-out ProntoQA evaluation after frozen scientific selection

The test-only command is deliberately separate from training and development checkpoint selection. It was tested only with **synthetic held-out rows**. No real held-out path was used in this acceptance, no dispatch occurred, and the calibration artifacts were not touched.

## Local gate

```sh
python -IBS scripts/test_prontoqa_heldout_once.py check \
  --run-dir <private-completed-run> --data-dir <sealed-test-directory> \
  --protocol-sha <precommitted-protocol-sha> --selection-sha <externally-approved-selection-sha>
```

`check` reads protocol, frozen selection, chained 50 immutable epoch receipts, selected checkpoint bytes and test manifest digest. It never reads test.json, never recomputes the winner and never starts the model. It rejects an alternate epoch or pathname, changed receipts/checkpoint, invalid manifest, or a selection not locked before any test samples were read.

The separately approved `evaluate` mode adds explicit `--assets`, `--receipt-sha`, `--device`, `--authorization approved-single-heldout-evaluation`, and offline settings. It must use the identical frozen runtime receipt; any selected checkpoint bytes are verified again before strict model load. Local checkout must be isolated and invoke with `-IBS` as above. No model/test compute was authorized or performed here.

1. Atomically create exclusive `test-once.claim.json` in the canonical run folder **before** loading an executor or reading test.json. The claim remains permanently after success, failure, interruption, or even a crash before test access.
2. Verify the actual held-out file hash against the original pinned manifest/selection and require 800 unique stable normalized IDs. Score exactly those 800 rows once using **raw stage 8 / cap six** prompts, greedy batch one, up to 128 new generated tokens, and the pinned exact string parser. The selected training epoch does not change the test prompt stage. Test exact match and mean returned new-token length are documented; no second pass or reselection.
3. Atomically write `test-once.result.json` with full predictions and digest only after all 800 are accounted for. On a handled failure, write `test-once.failed.json` with cause class and partial count but **no partial predictions**. A hard crash can leave just the claim; that is incomplete and fails closed. Never delete the claim to retry. Do not call a price/budget controller or publish from this script.

## Remaining gates

Local atomic hardlink publication is not a proven cross-host Modal Volume or distributed lease. Future provider deployment must use independent compare-and-set and a durable claim checked before the test split is accessible, never mount test during training, add external CPU/GPU/time/budget limits, and demonstrate private checkpoint and result durability. Treat a forked/swapped run directory as a different trust boundary; code does not claim protection against an operator copying a run or corrupting private storage. Keep raw test rows, predictions and checkpoint private. CUDA/path compatibility remains unverified; the current adapter consumes the single-device scientific checkpoint format and is not the upstream four-rank FSDP evaluation runner. No official 800-example result exists from this change.

## Frozen selection and Windows preflight (2026-12-13 Lima)

The final Modal snapshot contained 50 committed epochs. The official selector
rechecked all 50 against the pinned train/dev manifest and the 200 development
targets, and hashed the retained checkpoint bytes. Epoch 23 (zero-based epoch
22) is the earliest 200/200 checkpoint. The test command's `precheck` passed
using only the manifest, receipts, and checkpoint, with `test.json` absent.
The selected training epoch used four latents; the held-out protocol still
requires six. No test row was opened.

- Protocol SHA-256: `b14a60f60a7a6dca85c02285e04899c4f71e74c6657c05a11ffcb3c8fa0039bd`
- Portable selection SHA-256: `f2ec068f7acf531bf49055630babe25742970f6de2005251f91383f7ae85e1a3`
- Selected checkpoint SHA-256: `2cf24bc8de58508e5595dc12b9b345e54325759671967afbfc03562f60b9f6ed`

Windows originally serialized the checkpoint location with a backslash. That
first immutable local record was rejected for the Linux handoff and was not
used to score anything. The selector now writes a platform-independent path;
eight Windows CPU tests passed, including the 800-row synthetic evaluation,
checkpoint tampering, and permanent claims after interruption.

## Next gate: test-free Modal timing probe

Reuse the already prepared Linux/CUDA runtime and the retained checkpoint on
one L4. Mount the training snapshot and runtime assets read-only. Do not mount
test rows, write to the scientific run, or acquire the real test claim. Run
the native scorer on a fixed dev-only subset at raw stage 8/cap six and record
cold startup, load, per-row timings, and token counts. Exercise a separately
named disposable synthetic claim and verify a second claimant is rejected.
Budget only the reused image, not a new build; abort if rebuilding is required.
A short timed probe is not a scientific result.

For the separate test run, reserve one container with no retries and enforce
both the provider startup/attempt deadlines and an external wall-clock limit.
Acquire a provider-side create-if-absent claim keyed by the frozen protocol,
selection and test digest **before opening test bytes**; a local file or a
Modal Volume alone is not the cross-host lock. Preserve that claim on any
failure. Commit only a complete 800-row result, verify its digest, and report
aggregates without public predictions or checkpoints.

## Modal validation probe result (2026-12-13 Lima)

The single approved probe completed on one L4 using the existing image and the
epoch-23 checkpoint. It had no test mount and read zero test rows. A fixed
balanced slice of 20 dev examples completed with 20/20 exact match under the
future test generation settings (raw stage 8, six latents, greedy batch 1).
This small, known-development slice is not a paper replication result.

| Stage | Measurement |
| --- | ---: |
| Artifact copy and preflight | 11.12 s |
| Runtime/model load | 131.40 s |
| Generation, 20 dev rows | 11.60 s |
| Per-row median / empirical p95 | 0.567 / 0.642 s |
| Worker total | 154.11 s |
| Modal usage posted at closeout | US$0.036 (provisional; ceiling US$0.25) |

At the observed dev throughput, 800 rows extrapolate to roughly eight minutes
of generation, plus cold start, strict verification, and result persistence.
The test distribution may generate longer sequences. For one approved test
attempt, plan for 10–18 minutes (roughly US$0.18–0.32 at the observed app rate)
and a 25-minute / US$0.60 operating envelope, only with the existing image.

Verified through listing metadata only: the original private data volume still
has the committed test artifact. It was not mounted or opened for the probe.
Provider claim gate remains required. A Modal Dict conditional insert can
prevent concurrent racing attempts, but entries expire after inactivity.
Before reading test bytes, persist and re-verify a separate immutable
run-specific claim on the private results volume. Do not promote the probe
claim or remove a consumed real claim. No real test or release is authorized
by the probe approval.

## Held-out closeout (2026-12-13 Lima)

The approved single attempt completed on Modal at 20:28:31 Lima, with no
active tasks remaining. It used one NVIDIA L4, the frozen epoch-23 checkpoint,
seed 0, and raw stage 8 with six latent positions, greedy batch 1, and a
128-new-token ceiling. The provider's terminal return, private summary, durable
claim chain and result-file digest agreed. A synthetic provider-only check had
previously verified duplicate Dict claims and no-overwrite volume commits.
Private per-example outputs were not included in GitHub or released.

| Metric | This run | Coconut Table 1 |
| --- | ---: | ---: |
| ProntoQA answer exact match | **797/800 (99.625%)** | 99.8 ± 0.2% |
| Mean newly returned token IDs | **23.87375** | 9.0 reported tokens |
| Worker time | **620.007 s** | Not compared |
| Modal credits for the test attempt | **US$0.18324885** | Not compared |

The single-seed accuracy is descriptively 0.175 percentage points below [the
paper's result](https://arxiv.org/html/2412.06769v4#S5.T1). Its closeness is
not evidence of equivalence or a multi-seed replication. The paper's token
efficiency was not reproduced as measured. Counting rules, checkpoint choice,
training setup, and generated traces should be audited before attributing the
difference to latent reasoning. This run used a single-device L4 adaptation
rather than the author's distributed recipe.

Result SHA-256: `5606c7a3660101895fb4f8f84454b3a3261d5b9996c2fd6d3995e4ba9ca62895`.
Durable execution claim SHA-256:
`01b93e4433a78bd99ffbbc4ed7a7cf1abe4e6368581b9308b2332197896c8863`.
The one-shot claim was consumed; do not run the held-out evaluation again
under this selection. Any token-accounting follow-up should start from the
existing private predictions and upstream evaluation code, not another test
dispatch.

### Token-accounting audit (no new inference)

The recorded mean counts returned IDs after slicing off the entire prompt,
including the six prefixed latent placeholders. None of the 800 returned
sequences contained an EOS ID or hit the 128-token cap. Median was 24, p95
was 27, maximum 30, and none had nine or fewer new IDs. Thus the gap is not
caused by including the prompt, counting EOS, or a few long outliers.
The [pinned upstream scoring loop](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/run.py#L450-L500)
reports exact-match accuracy and CoT match, but does not compute the paper's
mean token line in that loop. Verify the paper's token-counting implementation
and inspect text-before-answer behavior in the saved outputs before attributing
the gap to a specific training choice. No test rerun was made.
