# Coconut follow-up protocol

Status: planned follow-up experiments; no extension has been trained or scored. The baseline remains the independent single-L4, single-seed GPT-2 / ProntoQA run (797/800 exact). See [the held-out closeout](PRONTOQA_HELDOUT_ONCE.md#held-out-closeout-2026-12-13-lima) and [private artifact index](huggingface/ARTIFACT_INDEX.md). Keep the GPT-2 held-out claim consumed: no rescore, checkpoint reselection, or fresh access to that split.

## 1. Reconcile token accounting on development inputs

Run `python scripts/audit_coconut_token_ids.py --self-test` for four synthetic cases: EOS and trailing IDs, immediate EOS, repeated answer markers and cap, and prompt mismatch. This utility passed on Windows and does not read files or evaluate data. The native generator omits a later EOS when terminating, but may return EOS if it is the first generated token; absence of returned EOS is not a reliable stop-reason indicator. For development probes, instrument termination directly.

The GPT-2 run returned 23.87375 new token IDs on average, excluding prompt and inserted latent positions; Table 1 reports 9.0 for Coconut. The paper describes a final stage with six latent positions and reports 3.0 for no-CoT on ProntoQA. This suggests, but does not establish, that the table counted latent positions and a short answer. The public scoring loop does not reconstruct the reported token metric. Do not treat 9.0 as a proven visible-token count or infer a causal explanation from it.

Use one frozen, label-balanced development subset with stable IDs and matching inference settings. Compare epoch 23 and epoch 50 using six latent positions, also evaluate epoch 23 with four to distinguish a prompt-stage mismatch. Report generated IDs excluding prompt, EOS separately, visible IDs before the answer marker, visible answer IDs, repeated/delimiter-missing outputs, latent positions, and their sum with visible IDs as a separate convention. Report first valid delimiter, last delimiter used by the original parser, and stop reason; do not substitute a shorter count for the recorded result. If truncated probes are used to validate tooling, do not use them to adjudicate length or accuracy. Treat the comparison as exploratory; do not use it to replace the selected checkpoint or prune the held-out outputs. [Paper, Table 1 and §5.1](https://arxiv.org/html/2412.06769v4#S5).

## 2. Small-backbone extension on ProntoQA

| Order | Exact base | Hub revision |
| --- | --- | --- |
| 1 | [HuggingFaceTB/SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) | `93efa2f097d58c2a74874c7e644dbc9b0cee75a2` |
| 2 | [Qwen/Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base) | `da87bfb608c14b7cf20ba1ce41287e8de496c0cd` |

**Engineering result:** `python scripts/probe_coconut_small_backbones_cpu.py` passed on Windows CPU (Torch 2.9.1+cpu, Transformers 4.57.1; this is a separate environment from the GPT-2 loader). Tiny randomly configured Llama and Qwen3 each propagated a finite nonzero gradient through both replacements, produced different logits than the no-injection pass, and reproduced logits exactly after strict state-dict reload. This uses no pretrained weights, dataset, or optimized cache; it is not evidence of scientific performance.

Use Base checkpoints, not instruct/chat variants. Pin the tokenizer to the same revision, add the three markers once and verify their identities, padding/EOS behavior and embedding/head sizes. Match the wrapper semantics with a full-recompute, no-cache CPU oracle: on each latent position replace the placeholder embedding with the previous hidden state and propagate gradients. SmolLM2 uses a Llama-style implementation and Qwen3 a different attention implementation; do not pass the Meta GPT-2 legacy list cache into either untested. Accept an optimized cache only if outputs, gradients and positions match the reference within a predeclared tolerance. Verify tiny random configs first, then an offline forward/backward, optimizer step, checkpoint reload and greedy probe with actual weights. Test 0/1/2 latent positions, pad and batch-vs-serial invariance, and ignored-label invariance. Use no-cache as the transparent fallback. Track environment and snapshot hashes per architecture.

**Pretrained SmolLM2 CPU gate (2026-12-14 UTC): passed on a synthetic prompt.** `python scripts/probe_coconut_smollm2_pretrained_cpu.py` used the pinned base snapshot; the local weight SHA-256 `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` matched authenticated-content-independent Hub metadata (public weight, 269,060,552 bytes). Marker IDs were 49152/49153/49154. Torch 2.9.1+cpu and Transformers 4.57.1 passed gradient, ignored-label, no-injection comparison, same-prefix duplicate-batch/right-padding and exact post-SGD reload checks. Full-recompute path only; variable latent layouts, optimized cache, real development data and task accuracy were not validated. The 31.914 s smoke includes snapshot/cache overhead and cannot estimate GPU throughput. Qwen3's real-weight CPU gate remains pending.

For one separately approved screening pilot, run SmolLM2 first on a frozen stratified subset of 1,000 training examples, with a fixed development set and unaccessed held-out data. Pair Coconut with explicit-CoT using the same base revision, seed, examples, optimizer, update count, decoding cap and validation rule; include answer-only as an additional control before drawing conclusions. Record actual duration, VRAM, visible tokens, latent steps and matched-batch throughput. Use the cheapest GPU that fits the full recipe and is cheaper per completed update in calibration, not simply per hour. Reuse the protocol for Qwen3 only after the SmolLM2 gate passes and the adaptation is documented. No quantization or adapter-only training in one arm of a matched comparison. A single screening seed is engineering evidence, not an inferential result; use matched multi-seed validation for any claim.


### Paired screening execution

The data verifier ran against the approved train/dev-only export. The screening training subset is 1,000 items, 500 true and 500 false, ordered by seeded hash (SHA-256 `7cad1e17368cc8142654d117ab415d7b827eca99d1a339f6b56d6a62b89e11a6`). Screening development is a balanced, frozen 40-row subset of the 200 validation rows (SHA-256 `cd0ecc6501f527461bee0123ed02a62f6c23591b197e1ee80b70098d2c710aa7`). No test data was opened. Only verified `manifest.json`, `train.json`, and `validation.json` may be made available to the worker.

[The paired runner](../scripts/run_smollm2_prontoqa_screen.py) starts one shared explicit-CoT warmup, then forks from identical weights into CoT and two-latent Coconut, replacing the first two reasoning steps only in the latter. Both arms see 125 optimizer updates at accumulation 8 from the same ordered 1,000 rows. Each branch resets AdamW, uses learning rate 2e-5, and evaluates the same development examples at greedy cap 192. Supervised counts and cost can differ even with the same number of examples and updates; outputs record wall time, peak CUDA-allocated bytes, sequence and returned token counts, cap hits, parser failures, and exact match. Development screening is not confirmation of the paper or a held-out result. Do not count the engineering test as a scientific result.

Use `--self-test` for the tiny synthetic fixture. The `--cpu-canary` mode uses two train and two validation examples, a one-update branch, and four generated positions at most; its metrics are solely a pipeline check. The separate `--gpu-calibration` profile uses 16 train and 4 development rows, 2 updates in each of the three phases, and a 64-token limit. **CPU canary passed (2026-12-14 UTC):** on the exact SmolLM2 revision and approved data, 2 train / 2 development, 1 shared warmup update and 1 update for each branch. CPU times were 15.84 s warmup, 15.02 s CoT fit, and 31.83 s Coconut fit; dev decode took 12.34 s and 33.34 s respectively. All generations hit the deliberate four-token engineering cap. No scientific accuracy or GPU cost is inferred, and no test files were opened. No GPU has been dispatched. For duration estimates, scale each measured training phase by candidate updates / calibration updates and extrapolate the greedy stage separately from observed lengths, cap hits and measured time; report a conservative bound for longer completions. Request new authorization before full screening. A fresh private `--artifacts` directory stores stage model weights and hashes; these are not optimizer-resume checkpoints.

For a one-container Modal calibration proposal, one NVIDIA L4, 2 CPU units and 8 GiB have a nominal maximum worker compute cost of US$0.18 for 12 minutes at [Modal's listed rates](https://modal.com/pricing) checked December 14, 2026. Image pull/build, startup outside the worker and storage/egress are separate. Do not offer US$0.18 as the total cap. Before launch verify a cached/runtime-pinned image, storage mount and full charge envelope, and set a provider timeout and no-retry limit. Stop on the first failure, wall-time limit or budget limit. GPU choice is provisional until measured cost per update.

**Modal preflight passed locally, without an App run.** The [launcher](../scripts/modal_smollm2_calibration.py) references the previously used image `im-GYYHaMJMKETlbgCvh62lOr` and the existing read-only CUDA 12.4 overlay. It binds 20 explicit files (298,609,748 bytes): five scripts, three allowed data files, eight model/tokenizer files and four hash-pinned Linux wheels. `copy=False` avoids building a new image; a clean four-wheel directory is installed into an isolated target at runtime with networking disabled. Dependencies and GPU identity must pass the startup check before training. The Modal 1.5.0 local function definition accepted the explicit resources. Modal has not started this specific workload, so cloud startup and runtime compatibility remain untested. Nominal maximum worker allocation is 120 seconds startup + 600 seconds execution (+ 1 second scale-down), no retries. Use the documented local dry-run invocation (same parameters, but omit `--approved-calibration`) before any separately approved dispatch. Save only private logs, aggregate metrics and stage model weights. The calibration does not access test, run the 1,000-row screen, or start an image build.

## 3. ProofWriter extension (separate from the ProntoQA reproduction)

Use the official [ProofWriter paper](https://aclanthology.org/2021.findings-acl.317/) and [AI2 V2020.12.3 archive](https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip). Pin archive SHA-256 and member names after inspection. Do not redistribute dataset examples until the license for this exact release is verified.

- Start with open-world, depth-3 worlds. Stratify by per-query `QDep` 1/2/3, not by the dataset directory name or count of proof nodes. For Unknown, QDep is an upstream stratum rather than a proof length. Map source Boolean True/False and literal `Unknown` strictly to PROVED, REFUTED and UNKNOWN.
- Check each row using a deterministic symbolic forward chainer over the explicitly listed entities and signed predicates. PROVED derives the query, REFUTED derives its explicit complement, UNKNOWN derives neither; conflicts fail curation. Choose the shortest valid available proof with deterministic tie-break and topological order. Unknown gets answer-only supervision in each arm; do not invent an explanation.
- Preserve the official split boundaries. Group deterministically by world and alpha-renamed, query-anchored signed rule template, preserving relation signs, arity, argument order, variable equality and query structure. Confirm canonical collisions by structural equivalence. Quarantine cross-split training/development duplicates, prioritizing isolation of official test. Audit stable ID, world and template separation before freezing.
- Provisional targets: 900 train / 180 development / 360 test, balanced by 3 labels × 3 strata (100/20/40 per cell); minimum 50/10/20 per cell. If a stratum or grouping check fails, stop rather than redraw test or silently change the rule. Record exclusions and distinct groups.
- Compare Coconut, explicit CoT and answer-only on identical data, revision, seeds, update count and decoding limits, with majority and symbolic baselines. Primary macro-F1 with paired group bootstrap on matched examples; report exact match and parser failures by label/depth, and proof validity only for outputs that expose proof text. Practical margin ±2 absolute macro-F1 points: confidence interval entirely above +2 supports the advantage, entirely below −2 supports the reverse, wholly inside ±2 supports practical equivalence, otherwise inconclusive. Screen feasibility before budgeting three matched seeds.

### Modal startup validation (2026-12-14)

- `smol-cal-20261214-a1`: [app record](https://modal.com/apps/fabrizziomcl/main/ap-XAJy1zD463g0pMO5Igmj5P). Provider rejected registration before GPU allocation: the serialized worker's Python 3.13 did not match the existing image's Python 3.12.
- `smol-cal-20261214-a2`: [app record](https://modal.com/apps/fabrizziomcl/main/ap-CB19QYBdFjvEJc3l8LLctz). Python 3.12 passed the earlier compatibility check; the provider then rejected a one-second scale-down window. Neither attempt generated an execution receipt or touched the test split. No result or confirmed charge is inferred from registration alone.
- Use the isolated Python 3.12.12 client with Modal 1.5.0. The launch command now rejects a version mismatch before contacting Modal and uses the server's two-second minimum scale-down window. Runtime and startup limits remain 600 and 120 seconds respectively; the revised maximum nominal compute envelope is 722 seconds (about US$0.18 at the quoted rates), under the requested US$0.30 cap. A new dispatch requires separate approval.

### Successful SmolLM2 L4 calibration (2026-12-14)

[Modal run](https://modal.com/apps/fabrizziomcl/main/ap-WUn0eeVgE5yGZM5Dsx0E8h), function call fc-01M9SQREBZYE6MSWBMGGM93AG0, run smol-cal-20261214-a3, launcher revision 2db3875124a8ff6afc33861dc9520abdcc0777de. Completed on one NVIDIA L4 (PyTorch 2.5.1+cu124, Transformers 4.57.1). Six total updates: two on each of the shared warmup, CoT, and two-latent Coconut stages. Each training stage used 16 rows; dev used four per arm; no test mount or access. This is an engineering calibration, not an accuracy result.

| Stage | Training seconds | Peak CUDA allocated (GiB) | Greedy dev seconds (4 rows) | Cap hits / unparseable |
|---|---:|---:|---:|---:|
| Shared CoT warmup | 3.12 | 2.74 | n/a | n/a |
| CoT | 2.39 | 2.73 | 10.61 | 4/4 in both counts |
| Coconut (two latent positions) | 6.62 | 3.36 | 33.39 | 4/4 in both counts |

Both arms returned 256 new token IDs across four examples (64 each), with zero parsed exact answers. Do not infer equivalence, poor reasoning accuracy, or a stable runtime ratio from this tiny censored calibration. The measured stage time totals 56.14 s, excluding provisioning, loading and artifact I/O. Linear scaling at the same cap implies about 20 minutes of measured work for one epoch per stage on 1,000 training and 40 dev rows; 20–35 minutes and roughly US$0.30–0.53 in nominal compute is a planning range, not a quote, a final bill, or a cap for a larger decode window. Actual provider charge not yet verified. The larger screen has not launched.

Private Modal volume coconut-small-artifacts, path /smollm2-gpu-calibration-v1/smol-cal-20261214-a3: confirmed receipt.json, worker.log and three 513.2 MiB weights. Receipt records SHA-256 warmup.pt 25b42fc11ea053325f3f75a38ba5b61ebb3027039f14a19c8ed2167d96409d14; cot.pt 530b296722262e4a4c8041baea0434e5b242613a6e370a3f4a98231235ce28d1; coconut.pt 8f7b0a11da73b8abc8445035309281ed445842bf3333485617760d558259745d. These are engineering stage weights, not resumable optimizer checkpoints or publication artifacts.

Next, check stopping and parsing on dev only, reporting unparseable and cap-hit rates separately; choose the decode cap before comparing quality and recalculate the budget. Keep a shared warmup and matched data/order/updates; add an answer-only control before any scientific claim. Use the existing private Hub for the GPT-2 baseline and reserve a separate private model artifact for scientifically useful small-backbone checkpoints, not this engineering-only run.

### Reference-length check before the 1,000-row screen (2026-12-14)

On the same 40 balanced development examples, using the pinned SmolLM2 tokenizer and counting EOS, the known CoT completions were 83–103 tokens; the known two-latent Coconut completions were 51–66. At 64 tokens, 0/40 complete CoT references and 39/40 complete Coconut references fit. At 128 and 192, 40/40 fit for both. This is a property of the reference strings, not a prediction of free-running output lengths. A 64-token quality comparison would constrain the CoT arm disproportionately and will not be used for the larger screen.

The CPU-only replay in scripts/audit_smollm2_calibration_dev.py uses the same four calibration dev rows and the exact SHA-verified Modal stage weights. It reports EOS, cap hits, delimiter, parseability and exact match at 64/128/192 from one greedy continuation per row. It stores aggregates only and never loads the test split. CPU and CUDA may differ numerically; this probe checks the evaluator and stopping behavior, not exact GPU replication or scientific performance.

### CPU decoding audit and next engineering gate (2026-12-14)

With the two SHA-verified Modal weights and the same four development rows per arm, a CPU replay (Torch 2.9.1+cpu, Transformers 4.57.2) found no answer delimiter or EOS at 64, 128 or 192 generated IDs. All four generations per arm hit each cap. The evaluator did parse all 40 known-format references per arm. Receipt SHA-256: 7e1cf4370536ac93451ea9ad403f3615af2f415a6516d32d89ea37add1df1036. This local result is a diagnostic with only two fine-tuning updates per arm and is not an estimate of trained performance. No test access.

Before the 1,000-row screen, run an overfit diagnostic on eight balanced train rows, repeated for 16 identical-order passes (16 updates per stage with accumulation 8), shared CoT warmup and matched CoT/two-latent forks. Score four of those training rows and report two unseen dev rows separately, using greedy decoding capped equally at 128. A pass requires at least 3/4 exact on the training probe in each arm. Passing checks the end-to-end ability to emit answers, not generalization; failure blocks automatic scale-up and calls for a loss/token-format audit. Never use held-out data. Launch only after approval, on one L4 with the existing image, same startup/runtime timeouts, no automatic retries.

### Answer-format gate passed (2026-12-14)

[Modal app](https://modal.com/apps/fabrizziomcl/main/ap-uXTN2ilsEFh0VyR5OXiaqV), call fc-01M9TV8AZD8TJR1ZH4V9RSE08P, run smol-cal-overfit-20261214-a1, source 1b365382d23b00682043585f211853690b228eb9. One NVIDIA L4 with PyTorch 2.5.1+cu124 and Transformers 4.57.1. App completed, and the private volume coconut-small-artifacts contains the run receipt, worker log, and all three stage weights. Actual provider charge has not been verified.

| Arm | Seen exact (of 4) | Seen new token IDs | Dev exact (of 2) | Dev unparseable | Dev cap hits | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|
| CoT | 4 | 363 | 0 | 2 | 2 | 18.58 |
| Coconut | 4 | 232 | 1 | 0 | 0 | 51.44 |

Shared warmup 19.47 s. All stages performed 16 optimizer updates on the same ordered repetition of eight training rows, seed 2026. Greedy cap 128; no test mount or access. Both arms cleared the preregistered >=3/4 exact on seen rows. The two unseen rows are a flow check, not evidence that Coconut generalizes better or uses fewer tokens; CoT's missing answers also make inference time and length comparisons misleading. Preserve the fixed 1,000-row/40-dev protocol and redo the cost envelope at the selected decode cap before a separate approval. Do not initialize the scientific screen from these overfit weights.

### Bounded 1,000-row development screen (2026-12-14)

Start fresh from the pinned base snapshot, not the eight-row overfit checkpoints. Use the previously frozen 1,000 balanced training rows and 40 balanced development rows. Use a shared CoT warmup followed by matched CoT and two-latent Coconut forks, each with 125 updates and identical order, seed, optimizer and gradient accumulation. Compare greedy exact match, unparseable rate, cap hits, returned token IDs and time on the same dev rows at a common cap of 128. The cap fits all reference completions but may censor generations; report that difference and do not interpret good performance on this development screen as a held-out result. Answer-only control and additional seeds are follow-up requirements for stronger claims.

One L4, 2 CPU, 8 GiB, compatible Python 3.12 client, existing Modal image; startup 120 s, runtime 2700 s, scale-down 2 s, zero retries. The app runs detached so a desktop disconnect does not abort the single spawned call (https://modal.com/docs/guide/apps). Expected 25–40 min and about US$0.38–0.60 compute; configured time at the earlier per-second rate gives ~US$0.71 nominal maximum, with US$0.75 approved operating ceiling. No new image build, no held-out, no automatic escalation.

### 1,000-row development result (2026-12-14)

[Modal app](https://modal.com/apps/fabrizziomcl/main/ap-6Cgvv12CXPjzvOLnmVvN3L), function call `fc-01M9TW10VKXCQEP18BCR63CQY5`, run `smol-cal-screen-20261214-a1`, source `b15ee42417c550a6617d3f0f7f8748b22ebbf050`. The detached call completed on one NVIDIA L4, PyTorch 2.5.1+cu124 and Transformers 4.57.1. The receipt verified 1,000 balanced training rows, 40 balanced development rows, seed 2026, and no held-out access. Shared warmup and both branches each ran 125 AdamW updates; greedy cap 128.

| Arm | Exact / 40 | Unparseable | Cap hits | New token IDs | Fit seconds | Dev seconds | Peak allocated GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| CoT | 20 | 3 | 3 | 3,531 | 146.61 | 151.95 | 2.75 |
| Coconut (2 latent positions) | 26 | 0 | 0 | 2,319 | 415.61 | 307.68 | 3.42 |

Shared warmup took 147.86 s; time summed across training and decoding stages was 19.5 minutes, excluding provider and artifact overhead. Modal lists the receipt, worker log and all three 513.2 MiB stage weights in the private `coconut-small-artifacts` volume at `/smollm2-gpu-calibration-v1/smol-cal-screen-20261214-a1`. Actual provider charge not verified. Receipt weight SHA-256: warmup `38227ab7cecf5514c337c7126aa671c117079c7b2fd15289ae771130f8105d3a`; CoT `80e92a41bd4672ca00c530047baec48040698a1032e43966579a5d81ecb703dc`; Coconut `b3bd658903d2751d9e67499dfb57f1e67fe7d38179251d12028a2347cf3f8be7`.

This single-seed development screen observed +6/40 exact, 34.3% fewer returned IDs and 2.02× decoding time for Coconut under the full-recompute implementation. Returned IDs exclude latent positions, and some CoT outputs hit the cap, so the raw length gap is not a reasoning-efficiency estimate. Aggregate results cannot support paired intervals. Before claiming generalization, add an answer-only control, record per-example outcome pairs, repeat with additional seeds, and quantify the runtime contribution of recomputing latent-prefix forwards. Do not use these stage weights as resume checkpoints.

### 2026-12-14 — Three-arm SmolLM2 ProntoQA development screen, seed 2026

[Modal app](https://modal.com/apps/fabrizziomcl/main/ap-lP6HWrQxQGQXHqJ9bj5yWs), call `fc-01M9V0HKRWA07507EZJK81KRPC`, run `smol-cal-three-arm-2026-20261214-a1`, source `6bf14b448f7314d9cea6ea6763e8e8dca103ff1a`. One NVIDIA L4, PyTorch 2.5.1+cu124, Transformers 4.57.1; pinned SmolLM2-135M revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`. Shared CoT warmup (137.41 s) and each arm: 1,000 train rows, 125 updates. Greedy cap 128, 40 aligned dev rows (indices 0–39), no held-out access. Answer-only follows shared CoT warmup; it is not the paper's from-base No-CoT, and receives fewer supervised text tokens.

| Arm | Exact / 40 | Parseable / 40 | Cap hits | Returned text IDs | Fit s | Dev s |
|---|---:|---:|---:|---:|---:|---:|
| cot | 20 | 37 | 3 | 3531 | 134.38 | 141.02 |
| coconut | 26 | 40 | 0 | 2319 | 395.75 | 280.19 |
| answer_only | 20 | 40 | 0 | 120 | 138.78 | 5.01 |

Paired exact-only disagreements (first method only / second method only): CoT vs Coconut 4/10; CoT vs answer-only 13/13; Coconut vs answer-only 14/8. Coconut's two latent positions per example are excluded from returned text IDs. Coconut used 34.3% fewer returned IDs but took 1.99× CoT's measured dev time (about 56× answer-only on this setup). Equal aggregate accuracy for CoT and answer-only masks 26 disagreements. Summed fit and dev stages including shared warmup took 20.54 min, excluding overhead; actual Modal charge not verified.

Private Modal volume `coconut-small-artifacts:/smollm2-gpu-calibration-v1/smol-cal-three-arm-2026-20261214-a1`: persisted receipt matched result, receipt SHA-256 `c829086e7e6e9bb0c49d68e401d5e679347b8e46f3068f9cd95587ab0bfe83c4`, worker log SHA-256 `da9f7923e0810e5d875fe6fa5dbf85b829cdf69248406f139de808bd93f877b0`. All four 513.2 MiB weight files listed; receipt SHA-256 values (bytes not re-downloaded):
- Warmup: `b27a884f63227548ae78389ecbc30fe91321f568c75777da2856817c2548b766`
- cot: `9928f4aedf6f3b9151c8df5be6e57f87d794ffb3ac597825da0711a84c572b02`
- coconut: `44253bcd0a9014973b42faf6c38ea6726773b05b9df1e0a699e5c50e60ac6f8d`
- answer_only: `87603fed902b4f596d1a466940004325fb87d356b7ed8aec81998420fc11b253`

This is one development seed on 40 examples, not an independent replication of the previous two-arm screen (same seed and data). Repeat fixed protocol with seeds 2027 and 2028 before interpreting robustness; report per-seed paired differences on these same examples rather than treating them as new independent rows. Keep the test closed.

### 2026-12-14 — Three-seed SmolLM2 closeout

Same pinned source `6bf14b448f7314d9cea6ea6763e8e8dca103ff1a`, one NVIDIA L4 per run, shared warmup plus 125 updates per arm, cap 128, same 1,000 training examples and same 40 indexed dev examples. The actual training order differed across all three seeds. No held-out access. Inference times are measured development decode wall times, not an optimized serving benchmark.

| Seed | Arm | Correct / 40 | Parseable / 40 | At cap | Returned text IDs | Fit s | Dev s |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2026 | cot | 20 | 37 | 3 | 3531 | 134.38 | 141.02 |
| 2026 | coconut | 26 | 40 | 0 | 2319 | 395.75 | 280.19 |
| 2026 | answer_only | 20 | 40 | 0 | 120 | 138.78 | 5.01 |
| 2027 | cot | 26 | 39 | 1 | 3450 | 142.05 | 145.14 |
| 2027 | coconut | 22 | 40 | 0 | 2224 | 411.36 | 282.04 |
| 2027 | answer_only | 20 | 40 | 0 | 120 | 141.82 | 5.18 |
| 2028 | cot | 25 | 39 | 1 | 3570 | 144.84 | 155.61 |
| 2028 | coconut | 18 | 40 | 0 | 2357 | 427.68 | 305.29 |
| 2028 | answer_only | 20 | 40 | 0 | 120 | 147.84 | 5.22 |

Paired exact disagreements (first only / second only):

| Seed | CoT / Coconut | CoT / answer-only | Coconut / answer-only |
|---:|---:|---:|---:|
| 2026 | 4/10 | 13/13 | 14/8 |
| 2027 | 13/9 | 12/6 | 10/8 |
| 2028 | 10/3 | 13/8 | 11/13 |

Mean exact accuracy across seeds: CoT 59.2%, Coconut 55.0%, answer-only 50.0%. Coconut vs CoT seed differences: +15, −10 and −17.5 percentage points. Coconut returned 34–36% fewer visible text IDs and took 1.94–1.99× longer than CoT under full recomputation. The response-only arm used 3 text IDs/example and took 5.0–5.2 s for all 40 examples; it scored 20/40 each time with identical row-level correctness. This is not a robust accuracy gain over CoT and not evidence of generalization or latent-compute savings. Do not pool the three repeats as 120 independent examples. Carry all three arms into the Qwen compatibility/extension plan; only measure a faster cached implementation after exact output-ID parity. No model selection on held-out data.

New runs (all four weight files listed per seed, not downloaded or byte-verified; persisted receipts matched the returned results, logs hashed). Actual provider charge not verified.

- Seed 2027: [Modal app](https://modal.com/apps/fabrizziomcl/main/ap-9sYguhEGAhvYWrTK7arcjD), call `fc-01M9V5HYN6TSY716XSR679RSDQ`; volume `coconut-small-artifacts:/smollm2-gpu-calibration-v1/smol-cal-three-arm-2027-20261214-a1`. Warmup 143.31 s. Fit-order SHA-256 `9a1e68763c3f15ebb592f87bb501ae4ab8af6f880788c01a409dc70329546788`; receipt `0986196a843700ba146151b2de7e1ecd2215e244ad0e6e50ae777bc09492d22a`; log `fd2339c374ee504a1000f3a2b0bdd602fd8ced4ea6f8fb838293e78ec0e87493`. Weight hashes from receipt: warmup `eff5a3e7e0d875921cfac24ba7648cb931730896f67e7ebeefa366b05ebf5a85`, cot `e774cb1b981305d97a4594c65c8861fb45588090a4abc1998d3e65f8dd81119a`, coconut `ff068ca5c1f44d6a675ed9a21f35b990825355dfd0074a14002cfdf909a58ccd`, answer_only `2cc4d00d98d61927affc6093d57a510c9fd371e7efad2c39897040967f6fc47d`.
- Seed 2028: [Modal app](https://modal.com/apps/fabrizziomcl/main/ap-7wJftt4Wae1drNQM2Tnc6v), call `fc-01M9V5JENPXV9RYZ0ZEZS70D98`; volume `coconut-small-artifacts:/smollm2-gpu-calibration-v1/smol-cal-three-arm-2028-20261214-a1`. Warmup 146.37 s. Fit-order SHA-256 `402963f0f32c0f2cff4ebdcf3bcfca263e5f7f42a86c3025f70d94e4796dec2b`; receipt `a2106f9ab97208b53c9a00d16739d459967da3fe987096afdb358192f6c9fab0`; log `640983349817a10700ed92d85369bbd77ffc8a0aedf9752ef1be2f2dfe2bcb74`. Weight hashes from receipt: warmup `34271520a1515607e2d09e714ebee0c68f2f97908e849d3c1ff9ad349751127b`, cot `a63dd2e008c967f061b84fdf70a838bba780515a8ce053de2f9edf94ba982ee0`, coconut `eec4274e7d8091bf2d8ee805655d597a2e6f786004684258f4a643c596a06286`, answer_only `4f2c3a38db47e9eea1de4d798b3e3072e353addd51bba7415f1a1031ce0c4061`.

### 2026-12-14 — Qwen3-0.6B pretrained CPU compatibility gate

The [CPU probe](../scripts/probe_coconut_qwen3_pretrained_cpu.py) passed against [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) (`da87bfb608c14b7cf20ba1ce41287e8de496c0cd`, safetensors SHA-256 `cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba`). Windows CPU, PyTorch 2.9.1+cpu, Transformers 4.57.1; 122.35 s including snapshot verification and model load. One synthetic prompt, two latent positions, one SGD update, full recomputation with KV cache disabled. The three marker IDs (151669, 151670, 151671) use reserved vocabulary rows without shrinking the 151936-row output head.

Both latent gradients were finite and nonzero (0.080694, 0.058471). Ignored-label invariance, latent intervention, update impact, right-padding/duplicate-batch invariance, and strict post-update state-dict reload passed. Post-reload logits were exactly equal with identical greedy IDs on the checked positions. Receipt SHA-256: `10fc06bb2fdc5702dfd7d8b10786a4a15d47e4cf4d02d5448a5260be56d99864`. The `torch_dtype` deprecation warning did not affect the run.

This is compatibility evidence, not a ProntoQA score, a generated-answer parity test, or a GPU runtime measurement. No benchmark row or held-out split was accessed. Next gate: adapt the paired three-arm runner for Qwen, then exercise one tiny ProntoQA train/dev-only batch on CPU before any GPU calibration.

### 2026-12-14 — Qwen3 reference length and next-run gate

On the same 40 fixed balanced ProntoQA development rows used for SmolLM2 (order SHA-256 `cd0ecc6501f527461bee0123ed02a62f6c23591b197e1ee80b70098d2c710aa7`), all known-format Qwen3 reference completions parsed correctly. Token ranges including the appended EOS: CoT 75–95, Coconut (two latents) 47–60, answer-only 3–3. All 40/40 references per arm fit the fixed 128-token limit. These are reference lengths, not predictions. No held-out reads.

The [engineering canary](../scripts/run_qwen3_prontoqa_cpu_canary.py) uses the original Qwen3 snapshot offline, two train and two dev rows (one per class), shared CoT warmup, one AdamW update per arm, and strict stage reload with greedy ID equality. The eight-token decode cap is only a smoke check. Reserved vocabulary rows with no tokenizer mapping are not sampled. This does not validate accuracy, deployable weights, or GPU memory usage.

After the CPU canary passes, calibrate the unchanged three-arm comparison on one L4 before deciding whether to scale Qwen3: 16 balanced training rows, 4 balanced dev rows, cap 128, two optimizer updates per arm plus shared warmup; measure each stage, peak VRAM, output parsing and reproducible artifact writes. Use pinned dependencies and snapshot and no test mount. Do not extrapolate across different GPUs or treat format/accuracy from four examples as evidence. Size the longer three-seed comparison only from observed compute, memory and artifact overhead.

### 2026-12-14 — Qwen3 three-arm ProntoQA CPU canary completed

Pinned source `c11fbf03b5a2b66728ef0847c025a628e490f435`, seed 2026, Windows CPU, PyTorch 2.9.1+cpu, Transformers 4.57.1. Two balanced train and two balanced dev examples, one AdamW update for shared warmup and each arm, eight new IDs maximum. After restoring the warmup and strictly reloading each arm, it reproduced the same per-row greedy IDs. Temporary engineering checkpoints were not retained as inference models.

| Arm | Fit s | First dev decode s | Parseable / 2 | At cap / 2 | Reload greedy parity |
|---|---:|---:|---:|---:|---|
| cot | 49.73 | 31.04 | 2 | 0 | exact |
| coconut | 102.03 | 249.39 | 0 | 2 | exact |
| answer_only | 35.44 | 29.90 | 2 | 0 | exact |

Warmup 51.96 s; full canary 950.12 s including checkpoint work and repeated decode. Coconut reached the cap on both rows; no accuracy comparison or GPU-time extrapolation is supported. Test was not opened. Train order SHA-256 `67378770e754b24cc734709890d77bf269c164d27c8f073505985fdbb3d68004`; dev order `6bd2023260535b29287717fdf9e49a6baa3cc207764a05557f45a5947b6a389b`; receipt `45de1db0228ab89dc205b0d6741feb2c5564cb3c99063b6a564a07929f137c58`; log `43784c231289f0003c70bf212fb27e67309e4b9b33de01fc4a39455a9cdb0273`.

Next: one bounded L4 engineering calibration at cap 128, then decide whether the longer matched three-arm comparison is warranted.

### 2026-12-14 — Qwen3 L4 engineering calibration timed out after warmup

[Modal app](https://modal.com/apps/fabrizziomcl/main/ap-Cnz0bh8WwN4KqzaL2mSLGI), call `fc-01M9VVNADDQ3JCCYQ366YTSARJ`, run `qwen-cal-20261214-a1`, source `f0416df75d08ef85245bcde78a140357e5cb1aef`. One L4, 2 CPUs, 8 GiB RAM, 120 s startup and 1080 s server runtime bounds, no retry. Verified launch mounted only train/dev data, not the held-out set. Intended engineering scope: 16 train, 4 dev, 128-token limit; no final receipt was produced.

The persistent worker log confirms dependency preflight, CUDA Torch 2.5.1+cu124, one NVIDIA L4, and shared warmup completed in 5.598 s. The child process then reached its 935 s timeout before emitting the CoT branch fit marker. No dev comparisons or peak VRAM figures were produced. The evidence locates the stall between these log markers, not its exact cause. Inspect the host copy of the shared state, strict reload, device transfer and the first CoT optimizer step separately; add host RSS and GPU allocation logging and stage-level timeout/failure receipts before any bounded retry. Do not increase the global timeout or scale the experiment based on this run.

Private `coconut-small-artifacts:/qwen3-gpu-calibration-v1/qwen-cal-20261214-a1/worker.log` SHA-256 `d5568b525063df9fd0ceeb2f3d86e12b8192ee07a3f46600857709efe2b91e4e`; no receipt or weights listed. Actual posted Modal charge not verified. No retry or test access.

### 2026-12-15 (Lima) — Qwen timeout instrumentation, no GPU rerun

Instrumented source `d375194aebcf4268b40f92d5d34c193443207232`. Qwen emits ordered, flushed markers for the post-warmup GPU-to-host move, host state copy, strict reload, return to CUDA, first forward/backward, gradient clipping, first AdamW step, and dev scoring. Each Qwen event captures elapsed time, process RSS, available cgroup counters and CUDA allocated/reserved/peak bytes. If a child times out, the worker commits a separate private `failure.json` with the last emitted event; this is not a success receipt. SmolLM2 does not enable the CUDA diagnostic callback.

All three files compiled, and a synthetic CPU regression confirmed ordered boundaries and checkpoint reload for all three arms. CUDA counters, the exact stall location, provider-side timeout handling, and a detached launcher were not verified on GPU. No rerun, no model/data changes, and no held-out access. Do not infer a memory failure from the preexisting log. Use one bounded, separately authorized diagnostic attempt, with early stop on failure rather than raising the timeout or scaling the comparison.

### 2026-12-15 Lima: bounded Qwen post-warmup probe prepared

Source revision: `fec290a6a72c54c5cdaf4da6c26fc5427cb10e66`. The new `--diagnose-first-cot-step` mode replays the existing calibration prefix with the same pinned Qwen3 snapshot, train/dev-only inputs, warmup, in-memory state copy/strict reload and L4 container settings. It stops after the first **completed CoT AdamW step**, before any decoding, scoring or subsequent arm. No held-out data is mounted. Use a unique `qwen-diag-…` ID so the original run's artifacts stay intact. A child timeout or nonzero exit records the latest flushed stage when available; the original failed run remains unchanged.

- **Validated locally:** real PyTorch CPU with a tiny linear fixture exercised warmup, state copy, strict reload, backward and the first CoT update, and asserted that scoring never ran. Separate contract checks covered an absent completion marker and propagation of an unrelated failure. Dry-run argument paths checked all pinned input hashes on the staging files (23 mounts); no Modal calls were made during those checks. This does not establish GPU behavior or an accuracy result.
- **Launch envelope:** one L4 on Modal, existing image, 2 physical cores and 8 GiB RAM, no automatic retries, 120 s maximum startup plus 480 s maximum worker time and a 300 s child limit. At the [listed resource rates](https://modal.com/pricing), 602 seconds including scale-down is about US$0.15 gross compute; proposed operating ceiling US$0.20 pending authorization and budget check. Queue/mount wall time and posted charges are not measured here.
- **Interpretation:** a successful probe only shows that this prefix completed within the limit. A failure identifies the last recorded boundary, not automatically its root cause. Review that boundary and the host/GPU memory telemetry before changing resources or scaling. No diagnostic GPU run was launched for this entry.

### 2026-12-15 Lima: Qwen diagnostic isolated the CPU state copy

One authorized Modal L4 attempt: `qwen-diag-20261216-a1`, source `790ce28cc9088e61bd210284dc7aa16abc9cd844`, [app](https://modal.com/apps/fabrizziomcl/main/ap-eCcsTFM5VoD72ELKZ65yq2), call `fc-01M9YCNTWNAP7FJ54E17YAFYWB`. PyTorch 2.5.1+cu124, reused image, 2 physical cores, 8 GiB requested memory, no retry. Startup credits were US$16.36, with US$14.96 of workspace limit remaining. Gross compute envelope estimated at ~US$0.15 from listed rates; actual posted charge was not verified.

- Warmup fit completed in **4.732 s**. The synchronized GPU-to-host transfer also completed. Last flushed marker: `warmup_state_copy_begin` at **8.956 s** on the stage clock, with process RSS **9,628,676,096 bytes (~8.97 GiB)**, only **16.25 MiB** of live GPU tensors, 12.45 GiB GPU allocator reservation, and a prior GPU peak of ~11.13 GiB allocated. No `warmup_state_copy_end` marker followed. The child hit its **300 s** timeout before CoT reload or training. No dev scoring, no held-out mount, and no successful receipt.
- This localizes the hang to the host `copy.deepcopy(model.state_dict())` immediately after moving the warmed model to CPU. High process RSS is consistent with host-memory pressure; the cgroup counters were unavailable, so this is **not** a confirmed host OOM, eviction, or proof of the underlying memory-system behavior. Allocator reservation is not live GPU use and there is no evidence of a GPU OOM here.
- Next engineering change: replace the full host clone with a bounded streaming checkpoint written from the warmed model, then restore into the same model in-place before each arm. Verify same weights (including tied embeddings), fixed-batch logits and first-update parity on CPU before proposing another GPU probe. Do not lengthen the current timeout or change hardware to conceal the state-copy issue. No additional run was launched.

Both artifacts were read back from private volume `coconut-small-artifacts:/qwen3-gpu-calibration-v1/qwen-diag-20261216-a1/`: `failure.json` SHA-256 `01e38dc69ce903d9525e3b8ebe59b993841154f6724cbc1cdd30376cdf140f0e`; `worker.log` SHA-256 `99a188c80cd68206a825178fb36c1c76742b292bbb2c7d9dee1e711b9cd738b1`.

### 2026-12-16 Lima: Qwen per-tensor snapshot passed CPU parity

Source and regression test: `6fbb056f02fc40399d4bbd2a2860ddfefb3905e5`. Qwen now saves the post-warmup state to scratch disk one tensor at a time and restores it in place before CoT, Coconut, and answer-only training. The CUDA path no longer moves the whole warmed model to CPU or clones a second complete host state. The common warmup, arm seeds, update counts, and token budget are unchanged. The default in-memory SmolLM2 path is unchanged. Scratch files are scoped to the run; they are not exported checkpoints.

- **Validated on CPU, synthetic inputs only:** `python scripts/test_qwen_warmup_disk_parity.py` passed with PyTorch 2.9.1+cpu and Transformers 4.57.1. On a tiny tied-weight Qwen3, both paths matched fixed-input logits before each arm, every state tensor after that arm's first AdamW update, mean loss, and greedy output tokens for all three arms. Embedding/head parameter identity and a persistent integer buffer survived. The existing SmolLM2 `--self-test` also passed.
- **Not verified:** full Qwen3-0.6B CUDA snapshot/restore, memory peaks or disk wall time with real weights, and GPU accuracy or latency. No held-out data was opened.
- **Separate operational blocker:** Modal notified the workspace that its current-cycle gross usage cap was reached on December 16. This is not a posted charge or attribution to this project. No GPU job was launched and no billing settings were changed. Recheck workspace headroom and separate spending limits before an authorized GPU validation.
