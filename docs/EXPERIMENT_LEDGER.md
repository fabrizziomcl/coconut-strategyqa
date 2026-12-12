# Experiment ledger

Status is a dated evidence record, not a live dashboard. Engineering checks
are separate from scientific runs. See the [registered protocol](PROTOCOL_REGISTRATION.md)
and the [detailed progress snapshot](PRONTOQA_RUN_STATUS.md).

| ID | Classification | Verified result |
| --- | --- | --- |
| COC-ENG-CPU-01 | Synthetic CPU smoke | [Explicit and latent training, gradient checks, and exact fresh-process CPU reload](CPU_SMOKE.md). Not a quality or speed result. |
| COC-ORIG-DATA-01 | Generator failure | The first full attempt was interrupted/timed out before the generator wrote output. No partial file was accepted. |
| COC-ORIG-DATA-02 | Short generator diagnostic | 100/100 proofs passed. Repeated 100-example outputs were byte-identical. |
| COC-ORIG-DATA-03 | Full regenerated dataset | 10,000 proofs passed; 9,000 train / 200 validation / 800 sealed test. See [provenance and hashes](PRONTOQA_DATA_PROVENANCE.md). |
| COC-ORIG-L4-CAL | Stage-zero timing calibration | One L4 processed 9,000 train rows and 200 dev rows. 71 updates, dev 89/200, about US$0.16 in credits. Not a scientific start checkpoint. |
| COC-ORIG-PRONTO-S0-A | Scientific seed 0, first tranche | Epochs 1–5 committed on one L4, around 66 min and US$1.17 credits; no test read. |
| COC-ORIG-PRONTO-S0-B | Scientific seed 0, continuation | Completed epochs 6–24 from the epoch-5 boundary on one L4. Wall time 7 h 28 min; US$7.88 credits; no test read. Epochs 23 and 24 reached 200/200 dev; neither is a held-out result. |
| COC-ORIG-PRONTO-S0-C | Scientific seed 0, interrupted continuation | Epochs 25–30 committed on one L4; epoch 31 interrupted by SIGTERM and the call returned a single-writer claim error. No terminal receipt; cause of SIGTERM not established. About 3 h 54 min and US$4.11 in Modal credits; no test read. Resume from epoch 30 requires a separately validated recovery. |
| COC-ORIG-PRONTO-S0-C-R1 | Scientific seed 0, recovery startup failure | Modal startup could not import a sibling controller module before training. App stopped, recovery volume empty, 30 prior epochs retained, no test read. Posted app charge at check: US$0.00058740. The self-contained entrypoint now imports in local isolation; provider retry was not attempted. |
| COC-EXT | Small models and ProofWriter | Planned; no scientific results or artifacts. |

For new attempts record hardware, runtime, billed compute and scope, code and
runtime revisions, source/split/model hashes, seed, schedule, selection
criterion, checkpoint/receipt hashes, and completion, failure or resume status.
Report only aggregate/sanitized evidence here; preserve private receipts separately.
