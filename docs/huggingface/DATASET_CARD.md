---
tags:
- logical-reasoning
- proof-steps
---

# Coconut small reasoning benchmark — card template

**Draft only. No dataset published.** A dataset release requires source terms and redistribution review; if not permitted, ship a preparation script and manifest only.

## Source and processing
Pin the upstream dataset or generator, revision, license, original citation, preprocessing version and output checksums. Define how proof steps are selected and ordered, which examples are excluded, and whether the task is binary entailment/refutation or includes unknown answers. Label ProntoQA anchor and ProofWriter extension as distinct datasets.

## Fields and partitions
Document schema: stable ID, question (including facts/rules where applicable), proof steps, normalized answer and optional source/theory/depth metadata. Give one valid example, counts by split/label/depth, split assignment/grouping, overlap checks and unsupported or ambiguous examples. Keep all examples from a theory together when grouping is available.

## Usage and limitations
Give exact prepare and score commands, versioned split hashes and known biases from synthetic wording, depth coverage and proof linearization. No real user data is needed.
