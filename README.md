# Coconut: ProntoQA replication and small-model extensions

An independent replication of [Training Large Language Models to Reason in a
Continuous Latent Space](https://arxiv.org/abs/2412.06769v4). The first target is
the GPT-2 Coconut arm of Table 1 on ProntoQA. Our run adapts the released recipe
to one NVIDIA L4, rather than claiming exact four-device FSDP parity. SmolLM,
Qwen, and ProofWriter are planned extensions, not completed experiments.

Start with the [current run report](docs/PRONTOQA_RUN_STATUS.md) and
[experiment ledger](docs/EXPERIMENT_LEDGER.md). The report is a dated snapshot,
not a live progress page. The final 800-example test is not scored in it.

## Smoke test without a GPU or account

From a clean clone, using Python 3.12 (POSIX commands):

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python scripts/smoke_coconut.py
```

The smoke test uses a random tiny model and synthetic inputs; it does not
download model weights, use Weights & Biases, or require credentials. More checks:

```sh
PYTHONPATH=scripts:src:tests python -m unittest discover -s tests -p 'test_*.py'
```

The full dependency tests also need the versions in the
[research runtime lock](runtime-lock/prontoqa-cu124.lock); they skip tests for
missing optional stacks in the minimal CPU environment. The root
`requirements.txt` is for older distributed runners, not this scientific run.

## Reproduction guide

1. [Regenerate and pin ProntoQA](docs/PRONTOQA_DATA_PROVENANCE.md).
2. [Freeze the protocol, train, and resume by verified epoch](docs/PRONTOQA_SCIENTIFIC_RUNNER.md).
3. [Select from 50 complete dev receipts, then evaluate the sealed test once](docs/PRONTOQA_HELDOUT_ONCE.md).
4. [Find model cards, inference weights, and private resume snapshots](docs/huggingface/ARTIFACT_INDEX.md).
   GitHub contains code and documentation, not newly trained checkpoints.
5. [Compare the released recipe and our adaptation](docs/PRONTOQA_FAITHFUL_GAP_AUDIT.md).
   [Legacy experiments](docs/LEGACY_RUNNERS.md) are kept for provenance and
   are not supported entry points for this run.

The scientific commands do not authorize a paid launch, and the offline smoke
does not establish the paper's accuracy, token count, or speed.

## Citation and license

Cite Hao et al., *Training Large Language Models to Reason in a Continuous
Latent Space* ([arXiv:2412.06769](https://arxiv.org/abs/2412.06769)).
Original code: [Meta's pinned release](https://github.com/facebookresearch/coconut/tree/27273cb8cca4bb763c041a63b036d0c3b7cbbb48).
Code license: [MIT](LICENSE). Dataset and model terms are separate.
