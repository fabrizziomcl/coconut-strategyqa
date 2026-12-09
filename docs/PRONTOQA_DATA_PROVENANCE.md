# ProntoQA data provenance

This project regenerates the five-hop fictional ProntoQA corpus described by
[Coconut](https://arxiv.org/abs/2412.06769). This is a recipe reproduction, not a
claim of byte identity to a dataset file distributed or evaluated by the authors.

Generate the raw corpus in [ProntoQA at the pinned revision](https://github.com/asaparov/prontoqa/tree/f0145b867b3c106285ec9ea1941a3f6eb7c6162d) (Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, default generator seed 62471893):

```sh
python run_experiment.py --model-name json --model-size dummy --ordering random \
  --num-trials 10000 --few-shot-examples 0 --ontology fictional \
  --min-hops 5 --max-hops 5 --hops-skip 1
```

For our execution we used a resumable wrapper at complete-trial boundaries;
it preserves the original trial flags, completed output order, and Python and
NumPy RNG state. An interrupted generation resumed after 50/100 trials produced
the same bytes as the unmodified 100-trial command. The first 100 examples of the
full 10,000-trial execution also matched that unmodified short run. The full
generated raw JSON SHA-256 was
`b8d969259bceb08594dfa5c3d131b8e2f1a0556622cc8ee5723aa27ca68bff5b`.
An independent check of signed conclusions and individual derivations using the
pinned upstream logical primitives passed for all 10,000 gold proofs.

Run the authors' unchanged [Meta preprocessing script](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/preprocessing/prontoqa.py) (Git blob `0e863693c50f879079b3d9451f13a1c4c35c24f4`).
Point the repository's data preparation CLI at its three output files:

```sh
python scripts/prepare_prontoqa.py \
  --train path/to/prontoqa_train.json --train-size 9000 \
  --validation path/to/prontoqa_valid.json --validation-size 200 \
  --test path/to/prontoqa_test.json --test-size 800 \
  --preserve-source-order --output-dir path/to/full-ordered-splits
```

The full bundle preserves the upstream order and boundaries exactly and adds
stable IDs. It was accepted by the same digest and schema gate used for
calibration. No normalized exact-question duplicate occurred within or between
splits. This is not a semantic or structural leakage check. Each preprocessed
row has six grouped reasoning steps.

| Split | Rows | True | False | Prepared split SHA-256 |
|---|---:|---:|---:|---|
| Train | 9,000 | 4,431 | 4,569 | `4534fb8be85bf2d4e919abcb6cfc2fc080a1d5bd3cb0565bb8b492c331ff2eb4` |
| Validation | 200 | 89 | 111 | `a5ce6763bc2483cc2c35b172271f05df69940799dc7aea57605e899cce46b6ac` |
| Test | 800 | 397 | 403 | `80bfdf50944c87d9823c81ecfd3152bbe49236f238e6da70abce61d64608cc62` |

Full manifest SHA-256:
`96bb0b10bbf9e3f56757002ce37770467428f480cc59634ce5c464debd63f282`.
The reduced pilot is not this bundle: it uses 2,000/200/400 examples with
stratified deterministic selection (seed 2026), manifest SHA-256
`35fb258f61bf8dbd36b54da661fb19f5c0ca26c12a780e7fdf5c5f26c799330e`.
This note contains no rows, runtime logs, weights, or checkpoints.
