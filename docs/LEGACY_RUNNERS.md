# Legacy and upstream-compatible files

These files predate the current single-L4 ProntoQA study. They are retained
for provenance and configs that still reference them, not evidence of a
successful StrategyQA, MathQA, ProsQA or GSM8K reproduction.

| Files | Intended use and limits |
| --- | --- |
| `run.py`, `coconut.py`, `dataset.py`, `args/` | Inherited multi-GPU experiment code; not the active ProntoQA runner. Follow the authors' pinned repository for an exact upstream setup. |
| `run_coconut.py` | Near twin of `run.py` with a different non-GSM generation cap (128 instead of 512). Do not interchange them when comparing metrics. |
| `new_run.py`, `new_coconut.py` | Historical experimental StrategyQA quantization/LoRA path. Latent-token vocabulary handling, checkpoint wrapping, and trainable-parameter behavior are unverified. |
| `kaggle_*.py`, `run_search.py`, `coconut_search.py`, `notebooks/` | Historical exploratory variants. Notebook source is retained; cached outputs and execution counts are cleared. |
| `data/` | Previously tracked legacy splits still referenced by inherited configs. They are not the regenerated ProntoQA inputs. Do not move or redistribute them without provenance/license and migration checks. |
| `requirements.txt`, `requirements-legacy-extras.txt` | Historical runner dependencies. Optional LoRA/quantization dependencies are separated and are not the exact scientific lock. |

The upstream README's ProntoQA evaluation example points to the ProsQA config.
For **upstream** ProntoQA, the correct config is
[`args/prontoqa_coconut_eval.yaml`](../args/prontoqa_coconut_eval.yaml).
For the **current independent run**, follow the [one-shot evaluation
procedure](PRONTOQA_HELDOUT_ONCE.md), not the legacy `torchrun` example.

No new weights, raw ProntoQA rows, credentials, or logs belong in these folders.
See the [Hub artifact index](huggingface/ARTIFACT_INDEX.md) for the model and
checkpoint lifecycle.
