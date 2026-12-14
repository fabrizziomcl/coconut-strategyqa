# Coconut

This repository is an independent reproduction and extension based on the
[original Coconut implementation](https://github.com/facebookresearch/coconut/tree/27273cb8cca4bb763c041a63b036d0c3b7cbbb48)
for [Training Large Language Models to Reason in a Continuous Latent Space](https://arxiv.org/abs/2412.06769v4)
by Hao et al. Coconut feeds hidden states back into the model as continuous
reasoning steps instead of decoding every intermediate step into text.

![Original Coconut diagram showing the transition from language reasoning to continuous latent reasoning](assets/coconut.png)

*Original Coconut figure, from the authors' repository.*

## This reproduction

The first target is the GPT-2 Coconut arm of Table 1 on ProntoQA. We use
regenerated five-hop ProntoQA data and adapt the released four-rank recipe to
one NVIDIA L4. This is not a claim of numerical equivalence to the original
FSDP run. SmolLM2, Qwen3, and ProofWriter are planned extensions with separate acceptance criteria.

- [Run report and protocol](docs/PRONTOQA_RUN_STATUS.md) and [experiment ledger](docs/EXPERIMENT_LEDGER.md)
- [Data provenance](docs/PRONTOQA_DATA_PROVENANCE.md) and [scientific runner](docs/PRONTOQA_SCIENTIFIC_RUNNER.md)
- [Checkpoint selection and sealed test procedure](docs/PRONTOQA_HELDOUT_ONCE.md)
- [Follow-up protocol](docs/COCONUT_EXTENSION_PROTOCOL.md) for token accounting, small backbones, and ProofWriter
- [Hugging Face artifact index](docs/huggingface/ARTIFACT_INDEX.md) for the model cards, inference weights, and private resume checkpoints

## Getting Started

Clone this reproduction and switch to the review branch:

```bash
git clone --branch review/coconut-prontoqa-hub-20261211 https://github.com/fabrizziomcl/coconut-strategyqa.git
cd coconut-strategyqa
```

For an offline smoke test, use Python 3.12 and CPU PyTorch 2.5.1:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python scripts/smoke_coconut.py
```

The smoke test uses synthetic inputs, so it does not require a GPU, a pretrained
checkpoint, or a Weights & Biases account. See [the smoke protocol](docs/CPU_SMOKE.md)
for expected output. The [research runtime lock](runtime-lock/prontoqa-cu124.lock)
describes the scientific GPU environment, not the CPU smoke.

The sections below preserve the original project's data, configuration, and
experiment guidance as an upstream reference. The root `requirements.txt`
and the `torchrun` commands are for [legacy runners](docs/LEGACY_RUNNERS.md),
not for the active single-L4 run. The upstream runner uses Weights & Biases;
the independent smoke and scientific runner do not require it.

## Data

The data for training and evaluation should be presented as a json file like below:

```python
[
  {
    "question": "...",
    "answer": "...",
    "steps": ["...", "...", ...]
  },
  ...
]
```

The file should contain a list of data points. Each data point is composed of a question (str), an answer (str), and a list of steps (str), where each of them is a string.

For example, you can download and process the [GSM8K](https://arxiv.org/abs/2110.14168) dataset (with [augmented training and validation sets](https://github.com/da03/Internalize_CoT_Step_by_Step/tree/e06a32ee5e4cd117171daeb4755d2a97ece62761/data/gsm8k)) by running:

```bash
bash preprocessing/gsm_icot.bash
```

## Arguments (upstream reference)

The configuration of a run should be specified in a yaml file (an example can be found [here](args/gsm_coconut.yaml)).

- **General settings**

  - **project**: Project name for wandb
  - **save_path**: Your path to store the checkpoints
  - **only_eval**: If true, only load a model and test on the data from `val_path` (must used along with `load_model_path`). Otherwise, train the model on `train_path` and test on `val_path` after every epoch.

- **Method**
  - **coconut**: Train coconut model
  - **cot**: Train cot model
  - **no_thoughts**: Train coconut (w/o thought) model
  - **no_cot**: Train no-cot model

- **Training settings**

  - **c_thought**: Number of continuous thoughts for each reasoning step
  - **epochs_per_stage**: Number of epochs for every training stage
  - **max_latent_stage**: The maximum number of training stages (in addition to the initial stage)
  - **pad_latent_to_max**: If the number of reasoning steps is fewer than the index of current training stage, pad the number of continuous thoughts.
  - **save_only_improve**: Save the model only when there the best validation accuracy is updated. Recommended to set `False` for Coconut model training, because otherwise the checkpoints in the last stage might not get saved.
  - **uniform_prob**: The probability to mix data from other stages. 0 for standard experiment, 0.3 for analysis experiment.
  - **model_id**: Huggingface model id to load as the initialization, e.g., `openai-community/gpt2`
  - **load_model_path**: The path to a checkpoint to load. Used in two cases: (1) for evaluation (2) to initialize coconut from a CoT-tuned model.
  - **seed**: Random seed.
  - **resume**: The epoch to resume. Can be used when we want to skip the initial training stages.
  - **bf16**: Whether to use bf16 training.
  - **train_path**: Path to the training set.
  - **val_path**: Path to the validation or test set (depending on `only_eval`)
  - **reset_optimizer**: Whether to reset the optimizer. In the pinned ProntoQA training loop this resets AdamW at every epoch, not just on stage changes.
  - **batch_size_training**: Batch size to train the model per GPU.
  - **debug**: If true, there is no wandb and model saving. A subset of data will be used.
  - **gradient_accumulation_steps**: Gradient accumulation steps
  - **num_epochs**: Maximum number of training epochs.
  - **lr**: Learning rate
  - **weight_decay**: Weight decay

## Training (upstream reference)

Run the following commands (replacing `N_GPUS` and `PATH_TO_ARGS`):

```
torchrun --nnodes 1 --nproc_per_node N_GPUS run.py PATH_TO_ARGS
```

## Reproducing the Original Experiments

The commands below are the upstream examples, not results obtained in this repository. They assume four 80 GB A100 GPUs. If you change the process count, batch size, or gradient accumulation, report that departure from the upstream setup.

### GSM8K

Preprocessing data:

```bash
bash preprocessing/gsm_icot.bash
```

First train the model with CoT (as the stage 0 training)

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/gsm_cot.yaml
```

Select a checkpoint as the initialization of Coconut (the validation accuracy is expected to be around 40%). Replace the `load_model_path` in the [args/gsm_coconut.yaml](args/gsm_coconut.yaml) with your selected checkpoint, and run:

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/gsm_coconut.yaml
```

Find the checkpoint with best validation accuracy, and put the path as `load_model_path` in [args/gsm_coconut_eval.yaml](args/gsm_coconut_eval.yaml). To evaluate:

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/gsm_coconut_eval.yaml
```

### ProntoQA

For the current single-L4 experiment, follow the [data provenance guide](docs/PRONTOQA_DATA_PROVENANCE.md) and the [separate test protocol](docs/PRONTOQA_HELDOUT_ONCE.md). The commands here describe the upstream workflow.

Clone the official [github repo](https://github.com/asaparov/prontoqa/tree/f0145b867b3c106285ec9ea1941a3f6eb7c6162d) of [ProntoQA](https://arxiv.org/pdf/2210.01240) and generate a raw dataset with:

```bash
cd prontoqa
python run_experiment.py --model-name json --model-size dummy --ordering random --num-trials 10000 --few-shot-examples 0 --ontology fictional --min-hops 5 --max-hops 5 --hops-skip 1
```

Then copy the generated `5hop_0shot_random.json` file to `data` directory, and preprocess the dataset with:

```bash
python preprocessing/prontoqa.py
```

Then run the following to train the model:
```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/prontoqa_coconut.yaml
```

Find the checkpoint with best validation accuracy, and put the path as `load_model_path` in [args/prontoqa_coconut_eval.yaml](args/prontoqa_coconut_eval.yaml). To evaluate:

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/prontoqa_coconut_eval.yaml
```

### ProsQA

The ProsQA dataset is at [data/prosqa_*.json](data).

Then run the following to train the model:
```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/prosqa_coconut.yaml
```

Find the checkpoint with best validation accuracy, and put the path as `load_model_path` in [args/prosqa_coconut_eval.yaml](args/prosqa_coconut_eval.yaml). To evaluate:

```bash
torchrun --nnodes 1 --nproc_per_node 4 run.py args/prosqa_coconut_eval.yaml
```

## Citation
Please cite the original Coconut paper:
```bibtex
@article{hao2024training,
  title={Training Large Language Models to Reason in a Continuous Latent Space},
  author={Hao, Shibo and Sukhbaatar, Sainbayar and Su, DiJia and Li, Xian and Hu, Zhiting and Weston, Jason and Tian, Yuandong},
  journal={arXiv preprint arXiv:2412.06769},
  year={2024}
}
```

## License
The code is released under the [MIT License](LICENSE). Model and dataset terms are separate.
