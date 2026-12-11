#!/usr/bin/env python3
"""Pinned ProntoQA planning and tiny CPU-only scientific runner contract.

The only executable training backend is synthetic; plan mode validates full input.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import platform
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prontoqa_calibrate import GENERATOR, MODEL, MODEL_REVISION, UPSTREAM, verify_data

RECIPE = {
    "revision": UPSTREAM, "yaml": "args/prontoqa_coconut.yaml",
    "epochs": 50, "epochs_per_scheduled_stage": 5, "max_latent_stage": 6,
    "thoughts_per_removed_step": 1, "pad_latents_to_max": True,
    "uniform_probability": 0.0, "seed": 0, "bf16": False,
    "upstream_rank_batch": 32, "upstream_world_size": 4, "upstream_accumulation": 1,
    "optimizer": "AdamW", "learning_rate": 0.0001, "weight_decay": 0.01,
    "optimizer_reset": "every_epoch", "preloaded_cot": False,
}


@dataclass(frozen=True)
class Epoch:
    epoch: int
    scheduled_stage: int
    latent_tokens: int
    skipped_steps: int | None  # None means skip all remaining explicit steps.


def curriculum() -> tuple[Epoch, ...]:
    result = []
    maximum = RECIPE["max_latent_stage"]
    for epoch in range(RECIPE["epochs"]):
        stage = epoch // RECIPE["epochs_per_scheduled_stage"]
        result.append(Epoch(epoch, stage, min(stage, maximum), stage if stage <= maximum else None))
    return tuple(result)


def digest(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def evidence(data_dir, manifest_sha):
    manifest, rows = verify_data(lambda name: (data_dir / name).read_bytes(), manifest_sha,
                                 load_splits=True)
    if ("no subsampling or row reordering" not in manifest.get("selection", "")
            or any(len(row["steps"]) != 6 for part in rows.values() for row in part)):
        raise ValueError("expected original-order ProntoQA with six proof steps per row")
    return {
        "classification": "verified_input_plan_only_no_gpt2_training",
        "data": {"manifest_sha256": manifest_sha,
                 "splits": {k: {"rows": len(rows[k]), "sha256": info["sha256"],
                                "source_sha256": info["source_sha256"]}
                            for k, info in manifest["splits"].items()},
                 "generator_revision": GENERATOR},
        "model": {"repo": MODEL, "weight_revision": MODEL_REVISION,
                  "tokenizer_revision": MODEL_REVISION, "weights_loaded": False},
        "recipe": RECIPE, "recipe_sha256": digest(RECIPE),
        "upstream_effective_batch": 128, "upstream_final_partial_batch": 40,
        "epochs": [asdict(e) for e in curriculum()],
    }


def fixture_rows():
    # Four artificial examples with precisely six independent supervised steps each.
    return {f"synthetic-{i}": (i + 1, tuple(5 + ((i+j) % 8) for j in range(6)), 13 + i % 2)
            for i in range(4)}


def run_tiny(output: Path, stop_after: int | None, resume: bool):
    import torch
    from coconut_small.checkpoint import ResumeProgress, load_resume, save_resume, resume_fingerprint
    from coconut_small.sampler import BatchPlan
    from smoke_coconut import END, START, THOUGHT, make_model

    schedule = curriculum()
    if stop_after is not None and not 0 < stop_after <= len(schedule):
        raise ValueError("tiny --stop-after must be between 1 and 50 optimizer updates")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(RECIPE["seed"])
    random.seed(RECIPE["seed"])
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(RECIPE["seed"])
    rows = fixture_rows()
    plan = BatchPlan(tuple(rows), RECIPE["seed"], micro_batch=2, accumulation=2)
    model = make_model()
    model.model.block.dropout.p = 0.15

    def optimizer_factory():
        return torch.optim.AdamW(model.parameters(), lr=RECIPE["learning_rate"],
                                 weight_decay=RECIPE["weight_decay"])

    def source_fingerprint():
        root = Path(__file__).resolve().parents[1]
        names = ["scripts/train_prontoqa_scientific.py", "scripts/smoke_coconut.py",
                 "src/coconut_small/core.py", "src/coconut_small/checkpoint.py",
                 "src/coconut_small/sampler.py"]
        return {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names}

    contract = {"model": {"name": "tiny-offline", "markers": [START, THOUGHT, END]},
                "data": {"kind": "synthetic", "content_sha256": digest(rows)},
                "training": {"recipe_sha256": digest(RECIPE), "batch_plan": plan.contract()},
                "software": {"code": source_fingerprint(), "python": platform.python_version(),
                             "torch": str(torch.__version__), "device": "cpu",
                             "deterministic": True}}
    optimizer = optimizer_factory()
    latest = output / "latest.pt"
    if resume:
        if not latest.is_file():
            raise ValueError("resume requested without a prior rolling checkpoint")
        progress = load_resume(latest, model, optimizer, contract)
    else:
        output.mkdir(parents=True, exist_ok=False)
        progress = ResumeProgress(0, schedule[0].scheduled_stage, 0, 0)
        save_resume(latest, model, optimizer, progress, contract)
    losses = []
    while progress.epoch < len(schedule):
        spec = schedule[progress.epoch]
        if (spec.scheduled_stage != progress.stage
                or progress.optimizer_steps != progress.epoch + progress.next_batch // 2):
            raise ValueError("saved cursor violates the tiny training schedule")
        group = plan.epoch_plan(spec.scheduled_stage, progress.epoch).next_group(progress)
        if group is None:
            if progress.epoch + 1 == len(schedule):
                break
            upcoming = schedule[progress.epoch + 1]
            if upcoming.scheduled_stage != spec.scheduled_stage:
                save_resume(output / f"end-stage-{spec.scheduled_stage:02}.pt", model, optimizer,
                            progress, contract)
            optimizer = optimizer_factory()  # The upstream runner resets even within a stage.
            progress = ResumeProgress(progress.optimizer_steps, upcoming.scheduled_stage,
                                      upcoming.epoch, 0)
            save_resume(latest, model, optimizer, progress, contract)
            continue
        if stop_after is not None and progress.optimizer_steps >= stop_after:
            break
        loss_sum = 0.0
        for batch in group.batches:
            inputs, labels = [], []
            for key in batch:
                q, steps, answer = rows[key]
                visible = () if spec.skipped_steps is None else steps[spec.skipped_steps:]
                prefix = [q, START] + [THOUGHT] * spec.latent_tokens + [END]
                suffix = [*visible, answer, 15]  # token 15 is fixture EOS.
                inputs.append(prefix + suffix)
                labels.append([-100] * len(prefix) + suffix)
            loss = model(torch.tensor(inputs), labels=torch.tensor(labels)).loss
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite synthetic loss")
            (loss / plan.accumulation).backward()
            loss_sum += float(loss.detach()) / plan.accumulation
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        progress = group.after_step
        losses.append({"step": progress.optimizer_steps, "loss": loss_sum})
        save_resume(latest, model, optimizer, progress, contract)
    completed = progress.optimizer_steps == len(schedule)
    fixture_greedy = None
    if completed:
        save_resume(output / "final.pt", model, optimizer, progress, contract)
        model.eval()
        model_input = torch.tensor([[4, START, *([THOUGHT] * 6), END]])
        with torch.no_grad():
            token = int(model(model_input).logits[0, -1, :START].argmax())
        fixture_greedy = {"new_token_ids": [token], "expected_fixture_token": 14,
                          "fixture_exact": token == 14}

    return {"classification": "synthetic_cpu_only_no_gpt2_training", "completed": completed,
            "resume_fingerprint": resume_fingerprint(contract), "progress": asdict(progress),
            "losses_this_invocation": losses, "fixture_greedy": fixture_greedy}


def gpt2_probe(data_dir, manifest_sha, upstream_dir, examples):
    """Locally cached, untrained GPT-2 validation generation; not a quality result."""
    import torch
    from coconut_small.gpt2_backend import generated_result, load_backend
    if not 1 <= examples <= 8:
        raise ValueError("GPU-free diagnostic accepts 1–8 validation rows")
    metadata = evidence(data_dir, manifest_sha)
    # All three splits passed verification; only validation records are used here.
    validation_bytes = (data_dir / "validation.json").read_bytes()
    validation = json.loads(validation_bytes)
    if hashlib.sha256(validation_bytes).hexdigest() != metadata["data"]["splits"]["validation"]["sha256"]:
        raise ValueError("validation split changed after verification")
    torch.manual_seed(RECIPE["seed"])
    net, tokenizer, markers, _, provenance = load_backend(upstream_dir, UPSTREAM, MODEL,
                                                           MODEL_REVISION)
    return {"classification": "untrained_gpt2_cpu_validation_probe_not_scientific",
            "source": provenance, "manifest_sha256": manifest_sha,
            "rows": [generated_result(net, tokenizer, markers, row, curriculum()[40],
                                      max_new_tokens=8)
                     for row in validation[:examples]]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_subparsers(dest="mode", required=True)
    full = options.add_parser("plan")
    full.add_argument("--data-dir", type=Path, required=True)
    full.add_argument("--manifest-sha", required=True)
    probe = options.add_parser("gpt2-probe")
    probe.add_argument("--data-dir", type=Path, required=True)
    probe.add_argument("--manifest-sha", required=True)
    probe.add_argument("--upstream-dir", type=Path, required=True)
    probe.add_argument("--examples", type=int, default=1)
    tiny = options.add_parser("tiny")
    tiny.add_argument("--output", type=Path, required=True)
    tiny.add_argument("--stop-after", type=int)
    tiny.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        if args.mode == "plan":
            result = evidence(args.data_dir, args.manifest_sha)
        elif args.mode == "gpt2-probe":
            result = gpt2_probe(args.data_dir, args.manifest_sha, args.upstream_dir, args.examples)
        else:
            result = run_tiny(args.output, args.stop_after, args.resume)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
