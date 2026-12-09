"""Bounded one-L4 ProntoQA throughput pilot; not a benchmark reproduction."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import time
from pathlib import Path

UPSTREAM = "27273cb8cca4bb763c041a63b036d0c3b7cbbb48"
GENERATOR = "f0145b867b3c106285ec9ea1941a3f6eb7c6162d"
MODEL = "openai-community/gpt2"
MODEL_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
SPLIT_COUNTS = {"train": 9000, "validation": 200, "test": 800}
EFFECTIVE_BATCH = 128
EVAL_MAX_NEW_TOKENS = 128
GPU_LIMIT_SECONDS = 35 * 60
DEFAULT_MINUTES = 25
GRACE_SECONDS = 120
L4_FULL_RATE = 1.058112
PROJECT_VOLUME = "coconut-small-artifacts"
PROJECT_LEASE = "coconut-prontoqa-pilot-lease"
MOUNT = "/coconut"
UPSTREAM_ROOT = "/opt/coconut-upstream"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def safe_id(value):
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", value):
        raise ValueError("expected a lowercase slug of at most 63 characters")
    return value


def claim_execution_once(ledger, run_id):
    """Reject provider re-execution before allocating another training subprocess."""
    safe_id(run_id)
    if not ledger.put("execution:" + run_id, {"run_id": run_id}, skip_if_exists=True):
        raise RuntimeError("Execution already began; keep the existing evidence, do not replay")


def bounded_config(minutes, micro_batch, measured_steps):
    if not 5 <= minutes <= (GPU_LIMIT_SECONDS - GRACE_SECONDS) // 60:
        raise ValueError("work timeout must be between 5 and 33 minutes")
    if micro_batch not in {8, 16, 32}:
        raise ValueError("microbatch must be 8, 16 or 32")
    if not 2 <= measured_steps <= 12:
        raise ValueError("measured optimizer steps/stage must be between 2 and 12")
    return {
        "minutes": minutes, "micro_batch": micro_batch,
        "measured_steps_per_stage": measured_steps, "warmup_steps_per_stage": 1,
        "accumulation": EFFECTIVE_BATCH // micro_batch,
        "effective_batch": EFFECTIVE_BATCH, "stages": [0, 6],
    }


def verify_data(read, manifest_sha, load_splits=False, counts=None):
    """Hash the approved prepared files before dispatch and again in-container."""
    from prepare_prontoqa import normalize_answer, question_key

    counts = SPLIT_COUNTS if counts is None else counts
    if not re.fullmatch(r"[a-f0-9]{64}", manifest_sha):
        raise ValueError("expected an independently approved 64-hex manifest digest")
    raw = read("manifest.json")
    if sha(raw) != manifest_sha:
        raise ValueError("dataset manifest digest mismatch")
    manifest = json.loads(raw)
    if manifest.get("upstream_coconut_commit") != UPSTREAM or manifest.get("upstream_generator_commit") != GENERATOR:
        raise ValueError("dataset upstream revision mismatch")
    if manifest.get("schema_version") != 1 or set(manifest.get("splits", {})) != set(counts):
        raise ValueError("unknown dataset manifest schema or split set")
    seen, rows = set(), {}
    for split, count in counts.items():
        stated = manifest["splits"][split]
        raw = read(split + ".json")
        if sha(raw) != stated.get("sha256"):
            raise ValueError(f"{split}: split digest mismatch")
        data = json.loads(raw)
        if not isinstance(data, list) or len(data) != count or len(data) != stated.get("selected_rows"):
            raise ValueError(f"{split}: expected {count} verified full split rows")
        for row in data:
            q = question_key(row["question"])
            steps = row["steps"]
            if (not q or q in seen or row.get("id") != "prontoqa-" + sha(q.encode()) or
                    normalize_answer(row["answer"]) is None or not isinstance(steps, list) or
                    not steps or any(not isinstance(s, str) or not s.strip() for s in steps)):
                raise ValueError(f"{split}: invalid row or duplicate normalized question")
            seen.add(q)
        if load_splits:
            rows[split] = data
    return manifest, rows


def atomic_write(path, result):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(json_bytes(result))
    tmp.replace(path)


def configure_features(source, tok, stage, start, end, latent, *, training):
    """Training/eval text contract of pinned upstream dataset.py, without its fork pool."""
    q = tok.encode(source["question"] + "\n", add_special_tokens=True)
    n = len(q) + stage + 2
    ids = q + [start] + [latent] * stage + [end]
    row = {"idx": 0}
    if training:
        for step in source["steps"][stage:]:
            ids.extend(tok.encode(step + "\n", add_special_tokens=False))
        ids.extend(tok.encode("### " + source["answer"], add_special_tokens=False) + [tok.eos_token_id])
        row["labels"] = [-100] * n + ids[n:]
    row.update(input_ids=ids, attention_mask=[1] * len(ids), position_ids=list(range(len(ids))))
    return row


def benchmark(data_dir, manifest_sha, out, cfg, time_limit):
    import subprocess
    import sys

    start_clock = time.monotonic()
    deadline = start_clock + time_limit
    result = {"scope": "timing_only_no_accuracy_claim", "status": "running",
              "model": MODEL, "model_revision": MODEL_REVISION, "upstream": UPSTREAM,
              "dataset_manifest_sha256": manifest_sha, "configuration": cfg,
              "deviations": ["single L4 / no NCCL or FSDP", "microbatch accumulation",
                             "representative sampled steps, not full epochs",
                             "stage 6 follows a brief stage-0 timing run, not the trained curriculum",
                             "no checkpoint is eligible for scientific continuation"],
              "seed": 0, "bf16": False, "fp32": True, "tf32_allowed": False,
              "stage_results": []}
    record = out / "measurement.json"

    def save():
        result["elapsed_seconds"] = time.monotonic() - start_clock
        atomic_write(record, result)

    def check_deadline():
        if time.monotonic() >= deadline:
            raise TimeoutError("calibration deadline exceeded")

    try:
        manifest, rows = verify_data(lambda n: (data_dir / n).read_bytes(), manifest_sha, True)
        result["data_split_sha256"] = {k: v["sha256"] for k, v in manifest["splits"].items()}
        if subprocess.check_output(["git", "-C", UPSTREAM_ROOT, "rev-parse", "HEAD"], text=True).strip() != UPSTREAM:
            raise RuntimeError("wrong Meta code revision")
        sys.path.insert(0, UPSTREAM_ROOT)
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from coconut import Coconut
        from dataset import MyCollator

        if torch.cuda.device_count() != 1 or "L4" not in torch.cuda.get_device_name(0):
            raise RuntimeError("expected exactly one NVIDIA L4")
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        torch.set_num_threads(4)
        result.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                      transformers=transformers.__version__, torch_cuda=torch.version.cuda)
        save()
        model = AutoModelForCausalLM.from_pretrained(MODEL, revision=MODEL_REVISION, use_safetensors=True)
        tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
        tok.pad_token = tok.eos_token
        for token in ("<|start-latent|>", "<|end-latent|>", "<|latent|>"):
            if tok.add_tokens(token) != 1:
                raise ValueError("latent token already in GPT-2 tokenizer")
        start, end, thought = [tok.convert_tokens_to_ids(x) for x in
                               ("<|start-latent|>", "<|end-latent|>", "<|latent|>")]
        model.resize_token_embeddings(len(tok))
        target = tok.convert_tokens_to_ids("<<")
        with torch.no_grad():
            for idx in (start, end, thought):
                model.get_input_embeddings().weight[idx].copy_(model.get_input_embeddings().weight[target])
                model.lm_head.weight[idx].copy_(model.lm_head.weight[target])
        net = Coconut(model, thought, start, end, tok.eos_token_id).cuda()
        if next(net.parameters()).dtype != torch.float32:
            raise ValueError("the pinned ProntoQA precision is float32")
        collate = MyCollator(tok, latent_id=thought, label_pad_token_id=-100)
        rng = random.Random(0)
        selected = rng.sample(rows["train"], EFFECTIVE_BATCH * (cfg["measured_steps_per_stage"] + 1))
        valid = rng.sample(rows["validation"], 8)
        result["training_ids"] = [r["id"] for r in selected]
        result["validation_ids"] = [r["id"] for r in valid]
        save()
        for stage in cfg["stages"]:
            net.train()
            optimizer = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.01)
            sizes, seconds, losses = [], [], []
            torch.cuda.reset_peak_memory_stats()
            for group in range(cfg["measured_steps_per_stage"] + 1):
                check_deadline()
                torch.cuda.synchronize()
                t0 = time.monotonic()
                padded, active, loss_sum = 0, 0, 0.0
                for offset in range(0, EFFECTIVE_BATCH, cfg["micro_batch"]):
                    check_deadline()
                    i = group * EFFECTIVE_BATCH + offset
                    samples = selected[i:i + cfg["micro_batch"]]
                    batch = collate([configure_features(x, tok, stage, start, end, thought, training=True)
                                     for x in samples])
                    batch.pop("idx", None)
                    padded += batch["input_ids"].numel()
                    active += int(batch["attention_mask"].sum())
                    batch = {k: v.cuda() for k, v in batch.items()}
                    loss = net(**batch).loss
                    if not bool(torch.isfinite(loss)):
                        raise RuntimeError("nonfinite training loss")
                    (loss / cfg["accumulation"]).backward()
                    loss_sum += loss.detach().item()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                wall = time.monotonic() - t0
                if group:
                    seconds.append(wall)
                    sizes.append({"padded_tokens": padded, "nonpadding_tokens": active})
                    losses.append(loss_sum / cfg["accumulation"])
                print(f"stage {stage}, step {group}: {wall:.3f}s", flush=True)
            del optimizer
            sample_seconds, generated_tokens = [], []
            net.eval()
            with torch.no_grad():
                for i, row in enumerate(valid):
                    check_deadline()
                    prompt = configure_features(row, tok, stage, start, end, thought, training=False)["input_ids"]
                    ids = torch.tensor([prompt], device="cuda")
                    torch.cuda.synchronize()
                    tick = time.monotonic()
                    generated = net.generate(ids, torch.ones_like(ids), max_new_tokens=EVAL_MAX_NEW_TOKENS, synced_gpus=False)
                    torch.cuda.synchronize()
                    if i:
                        sample_seconds.append(time.monotonic() - tick)
                        generated_tokens.append(generated.shape[-1] - len(prompt))
            result["stage_results"].append({
                "stage": stage, "optimizer_step_seconds": seconds, "median_step_seconds": statistics.median(seconds),
                "tokens_per_step": sizes, "measured_step_losses": losses,
                "eval_batch_size": 1, "eval_max_new_tokens": EVAL_MAX_NEW_TOKENS,
                "eval_seconds": sample_seconds, "eval_visible_generated_tokens": generated_tokens,
                "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
            })
            save()
        check_deadline()
        # Round-trip small manifest and exact model weights on the same pinned architecture.
        # No checkpoint is selected by performance or reused across studies.
        snapshot = out / "engineering-only.pt"
        prompt = configure_features(valid[0], tok, 6, start, end, thought, training=False)["input_ids"]
        ids = torch.tensor([prompt], device="cuda")
        with torch.no_grad():
            before = net.generate(ids, torch.ones_like(ids), max_new_tokens=8, synced_gpus=False)
        torch.save(net.state_dict(), snapshot.with_suffix(".tmp"))
        snapshot.with_suffix(".tmp").replace(snapshot)
        with snapshot.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        weights = torch.load(snapshot, weights_only=True, map_location="cpu")
        net.load_state_dict(weights, strict=True)
        with torch.no_grad():
            after = net.generate(ids, torch.ones_like(ids), max_new_tokens=8, synced_gpus=False)
        if not torch.equal(before, after):
            raise RuntimeError("reloaded weights changed deterministic greedy output")
        result["engineering_weights"] = {"filename": snapshot.name, "sha256": digest, "strict_load": True, "greedy_roundtrip_identical": True,
                                         "bytes": snapshot.stat().st_size}
        result["status"] = "completed"
        save()
    except Exception as exc:
        result.update(status="failed", error_type=type(exc).__name__)
        save()
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--manifest-sha", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--minutes", type=int, default=DEFAULT_MINUTES)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--measured-steps", type=int, default=3)
    p.add_argument("--seconds", type=int, required=True)
    a = p.parse_args()
    if not 1 <= a.seconds <= a.minutes * 60:
        p.error("worker seconds must fit authorized outer work timeout")
    benchmark(a.data_dir, a.manifest_sha, a.out, bounded_config(a.minutes, a.micro_batch, a.measured_steps), a.seconds)
