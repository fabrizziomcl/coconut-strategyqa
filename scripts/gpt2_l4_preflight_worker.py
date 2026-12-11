"""Independent bounded single-L4 GPT-2 restart probe; no scientific training."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

MANIFEST_SHA = "96bb0b10bbf9e3f56757002ce37770467428f480cc59634ce5c464debd63f282"
UPSTREAM = "27273cb8cca4bb763c041a63b036d0c3b7cbbb48"
GENERATOR = "f0145b867b3c106285ec9ea1941a3f6eb7c6162d"
MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
WEIGHT_SHA = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"
VALIDATION_CAP = 8


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_preflight_data(read, expected_sha):
    """Verify provenance without opening test.json at all."""
    from prepare_prontoqa import normalize_answer, question_key
    if expected_sha != MANIFEST_SHA:
        raise ValueError("only the pinned approved full-order ProntoQA manifest is supported")
    manifest_bytes = read("manifest.json")
    if hashlib.sha256(manifest_bytes).hexdigest() != expected_sha:
        raise ValueError("manifest digest mismatch")
    manifest = json.loads(manifest_bytes)
    if (manifest.get("schema_version") != 1 or manifest.get("upstream_coconut_commit") != UPSTREAM
            or manifest.get("upstream_generator_commit") != GENERATOR
            or set(manifest.get("splits", {})) != {"train", "validation", "test"}):
        raise ValueError("incorrect ProntoQA format or revisions")
    rows = {}
    seen = set()
    for split, count in (("train", 9000), ("validation", 200)):
        raw = read(split + ".json")
        entry = manifest["splits"][split]
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"{split} digest mismatch")
        rows[split] = json.loads(raw)
        if len(rows[split]) != count or entry["selected_rows"] != count:
            raise ValueError(f"wrong {split} count")
        for row in rows[split]:
            q = question_key(row["question"])
            if (not q or q in seen or row["id"] != "prontoqa-" + hashlib.sha256(q.encode()).hexdigest()
                    or normalize_answer(row["answer"]) is None or len(row["steps"]) != 6):
                raise ValueError("invalid ProntoQA row")
            seen.add(q)
    return manifest, rows


def partition(rows):
    ordered = sorted(rows["train"], key=lambda row: row["id"])
    # Disjoint full and tail groups. Fixed sample IDs are logged; not the upstream sampler.
    groups = [ordered[i * 128:(i + 1) * 128] for i in range(4)]
    groups.append(ordered[512:552])
    return groups, sorted(rows["validation"], key=lambda row: row["id"])[:VALIDATION_CAP]


def atomic_torch(path, payload):
    import torch
    import contextlib
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as f:
            temp = Path(f.name)
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        if temp:
            with contextlib.suppress(FileNotFoundError):
                temp.unlink()


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu")
    if isinstance(value, dict):
        return type(value)((k, cpu_tree(v)) for k, v in value.items())
    if isinstance(value, (tuple, list)):
        return type(value)(cpu_tree(v) for v in value)
    return value


def split_rank_microbatches(rows, max_size=8):
    from coconut_small.gpt2_backend import rank_batch_sizes
    (rank_size, *_) = rank_batch_sizes(len(rows))
    return [[rank[i:i + max_size] for i in range(0, len(rank), max_size)]
            for rank in [rows[i:i + rank_size] for i in range(0, len(rows), rank_size)]]


def restore(path, fingerprint, net, optimizer):
    import torch
    from coconut_small.checkpoint import _restore_rng
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if (blob.get("kind"), blob.get("fingerprint"), blob.get("next_update")) != (
            "l4-preflight-v1", fingerprint, 3):
        raise ValueError("invalid preflight state or mismatched provenance")
    net.load_state_dict(blob["model"], strict=True)
    optimizer.load_state_dict(blob["optimizer"])
    _restore_rng(blob["rng"], {})
    torch.cuda.set_rng_state(blob["cuda_rng"])


def run_phase(phase, data_dir, out, upstream, manifest_sha, worker_identity, *,
              verified_snapshot=None, verified_source_hashes=None):
    import numpy as np
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from coconut_small.checkpoint import _rng_state, resume_fingerprint
    from coconut_small.gpt2_backend import load_backend, project, generated_result
    from smoke_gpt2_training_resume import state_digest
    from train_prontoqa_scientific import curriculum
    from prontoqa_calibrate import atomic_write
    if torch.cuda.device_count() != 1 or "L4" not in torch.cuda.get_device_name(0):
        raise ValueError("exactly one NVIDIA L4 is required")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    random.seed(0)
    np.random.seed(0)
    manifest, rows = verify_preflight_data(lambda file: (data_dir / file).read_bytes(), manifest_sha)
    selected, valid = partition(rows)
    del rows
    snapshot = (Path(snapshot_download(MODEL, revision=REVISION, token=False, local_files_only=True))
                if verified_snapshot is None else Path(verified_snapshot))
    hashes = {f: sha_file(snapshot / f) for f in ("model.safetensors", "config.json", "tokenizer.json")}
    if hashes["model.safetensors"] != WEIGHT_SHA:
        raise ValueError("unexpected pinned GPT-2 weight digest")
    net, tokenizer, markers, collate, model_origin = load_backend(
        upstream, UPSTREAM, MODEL, REVISION, verified_source_hashes=verified_source_hashes,
        verified_snapshot=verified_snapshot)
    net.cuda()
    epoch = curriculum()[40]
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0001, weight_decay=.01, foreach=False)
    contract = {"model": dict(model_origin, hashes=hashes),
                "data": {"manifest_sha256": manifest_sha,
                         "split_sha256": {k: v["sha256"] for k, v in manifest["splits"].items()},
                         "groups": [[row["id"] for row in group] for group in selected],
                         "validation": [row["id"] for row in valid]},
                "training": {"scope": "independent_preflight_not_scientific", "latent_cap": 6,
                             "max_microbatch": 8, "adamw": {"lr": .0001, "weight_decay": .01}},
                "software": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                             "cuda": torch.version.cuda, "numpy": np.__version__, "fp32": True,
                             "hardware": torch.cuda.get_device_name(), "script_sha256": sha_file(Path(__file__))}}
    fingerprint = resume_fingerprint(contract)

    step_records = []

    def step(index):
        net.train()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        total_loss = 0
        token_counts = []
        for rank in split_rank_microbatches(selected[index]):
            projected = [collate([project(row, tokenizer, markers, epoch, training=True)
                                  for row in micro]) for micro in rank]
            shifted = [int((batch["labels"][:, 1:] != -100).sum()) for batch in projected]
            if not all(shifted):
                raise ValueError("found a microbatch without active labels")
            token_counts.extend(shifted)
            for batch, count in zip(projected, shifted):
                actual = {k: v.cuda() for k, v in batch.items() if k != "idx" and v is not None}
                loss = net(**actual).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("non-finite loss")
                contribution = loss * (count / (4 * sum(shifted)))
                contribution.backward()
                total_loss += float(contribution.detach())
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        metrics = {"update": index, "seconds": time.monotonic() - start,
                   "loss": total_loss, "rows": len(selected[index]), "active_labels": sum(token_counts),
                   "peak_allocated": torch.cuda.max_memory_allocated(),
                   "peak_reserved": torch.cuda.max_memory_reserved()}
        step_records.append(metrics)
        atomic_write(out / f"partial-{phase}.json",
                     {"worker_identity": worker_identity, "fingerprint": fingerprint,
                      "updates": step_records})
        return metrics

    def signatures(metrics):
        return {"loss": metrics["loss"], "model": state_digest(cpu_tree(net.state_dict())),
                "adamw": state_digest(cpu_tree(optimizer.state_dict())),
                "torch_cpu_rng": state_digest(torch.random.get_rng_state()),
                "torch_cuda_rng": state_digest(torch.cuda.get_rng_state())}

    checkpoint = out / "preflight-resume.pt"
    if phase == "control":
        results = {"updates": [step(0), step(1), step(2)]}
        atomic_torch(checkpoint, {"kind": "l4-preflight-v1", "fingerprint": fingerprint,
                                "next_update": 3, "model": cpu_tree(net.state_dict()),
                                "optimizer": cpu_tree(optimizer.state_dict()),
                                "rng": _rng_state({}), "cuda_rng": torch.cuda.get_rng_state()})
        results.update(checkpoint_sha256=sha_file(checkpoint))
        results["updates"].append(step(3))
        results["reference"] = signatures(results["updates"][-1])
    elif phase == "restart":
        prior = json.loads((out / "control.json").read_text())
        if (prior["worker_identity"] == worker_identity or prior["fingerprint"] != fingerprint
                or sha_file(checkpoint) != prior["checkpoint_sha256"]):
            raise ValueError("checkpoint identity or fresh worker gate failed")
        restore(checkpoint, fingerprint, net, optimizer)
        replay = step(3)
        observed = signatures(replay)
        if prior["reference"] != observed:
            raise ValueError("fresh-process post-update replay mismatch")
        tail = step(4)
        results = {"updates": [replay, tail], "replayed_exactly": True, "reference": observed,
                   "validation": [generated_result(net, tokenizer, markers, row, epoch,
                                                   max_new_tokens=8, device="cuda")
                                  for row in valid]}
    else:
        raise ValueError("unknown preflight phase")
    results.update(fingerprint=fingerprint, contract=contract, worker_identity=worker_identity)
    atomic_write(out / (phase + ".json"), results)
