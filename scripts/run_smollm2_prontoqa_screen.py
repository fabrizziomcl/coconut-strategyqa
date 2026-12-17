"""Development-only, matched SmolLM2 CoT vs two-latent Coconut screening."""
from __future__ import annotations
import argparse
import copy
import gc
import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path

import torch
import transformers
from probe_coconut_smollm2_pretrained_cpu import REPO, REV, MARKERS, forward

SEED = 2026
ACCUM = 8
LR = 2e-5
CAP = 128
BASE_SHA = "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1"


def encode(tok, row, k, markers, training=True, answer_only=False):
    x = tok.encode(row["question"].strip() + "\n", add_special_tokens=False)
    if k:
        st, en, latent = markers
        pos = tuple(range(len(x) + 1, len(x) + k + 1))
        x += [st] + [latent] * k + [en]
    else:
        pos = ()
    n = len(x)
    if training:
        answer = str(row["answer"]).strip().title()
        proof = "" if answer_only else "".join(str(s).strip()+"\n" for s in row["steps"][k:])
        completion = proof+"### "+answer
        x += tok.encode(completion, add_special_tokens=False) + [tok.eos_token_id]
    return x, n, pos


def loss_for(model, tok, row, k, markers, device, answer_only=False):
    ids, n, pos = encode(tok, row, k, markers, answer_only=answer_only)
    x = torch.tensor([ids], device=device)
    labels = x[:, 1:].clone()
    labels[:, :n-1] = -100
    logits, _ = forward(model, x, torch.ones_like(x), pos)
    return torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), labels.flatten()), len(ids)


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def train_block(model, tok, rows, k, markers, device, accum=ACCUM, *, answer_only=False, seed=SEED, trace=None):
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    model.train()
    if trace: trace('optimizer_init_begin')
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    if trace: trace('optimizer_init_end')
    totals = {"examples": 0, "updates": 0, "sequence_tokens": 0, "example_mean_loss": 0.0}
    sync(device)
    t = time.perf_counter()
    for i in range(0, len(rows), accum):
        batch = rows[i:i+accum]
        opt.zero_grad(set_to_none=True)
        for j, row in enumerate(batch):
            first = trace if i == 0 and j == 0 else None
            if first: first('first_forward_begin')
            loss, n = loss_for(model, tok, row, k, markers, device, answer_only)
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            if first: first('first_forward_end'); first('first_backward_begin')
            (loss/len(batch)).backward()
            if first: first('first_backward_end')
            totals["examples"] += 1
            totals["sequence_tokens"] += n
            totals["example_mean_loss"] += float(loss.detach())
        if trace and i == 0: trace('first_grad_clip_begin')
        g = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
        if not torch.isfinite(g):
            raise ValueError("non-finite gradient")
        if trace and i == 0: trace('first_grad_clip_end'); trace('first_optimizer_step_begin')
        opt.step()
        if trace and i == 0: trace('first_optimizer_step_end')
        totals["updates"] += 1
    sync(device)
    totals["seconds"] = time.perf_counter()-t
    totals["example_mean_loss"] /= totals["examples"]
    totals["peak_allocated_bytes"] = torch.cuda.max_memory_allocated() if device == "cuda" else None
    return totals


@torch.inference_mode()
def score(model, tok, rows, k, markers, device, cap=CAP, *, per_example=False):
    model.eval()
    out = {"exact": 0, "examples": len(rows), "cap_hits": 0, "unparseable": 0,
           "returned_ids": 0, "mean_latent_positions": k}
    sync(device)
    t = time.perf_counter()
    if per_example:
        out['rows'] = []
    for i, row in enumerate(rows):
        ids, _, pos = encode(tok, row, k, markers, training=False)
        pred = []
        for _ in range(cap):
            x = torch.tensor([ids+pred], device=device)
            logits, _ = forward(model, x, torch.ones_like(x), pos)
            nxt = int(logits[0, -1].argmax())
            pred.append(nxt)
            if nxt == tok.eos_token_id:
                break
        out["cap_hits"] += pred[-1] != tok.eos_token_id
        out["returned_ids"] += len(pred)
        text = tok.decode(pred, skip_special_tokens=True)
        answer = text.rsplit("###", 1)[-1].strip().lower() if "###" in text else None
        if answer not in ("true", "false"):
            out["unparseable"] += 1
        correct = answer == str(row["answer"]).strip().lower()
        out["exact"] += correct
        if per_example:
            out["rows"].append({"index": i, "exact": correct, "parseable": answer in ("true", "false"),
                                "cap_hit": pred[-1] != tok.eos_token_id, "returned_ids": len(pred)})
    sync(device)
    out["seconds"] = time.perf_counter()-t
    return out


def save_stage(directory, name, model, stage):
    target = directory / (name + '.pt')
    if target.exists():
        raise FileExistsError(target)
    with tempfile.NamedTemporaryFile(dir=directory, prefix='.tmp-', delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with path.open("wb") as stream:
            torch.save({'schema': 'smollm2-screen-stage-v1', 'stage': name, 'revision': REV,
                        'statistics': stage, 'model': model.state_dict()}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # Directory is uniquely allocated once per run; never replace existing outputs.
        if target.exists():
            raise FileExistsError(target)
        os.rename(path, target)
    finally:
        if path.exists():
            path.unlink()
    with target.open('rb') as f:
        return {'filename': target.name, 'sha256': hashlib.file_digest(f, 'sha256').hexdigest()}


class DiskWarmupState:
    """Local, short-lived snapshot; at most one value staged in host RAM."""
    def __init__(self, model, directory):
        self.directory = Path(directory)
        self.directory.mkdir()
        self.spec = {}
        for i, (name, tensor) in enumerate(model.state_dict().items()):
            if not isinstance(tensor, torch.Tensor) or tensor.layout != torch.strided:
                raise TypeError(f"unsupported state entry: {name}")
            self.spec[name] = (i, tuple(tensor.shape), tensor.dtype)
            # A clone of one contiguous value avoids writing a larger backing storage.
            if tensor.device.type == "cpu" or not tensor.is_contiguous():
                host = tensor.detach().to("cpu", copy=True, memory_format=torch.contiguous_format)
            else:
                host = tensor.detach().cpu()
            torch.save(host, self.directory / f"{i}.pt")
            del host

    @torch.no_grad()
    def restore(self, model):
        state = model.state_dict()
        if state.keys() != self.spec.keys():
            raise ValueError("warmup state keys do not match")
        for name, (i, shape, dtype) in self.spec.items():
            target = state[name]
            if tuple(target.shape) != shape or target.dtype != dtype:
                raise ValueError(f"warmup destination mismatch: {name}")
            saved = torch.load(self.directory / f"{i}.pt", map_location="cpu", weights_only=True)
            if not isinstance(saved, torch.Tensor) or tuple(saved.shape) != shape or saved.dtype != dtype:
                raise ValueError(f"warmup snapshot mismatch: {name}")
            # Copy rather than reassign Parameters, preserving ties and device placement.
            target.copy_(saved, non_blocking=False)
            del saved


def paired(model, tok, train, validation, markers, device, *, accum=ACCUM, cap=CAP, artifacts=None, train_probe=None, three_arm=False, seed=SEED, trace=None, disk_snapshot=None):
    def emit(label):
        if trace: trace(label)

    if disk_snapshot is not None and artifacts is not None:
        raise ValueError('disk snapshot path does not support persistent arm artifacts')

    emit('initial_device_transfer_begin')
    model = model.to(device)
    emit('initial_device_transfer_end')
    warm = train_block(model, tok, train, 0, markers, device, accum, seed=seed)
    if device == "cuda":
        print(json.dumps({"stage": "warmup", "fit_seconds": warm["seconds"]}), flush=True)
    if disk_snapshot is None:
        emit('warmup_to_host_begin')
        model.cpu()
        emit('warmup_to_host_end')
        emit('warmup_state_copy_begin')
        state = copy.deepcopy(model.state_dict())
        emit('warmup_state_copy_end')
    else:
        model.zero_grad(set_to_none=True)
        emit('warmup_snapshot_write_begin')
        state = DiskWarmupState(model, disk_snapshot)
        emit('warmup_snapshot_write_end')
    metrics = {"warmup_explicit_cot_shared": warm}
    if artifacts:
        warm["checkpoint"] = save_stage(artifacts, "warmup", model, warm)
    arms = [("cot", 0), ("coconut", 2)]
    if three_arm:
        arms.append(("answer_only", 0))
    for arm, k in arms:
        if disk_snapshot is None:
            emit(f'{arm}.host_reload_begin')
            model.load_state_dict(state, strict=True)
            emit(f'{arm}.host_reload_end')
            emit(f'{arm}.device_transfer_begin')
            model = model.to(device)
            emit(f'{arm}.device_transfer_end')
        else:
            emit(f'{arm}.snapshot_restore_begin')
            state.restore(model)
            emit(f'{arm}.snapshot_restore_end')
        track = (lambda label: emit(f'{arm}.{label}')) if trace else None
        fit = train_block(model, tok, train, k, markers, device, accum, answer_only=arm == 'answer_only', seed=seed, trace=track)
        emit(f'{arm}.fit_end')
        if artifacts:
            model.cpu()
            fit["checkpoint"] = save_stage(artifacts, arm, model, fit)
            model.to(device)
        if device == "cuda":
            print(json.dumps({"stage": arm, "fit_seconds": fit["seconds"]}), flush=True)
        emit(f'{arm}.dev_begin')
        eval_ = score(model, tok, validation, k, markers, device, cap, per_example=three_arm)
        if device == "cuda":
            print(json.dumps({"stage": arm, "dev": eval_}), flush=True)
        emit(f'{arm}.dev_end')
        metrics[arm] = {"train": fit, "dev": eval_}
        if train_probe is not None:
            metrics[arm]["train_probe"] = score(model, tok, train_probe, k, markers, device, cap)
        for name in ("examples", "updates"):
            assert metrics[arm]["train"][name] == warm[name]
        if disk_snapshot is None:
            model.cpu()
        else:
            model.zero_grad(set_to_none=True)
        gc.collect()
    assert metrics["cot"]["train"]["updates"] == metrics["coconut"]["train"]["updates"]
    return metrics


class ToyTokenizer:
    eos_token_id = 2

    def encode(self, text, add_special_tokens=False):
        return [10 + (ord(ch) % 40) for ch in text]

    def decode(self, tokens, skip_special_tokens=True):
        return ""


def self_test():
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=1, num_attention_heads=2,
                                   num_key_value_heads=2, max_position_embeddings=128)
    model = transformers.LlamaForCausalLM(cfg)
    rows = [{"question": q, "steps": ["A", "B", "C"], "answer": a}
            for q, a in [("A?", "True"), ("B?", "False"), ("C?", "True")]]
    tok = ToyTokenizer()
    markers = (3, 4, 5)
    for k in (0, 2):
        ids, n, pos = encode(tok, rows[0], k, markers)
        expected = tok.encode("".join(x+"\n" for x in rows[0]["steps"][k:])+"### True")+[2]
        assert ids[n:] == expected and len(pos) == k
    with tempfile.TemporaryDirectory() as folder:
        d = Path(folder)
        no_cot, n, pos = encode(tok, rows[0], 0, markers, answer_only=True)
        assert no_cot[n:] == tok.encode("### True") + [2] and not pos
        events = []
        result = paired(model, tok, rows[:2], rows[2:], markers, "cpu", accum=2,
                        cap=2, artifacts=d, three_arm=True, seed=2027, trace=events.append)
        boundaries = ['warmup_to_host_begin', 'warmup_to_host_end', 'warmup_state_copy_begin',
                      'warmup_state_copy_end', 'cot.host_reload_begin', 'cot.host_reload_end',
                      'cot.device_transfer_begin', 'cot.device_transfer_end', 'cot.first_forward_begin',
                      'cot.first_forward_end', 'cot.first_backward_begin', 'cot.first_backward_end',
                      'cot.first_optimizer_step_begin', 'cot.first_optimizer_step_end', 'cot.fit_end']
        assert all(events.count(k) == 1 for k in boundaries)
        order = [events.index(k) for k in boundaries]
        assert order == sorted(order)
        for arm in ("cot", "coconut", "answer_only"):
            assert result[arm]["dev"]["rows"][0]["index"] == 0
            assert result[arm]["train"]["updates"] == 1
        assert result["answer_only"]["train"]["sequence_tokens"] < result["cot"]["train"]["sequence_tokens"]
        for name in ("warmup", "cot", "coconut", "answer_only"):
            restored = torch.load(d/(name+".pt"), map_location="cpu", weights_only=True)
            assert restored["stage"] == name and set(restored["model"]) == set(model.state_dict())
    assert result["cot"]["train"]["updates"] == result["coconut"]["train"]["updates"] == 1
    assert result["cot"]["dev"]["examples"] == result["coconut"]["dev"]["examples"] == 1
    return {"case": "synthetic paired screening", "metrics": result, "test_opened": False}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--receipt", type=Path)
    access = p.add_mutually_exclusive_group()
    access.add_argument("--authorize-gpu", action="store_true")
    access.add_argument("--gpu-calibration", action="store_true", help="One-GPU engineering calibration; 16 train and 4 dev rows")
    access.add_argument("--gpu-overfit-gate", action="store_true")
    p.add_argument("--artifacts", type=Path, help="Fresh run directory for private stage model weights; no optimizer resume")
    access.add_argument("--cpu-canary", action="store_true", help="Engineering only: 2 train and 2 dev rows; does not estimate accuracy")
    p.add_argument("--three-arm", action="store_true")
    p.add_argument("--seed", type=int, choices=(2026, 2027, 2028), default=SEED)
    a = p.parse_args()
    if (a.three_arm or a.seed != SEED) and not a.authorize_gpu:
        p.error("the extended comparison uses the full train/dev screen")
    if a.self_test:
        print(json.dumps(self_test())); return
    if not (a.data and a.snapshot and a.receipt and (a.cpu_canary or ((a.authorize_gpu or a.gpu_calibration or a.gpu_overfit_gate) and torch.cuda.device_count() == 1))):
        p.error("provide private train/dev, pinned snapshot, receipt, and select CPU canary or approved one-GPU pilot")
    if a.receipt.exists():
        p.error("choose a fresh receipt")
    from freeze_smollm2_prontoqa_subset import freeze, balanced, digest
    assert a.snapshot.name == REV
    with (a.snapshot / "model.safetensors").open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == BASE_SHA
    train, dev, data = freeze(a.data)
    if data["train_order_sha256"] != "7cad1e17368cc8142654d117ab415d7b827eca99d1a339f6b56d6a62b89e11a6":
        raise ValueError("frozen training sample order changed")
    if a.cpu_canary:
        torch.set_num_threads(3)
        train = balanced(train, 1)
    elif a.gpu_calibration:
        train = balanced(train, 8)
    if a.gpu_overfit_gate:
        train = balanced(train, 4)
    dev = balanced(dev, 1 if a.cpu_canary or a.gpu_overfit_gate else (2 if a.gpu_calibration else 20))
    data["actual_train_rows"] = len(train)
    data["actual_dev_rows"] = len(dev)
    data["actual_train_order_sha256"] = digest([r["id"] for r in train])
    data["screen_dev_order_sha256"] = digest([r["id"] for r in dev])
    if not (a.cpu_canary or a.gpu_overfit_gate):
        expected_dev = ("d99a16ba47100befe56862400593d8291cbfc9b28e1b5f928234a8876ce09a8a" if a.gpu_calibration
                        else "cd0ecc6501f527461bee0123ed02a62f6c23591b197e1ee80b70098d2c710aa7")
        if data["screen_dev_order_sha256"] != expected_dev:
            raise ValueError("frozen development sample order changed")
    if a.gpu_calibration and data["actual_train_order_sha256"] != "28c938f918e55ff0e7a644bfaf6f123c246ba14dda5c63ec376b2a8efc8afe1b":
        raise ValueError("frozen calibration training sample order changed")
    if a.seed != SEED:
        random.Random(a.seed).shuffle(train)
    data["fit_train_order_sha256"] = digest([r["id"] for r in train])
    torch.manual_seed(a.seed)
    tok = transformers.AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True)
    base = transformers.AutoModelForCausalLM.from_pretrained(a.snapshot, local_files_only=True,
                                                              use_safetensors=True, dtype=torch.float32)
    original = len(tok)
    assert all(tok.add_tokens(x) == 1 for x in MARKERS)
    markers = tuple(tok.convert_tokens_to_ids(MARKERS))
    assert markers == (49152,49153,49154)
    base.resize_token_embeddings(len(tok), mean_resizing=False)
    donor = tok.encode(":", add_special_tokens=False)
    assert len(donor) == 1
    with torch.no_grad():
        for head in (base.get_input_embeddings(), base.get_output_embeddings()):
            head.weight[original:].copy_(head.weight[donor[0]].expand(3,-1))
    device = "cpu" if a.cpu_canary else "cuda"
    accum, cap = (2, 4) if a.cpu_canary else ((ACCUM, 64) if a.gpu_calibration else (ACCUM, CAP))
    train_probe = None
    if a.gpu_overfit_gate:
        accum, cap = ACCUM, 128
        train_probe = balanced(train, 2)
        data["train_probe_sha256"] = digest([r["id"] for r in train_probe])
        if (data["actual_train_order_sha256"], data["screen_dev_order_sha256"],
            data["train_probe_sha256"]) != (
            "919d179466d49cebf655ab77b74c2b1204011f8615a60f2519ec4ff96a4edfe6",
            "6bd2023260535b29287717fdf9e49a6baa3cc207764a05557f45a5947b6a389b",
            "3c71a7d6d40adec92fbea773717e59e727e4a70ab5d27d09589c5640418ae13d",
        ):
            raise ValueError("frozen engineering gate rows changed")
        data["training_passes"] = 16
        train = train * 16
    if a.artifacts:
        a.artifacts.mkdir(exist_ok=False)
    report = {"model": REPO, "revision": REV, "seed": a.seed, "decode_cap": cap, "lr": LR, "accum": accum,
              "classification": "engineering_cpu_no_accuracy_claim" if a.cpu_canary else ("engineering_gpu_calibration" if a.gpu_calibration else ("engineering_gpu_overfit_gate" if a.gpu_overfit_gate else "development_screen_only")),
              "hardware": "CPU" if a.cpu_canary else torch.cuda.get_device_name(),
              "software": [torch.__version__, transformers.__version__],
              "data": data, "result": paired(base, tok, train, dev, markers, device, accum=accum, cap=cap, artifacts=a.artifacts, train_probe=train_probe, three_arm=a.three_arm, seed=a.seed)}
    if a.gpu_overfit_gate:
        report["format_gate_passed"] = all(
            report["result"][arm]["train_probe"]["exact"] >= 3 for arm in ("cot", "coconut")
        )
    with a.receipt.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
