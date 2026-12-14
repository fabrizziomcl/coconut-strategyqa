"""Pinned, offline Qwen3 ProntoQA engineering canary: two train/two dev rows."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch
import transformers
from freeze_smollm2_prontoqa_subset import balanced, digest, freeze
from probe_coconut_qwen3_pretrained_cpu import MARKERS, REPO, REV, forward
from run_smollm2_prontoqa_screen import SEED, encode, train_block

BASE_SHA = "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
TRAIN_ORDER = "7cad1e17368cc8142654d117ab415d7b827eca99d1a339f6b56d6a62b89e11a6"
CAP = 8


@torch.inference_mode()
def evaluate(model, tok, rows, markers, latent_steps):
    model.eval()
    metrics, token_vectors = [], []
    start = time.perf_counter()
    for row in rows:
        ids, _, positions = encode(tok, row, latent_steps, markers, training=False)
        pred = []
        for _ in range(CAP):
            x = torch.tensor([ids + pred], dtype=torch.long)
            logits, _ = forward(model, x, torch.ones_like(x), positions)
            # The checkpoint's padded output rows have no tokenizer IDs.
            pred.append(int(logits[0, -1, :len(tok)].argmax()))
            if pred[-1] == tok.eos_token_id:
                break
        text = tok.decode(pred, skip_special_tokens=True)
        answer = text.rsplit("###", 1)[-1].strip().lower() if "###" in text else None
        metrics.append({"exact": answer == str(row["answer"]).strip().lower(),
                        "parseable": answer in ("true", "false"),
                        "cap_hit": len(pred) == CAP and pred[-1] != tok.eos_token_id,
                        "returned_ids": len(pred)})
        token_vectors.append(pred)
    return {"rows": metrics, "seconds": time.perf_counter() - start}, token_vectors


def load_state(model, path):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    a = p.parse_args()
    started = time.perf_counter()
    if a.receipt.exists() or a.snapshot.name != REV or (a.data / "test.json").exists():
        p.error("require a new receipt, pinned snapshot and physically separate train/dev directory")
    if shutil.disk_usage(tempfile.gettempdir()).free < 6 * 1024**3:
        p.error("need at least 6 GiB for temporary rolling stage weights")
    with (a.snapshot / "model.safetensors").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BASE_SHA:
            p.error("pretrained file hash mismatch")
    train, dev, data = freeze(a.data)
    assert data["test_opened"] is False and data["train_order_sha256"] == TRAIN_ORDER
    train, dev = balanced(train, 1), balanced(dev, 1)
    assert len(train) == len(dev) == 2
    assert not ({str(x["id"]) for x in train} & {str(x["id"]) for x in dev})
    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    tok = transformers.AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        a.snapshot, local_files_only=True, use_safetensors=True, dtype=torch.float32)
    assert model.config.model_type == "qwen3" and model.config.vocab_size == 151936
    original = len(tok)
    assert all(tok.add_tokens(m) == 1 for m in MARKERS)
    markers = tuple(tok.convert_tokens_to_ids(MARKERS))
    assert markers == (151669, 151670, 151671) and tok.eos_token_id is not None
    donor = tok.encode(":", add_special_tokens=False)
    assert len(donor) == 1 and len(tok) <= model.config.vocab_size
    with torch.no_grad():
        for head in (model.get_input_embeddings(), model.get_output_embeddings()):
            head.weight[original:original+3].copy_(head.weight[donor[0]].expand(3, -1))
    receipt = {"classification": "engineering_cpu_no_accuracy_claim", "model": REPO,
               "revision": REV, "torch": torch.__version__, "transformers": transformers.__version__,
               "train_order": digest([r["id"] for r in train]), "dev_order": digest([r["id"] for r in dev]),
               "test_opened": False, "cap": CAP, "seed": SEED, "arms": {}}
    with tempfile.TemporaryDirectory(prefix="coconut-qwen-canary-") as d:
        base, current = Path(d)/"warmup.pt", Path(d)/"arm.pt"
        receipt["warmup"] = train_block(model, tok, train, 0, markers, "cpu", accum=2)
        torch.save(model.state_dict(), base)
        with base.open("rb") as stream:
            receipt["warmup_checkpoint_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        print("warmup done", flush=True)
        for name, k in (("cot", 0), ("coconut", 2), ("answer_only", 0)):
            load_state(model, base)
            fit = train_block(model, tok, train, k, markers, "cpu", accum=2,
                              answer_only=(name == "answer_only"))
            assert fit["updates"] == receipt["warmup"]["updates"] == 1
            dv, before = evaluate(model, tok, dev, markers, k)
            torch.save(model.state_dict(), current)
            with current.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            load_state(model, base)
            load_state(model, current)
            after_dev, after = evaluate(model, tok, dev, markers, k)
            assert before == after and dv["rows"] == after_dev["rows"]
            receipt["arms"][name] = {"fit": fit, "dev": dv, "strict_reload_greedy_equal": True,
                                     "checkpoint_sha256": sha, "dev_id_digest": digest(before)}
            current.unlink()
            gc.collect()
            print(name + " done", flush=True)
    receipt["seconds"] = round(time.perf_counter() - started, 3)
    with a.receipt.open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
