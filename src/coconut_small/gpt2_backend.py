"""Pinned GPT-2/Meta Coconut backend for the CPU scientific diagnostic."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import types

import torch

MARKERS = ("<|start-latent|>", "<|end-latent|>", "<|latent|>")


def initialize_markers(model, tokenizer):
    """Match the pinned token addition order and copy the '<<' input/output rows."""
    tokenizer.pad_token = tokenizer.eos_token
    target = tokenizer.convert_tokens_to_ids("<<")
    for marker in MARKERS:
        if tokenizer.add_tokens(marker) != 1:
            raise ValueError("expected an unmodified GPT-2 tokenizer")
    ids = tuple(tokenizer.convert_tokens_to_ids(x) for x in MARKERS)
    if len(set(ids)) != 3 or target in ids:
        raise ValueError("invalid marker or initialization token IDs")
    model.resize_token_embeddings(len(tokenizer))
    with torch.no_grad():
        for index in ids:
            model.get_input_embeddings().weight[index].copy_(
                model.get_input_embeddings().weight[target])
            model.lm_head.weight[index].copy_(model.lm_head.weight[target])
    return ids


def project(source, tokenizer, markers, epoch, *, training):
    start, end, thought = markers
    question = tokenizer.encode(source["question"] + "\n", add_special_tokens=True)
    prefix = question + [start] + [thought] * epoch.latent_tokens + [end]
    suffix = []
    if training:
        visible = [] if epoch.skipped_steps is None else source["steps"][epoch.skipped_steps:]
        for step in visible:
            suffix.extend(tokenizer.encode(step + "\n", add_special_tokens=False))
        suffix.extend(tokenizer.encode("### " + source["answer"], add_special_tokens=False))
        suffix.append(tokenizer.eos_token_id)
    ids = prefix + suffix
    features = {"idx": 0, "input_ids": ids, "attention_mask": [1] * len(ids),
                "position_ids": list(range(len(ids)))}
    if training:
        features["labels"] = [-100] * len(prefix) + suffix
    return features


def parse_answer(text):
    # The official scorer deliberately uses exactly the suffix after the last '#'.
    return text.split("#")[-1].replace(",", "").strip()


def rank_batch_sizes(num_examples):
    if num_examples not in (128, 40):
        raise ValueError("primary schedule allows full 128 or final 40 examples only")
    return (num_examples // 4,) * 4


def backward_rank_means(batches, rank_loss, *, expected_rows):
    """Equal-weight four rank-local token means, one backward per rank batch.

    This preserves the objective given identical rank batches, not shuffle, RNG,
    FSDP numerical parity, or proof that these rank batch sizes fit any GPU.
    """
    if tuple(map(len, batches)) != rank_batch_sizes(expected_rows):
        raise ValueError("materialize the exact four logical rank batches first")
    result = 0.0
    for batch in batches:
        loss = rank_loss(batch)
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("expected a finite rank-local scalar token mean")
        (loss / 4).backward()
        result += float(loss.detach()) / 4
    return result


def load_backend(upstream_path, upstream_revision, model_repo, model_revision, *,
                 verified_source_hashes=None, verified_snapshot=None):
    """Load only committed code and exact local cached Hub snapshots. No fallback."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    files = {}
    loaded = []
    for name in ("coconut.py", "dataset.py"):
        if verified_source_hashes is None:
            source = subprocess.check_output(["git", "-C", str(upstream_path), "show",
                                              f"{upstream_revision}:{name}"])
        else:
            source = (Path(upstream_path) / name).read_bytes()
            if hashlib.sha256(source).hexdigest() != verified_source_hashes.get(name):
                raise ValueError(f"unexpected staged upstream source: {name}")
        files[name] = hashlib.sha256(source).hexdigest()
        module = types.ModuleType("coconut_scientific_upstream_" + name[:-3])
        # dataclasses looks up the module by __module__ while decorating.
        import sys
        sys.modules[module.__name__] = module
        exec(compile(source, name, "exec"), module.__dict__)
        loaded.append(module)
    snapshot = (Path(snapshot_download(model_repo, revision=model_revision, local_files_only=True))
                if verified_snapshot is None else Path(verified_snapshot))
    if snapshot.name != model_revision:
        raise ValueError("wrong cached Hugging Face model/tokenizer revision")
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True,
                                                use_safetensors=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    if model.config.model_type != "gpt2" or tokenizer.padding_side != "right":
        raise ValueError("expected GPT-2 with right-padding tokenizer")
    markers = initialize_markers(model, tokenizer)
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("expected FP32 GPT-2")
    start, end, thought = markers
    net = loaded[0].Coconut(model, thought, start, end, tokenizer.eos_token_id)
    collator = loaded[1].MyCollator(tokenizer, latent_id=thought, label_pad_token_id=-100)
    provenance = {"repo": model_repo, "model_revision": model_revision,
                  "tokenizer_revision": model_revision, "markers": list(markers),
                  "upstream_revision": upstream_revision, "upstream_sources_sha256": files}
    return net, tokenizer, markers, collator, provenance


@torch.no_grad()
def generated_result(model, tokenizer, markers, row, epoch, *, max_new_tokens, device="cpu"):
    features = project(row, tokenizer, markers, epoch, training=False)
    model.eval()
    ids = torch.tensor([features["input_ids"]], device=device)
    output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                            max_new_tokens=max_new_tokens, synced_gpus=False)
    text = tokenizer.decode(output[0], skip_special_tokens=True)
    answer = parse_answer(text)
    gold = row["answer"].replace(",", "").strip()
    return {"id": row["id"], "answer": answer, "expected": gold,
            "exact": answer == gold, "new_token_ids": output[0, ids.shape[1]:].tolist()}
