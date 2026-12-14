#!/usr/bin/env python3
"""Immutable 50-epoch development selection; this program never reads test rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

from gpt2_l4_preflight_worker import MANIFEST_SHA, MODEL, REVISION, UPSTREAM, WEIGHT_SHA
from gpt2_l4_preflight_worker import verify_preflight_data
from train_prontoqa_scientific import curriculum
from verify_l4_runtime_overlay import canonical

SCHEMA = "prontoqa-checkpoint-selection-v1"
EPOCH_SCHEMA = "prontoqa-scientific-epoch-v1"
SCORE = "upstream_case_sensitive_after_last_hash_strip_commas"
ORDER_POLICIES = {"upstream_datasets_shuffle_then_distributed_sampler",
                  "disclosed_single_device_emulation_with_pinned_epoch_permutations"}
HEX = re.compile(r"[0-9a-f]{64}\Z")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path, max_bytes):
    if not path.is_file() or path.is_symlink() or path.stat().st_size > max_bytes:
        raise ValueError(f"missing, linked or oversized record: {path.name}")
    raw = path.read_bytes()
    if len(raw) > max_bytes:
        raise ValueError("record exceeds byte limit")
    return json.loads(raw), digest(raw)


def check_pin(value, name):
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise ValueError(f"invalid {name} SHA-256")
    return value


def verified_plan(run_dir, expected):
    check_pin(expected, "frozen protocol")
    plan, found = read_json(run_dir / "protocol.json", 512 * 1024)
    if found != expected:
        raise ValueError("frozen protocol digest mismatch")
    fixed = {"schema": SCHEMA, "upstream_commit": UPSTREAM, "model_repo": MODEL,
             "model_revision": REVISION, "initial_model_sha256": WEIGHT_SHA,
             "initialization": "pinned_base_gpt2_no_checkpoint", "data_manifest_sha256": MANIFEST_SHA,
             "epochs": 50, "train_rows": 9000, "dev_rows": 200, "test_rows": 800,
             "optimizer_updates_per_epoch": 71, "optimizer_reset": "every_epoch",
             "metric": SCORE, "checkpoint_selection": "maximize_dev_exact_then_earliest",
             "seed": 0}
    if any(plan.get(k) != v for k, v in fixed.items()):
        raise ValueError("incompatible frozen scientific protocol; engineering resumes forbidden")
    if plan.get("training_order") not in ORDER_POLICIES:
        raise ValueError("training order must not be the ordered stage-zero engineering variant")
    if plan.get("execution_class") not in {"upstream_four_rank_fsdp",
                                           "single_device_declared_departure"}:
        raise ValueError("invalid scientific execution classification")
    if (plan["execution_class"] == "upstream_four_rank_fsdp"
            and plan["training_order"] != "upstream_datasets_shuffle_then_distributed_sampler"):
        raise ValueError("upstream execution forbids emulated sampler plan")
    return plan


def pick(run_dir, data_dir, protocol_sha):
    plan = verified_plan(run_dir, protocol_sha)
    # This verifier checks train/dev bytes but never opens test.json.
    data, rows = verify_preflight_data(lambda f: (data_dir/f).read_bytes(), MANIFEST_SHA)
    gold = {r["id"]: r["answer"].replace(",", "").strip() for r in rows["validation"]}
    index = []
    prev = protocol_sha
    for stage in curriculum():
        receipt, receipt_sha = read_json(run_dir / "epochs" / f"epoch-{stage.epoch:03}.json",
                                         4 * 1024**2)
        fixed = {"schema": EPOCH_SCHEMA, "protocol_sha256": protocol_sha,
                 "prior_receipt_sha256": prev, "epoch": stage.epoch,
                 "scheduled_stage": stage.scheduled_stage, "latent_tokens": stage.latent_tokens,
                 "train_rows": 9000, "optimizer_updates": 71, "tail_rows": 40,
                 "initial_model_sha256": WEIGHT_SHA, "test_read": False}
        if any(receipt.get(k) != v for k, v in fixed.items()):
            raise ValueError(f"epoch {stage.epoch}: incomplete, incompatible or broken provenance")
        checkpoint_sha = check_pin(receipt.get("checkpoint_sha256"), "checkpoint")
        check_pin(receipt.get("sample_order_sha256"), "sample order")
        predictions = receipt.get("validation")
        if not isinstance(predictions, list) or len(predictions) != 200:
            raise ValueError(f"epoch {stage.epoch}: invalid dev size")
        exact = 0
        seen = set()
        for row in predictions:
            identifier = row["id"]
            answer = row.get("answer")
            if identifier in seen or identifier not in gold or not isinstance(answer, str):
                raise ValueError(f"epoch {stage.epoch}: duplicate, missing or non-dev prediction")
            if row.get("expected") != gold[identifier] or type(row.get("exact")) is not bool:
                raise ValueError(f"epoch {stage.epoch}: wrong gold or invalid claimed metric")
            calculated = answer == gold[identifier]
            if row["exact"] != calculated:
                raise ValueError(f"epoch {stage.epoch}: claimed per-row accuracy mismatch")
            seen.add(identifier)
            exact += calculated
        if receipt.get("validation_exact") != exact:
            raise ValueError(f"epoch {stage.epoch}: claimed total accuracy mismatch")
        index.append({"epoch":stage.epoch, "validation_exact":exact, "receipt_sha256":receipt_sha,
                      "checkpoint_sha256":checkpoint_sha})
        prev = receipt_sha
    best = min(index, key=lambda r: (-r["validation_exact"],r["epoch"]))
    path = run_dir / "checkpoints" / f"epoch-{best['epoch']:03}.pt"
    if not path.is_file() or path.is_symlink():
        raise ValueError("validation-selected checkpoint missing or linked")
    with path.open("rb") as stream:
        checkpoint_bytes_sha = hashlib.file_digest(stream,"sha256").hexdigest()
    if checkpoint_bytes_sha != best["checkpoint_sha256"]:
        raise ValueError("validation-selected checkpoint bytes mismatch")
    return {"schema": SCHEMA, "status":"selection_locked_before_test",
            "protocol_sha256":protocol_sha, "checkpoint_selection":plan["checkpoint_selection"],
            "epoch_count":len(index), "validated_epoch_receipts":index,
            "selected":dict(best,checkpoint=path.relative_to(run_dir).as_posix()),
            "dev_sha256":data["splits"]["validation"]["sha256"],
            "test_split_commitment_sha256":data["splits"]["test"]["sha256"],
            "test_examples_opened":0}


def write_once(path, value):
    raw = canonical(value)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=f".{path.name}.",delete=False) as file:
            name = Path(file.name)
            file.write(raw)
            file.flush()
            os.fsync(file.fileno())
        os.link(name,path)  # atomic create-if-absent, never replace.
        if os.name == "posix":
            fd=os.open(path.parent,os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if name is not None:
            name.unlink(missing_ok=True)
    return digest(raw)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--data-dir", type=Path, required=True)
    cli.add_argument("--protocol-sha", required=True)
    options = cli.parse_args()
    try:
        selection = pick(options.run_dir, options.data_dir, options.protocol_sha)
        path = options.run_dir / "selection.json"
        sha = write_once(path,selection)
    except (ValueError,OSError,KeyError,TypeError) as error:
        cli.error(str(error))
    print(json.dumps({"selection_sha256":sha, "selected":selection["selected"],"test_opened":False}))


if __name__ == "__main__":
    main()
