"""Replay pinned SmolLM2 L4 calibration weights on the same four dev rows, CPU only."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
import transformers

from freeze_smollm2_prontoqa_subset import freeze, balanced, digest
from run_smollm2_prontoqa_screen import BASE_SHA, MARKERS, REV, encode, forward

CHECKPOINTS = {
    "cot": "530b296722262e4a4c8041baea0434e5b242613a6e370a3f4a98231235ce28d1",
    "coconut": "8f7b0a11da73b8abc8445035309281ed445842bf3333485617760d558259745d",
}
CAPS = (64, 128, 192)
DEV_SHA = "d99a16ba47100befe56862400593d8291cbfc9b28e1b5f928234a8876ce09a8a"


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def observation(tok, pred, expected, cap):
    raw = pred[:cap]
    text = tok.decode(raw, skip_special_tokens=True)
    answer = text.rsplit("###", 1)[-1].strip().lower() if "###" in text else None
    return {
        "returned_ids": len(raw),
        "eos": raw[-1] == tok.eos_token_id,
        "cap_hit": len(raw) == cap and raw[-1] != tok.eos_token_id,
        "delimiter_seen": "###" in text,
        "parseable": answer in ("true", "false"),
        "exact": answer == expected,
    }


@torch.inference_mode()
def replay(model, tok, row, k, markers):
    ids, _, positions = encode(tok, row, k, markers, training=False)
    predicted = []
    t0 = time.perf_counter()
    for _ in range(max(CAPS)):
        x = torch.tensor([ids + predicted])
        logits, _ = forward(model, x, torch.ones_like(x), positions)
        token = int(logits[0, -1].argmax())
        predicted.append(token)
        if token == tok.eos_token_id:
            break
    result = {str(c): observation(tok, predicted, str(row["answer"]).strip().lower(), c)
              for c in CAPS}
    result["seconds"] = round(time.perf_counter() - t0, 3)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("data", "snapshot", "checkpoints", "receipt"):
        p.add_argument("--" + arg, type=Path, required=True)
    a = p.parse_args()
    if a.receipt.exists() or (a.data / "test.json").exists():
        p.error("require a fresh receipt and a train/dev-only directory")
    if a.snapshot.name != REV or sha(a.snapshot / "model.safetensors") != BASE_SHA:
        p.error("unexpected base snapshot")
    _, dev, _ = freeze(a.data)
    four = balanced(dev, 2)
    if digest([r["id"] for r in four]) != DEV_SHA:
        p.error("unexpected dev order")
    torch.set_num_threads(3)
    tok = transformers.AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True)
    assert all(tok.add_tokens(x) == 1 for x in MARKERS)
    markers = tuple(tok.convert_tokens_to_ids(MARKERS))
    assert markers == (49152, 49153, 49154)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        a.snapshot, local_files_only=True, use_safetensors=True, dtype=torch.float32)
    model.resize_token_embeddings(len(tok), mean_resizing=False)
    model.eval()
    report = {"classification": "engineering_development_decode_audit",
              "test_opened": False, "dev_order_sha256": DEV_SHA,
              "hardware": "CPU", "software": [torch.__version__, transformers.__version__],
              "arms": {}}
    for arm, k in (("cot", 0), ("coconut", 2)):
        path = a.checkpoints / (arm + ".pt")
        if sha(path) != CHECKPOINTS[arm]:
            raise ValueError("unexpected stage weights: " + arm)
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert (state["stage"], state["revision"], state["schema"]) == (
            arm, REV, "smollm2-screen-stage-v1")
        model.load_state_dict(state["model"], strict=True)
        del state
        lengths = []
        for row in balanced(dev, 20):
            ids, n, _ = encode(tok, row, k, markers)
            expected = str(row["answer"]).strip().lower()
            assert observation(tok, ids[n:], expected, len(ids)-n)["exact"]
            lengths.append(len(ids)-n)
        aggregate = {str(cap): {"eos": 0, "cap_hit": 0, "delimiter_seen": 0,
                               "parseable": 0, "exact": 0, "returned_ids": 0} for cap in CAPS}
        seconds = 0.0
        for row in four:
            metrics = replay(model, tok, row, k, markers)
            seconds += metrics.pop("seconds")
            for cap, values in metrics.items():
                for label, value in values.items():
                    aggregate[cap][label] += value
        report["arms"][arm] = {"dev_rows": len(four), "reference_rows": len(lengths),
                                "known_target_lengths": [min(lengths), max(lengths)],
                                "reference_fits": {str(c): sum(n <= c for n in lengths) for c in CAPS},
                                "checkpoint_sha256": CHECKPOINTS[arm],
                                "replay_seconds": round(seconds, 3), "by_cap": aggregate}
        print(json.dumps({arm: report["arms"][arm]}), flush=True)
    with a.receipt.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
