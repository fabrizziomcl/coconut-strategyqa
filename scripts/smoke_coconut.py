#!/usr/bin/env python3
"""Offline training, generation and checkpoint round-trip for CoconutReference."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from coconut_small.core import CoconutReference

START, THOUGHT, END = 16, 17, 18
SEED = 31


class TinyCausalLM(nn.Module):
    """Randomly initialized 16-wide local decoder; nothing is downloaded."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(19, 16)
        self.position = nn.Embedding(32, 16)
        self.block = nn.TransformerEncoderLayer(
            16, nhead=2, dim_feedforward=32, dropout=0, batch_first=True
        )
        self.head = nn.Linear(16, 19)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, *, inputs_embeds, attention_mask, output_hidden_states,
                use_cache, return_dict):
        if use_cache or not output_hidden_states or not return_dict:
            raise ValueError("Incorrect smoke interface flags")
        length = inputs_embeds.shape[1]
        device = inputs_embeds.device
        positions = self.position(torch.arange(length, device=device))
        causal = torch.ones((length, length), device=device, dtype=torch.bool).triu(1)
        hidden = self.block(
            inputs_embeds + positions, src_mask=causal,
            src_key_padding_mask=~attention_mask.bool(),
        )
        return SimpleNamespace(logits=self.head(hidden), hidden_states=(hidden,))


def make_model():
    return CoconutReference(TinyCausalLM(), thought_id=THOUGHT, start_id=START, end_id=END)


def call(net, ids, **kwargs):
    return net(ids, attention_mask=torch.ones_like(ids), **kwargs)


@torch.no_grad()
def predict(net):
    net.eval()
    ids = torch.tensor([[1, 3, START, THOUGHT, THOUGHT, END, 9]])
    first = call(net, ids).logits
    digest = hashlib.sha256(bytes(first.contiguous().view(torch.uint8).flatten().tolist())).hexdigest()
    greedy = []
    for _ in range(3):
        token = int(call(net, ids).logits[0, -1, :START].argmax())
        greedy.append(token)
        ids = torch.cat((ids, torch.tensor([[token]])), dim=1)
    return {"logits_sha256": digest, "greedy_ids_without_reserved_markers": greedy}


def train_phase(net, optimizer, ids, steps, expected_thoughts):
    labels = ids.clone()
    labels[:, :2] = -100
    net.train()
    losses, thought_gradient_norms = [], []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result = call(net, ids, labels=labels)
        if len(result.thought_states) != expected_thoughts or not torch.isfinite(result.loss):
            raise RuntimeError("Unexpected thought count or non-finite loss")
        for thought in result.thought_states:
            thought.retain_grad()
        result.loss.backward()
        grads = [float(p.grad.norm()) for p in net.parameters() if p.grad is not None]
        if not grads or not all(math.isfinite(g) for g in grads) or max(grads) <= 0:
            raise RuntimeError("Missing or non-finite parameter gradient")
        for thought in result.thought_states:
            grad = float(thought.grad.norm()) if thought.grad is not None else 0.0
            if not math.isfinite(grad) or grad <= 0:
                raise RuntimeError("Nonzero gradient required through each latent state")
            thought_gradient_norms.append(grad)
        optimizer.step()
        losses.append(float(result.loss.detach()))
    return {"steps": steps, "initial_loss": losses[0], "final_loss": losses[-1],
            "latent_positions": expected_thoughts,
            "min_thought_gradient_norm": min(thought_gradient_norms, default=None)}


def run(output, steps):
    net = make_model()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.01)
    explicit = torch.tensor([[1, 3, 7, 8, 9, 10], [1, 4, 8, 7, 9, 11]])
    phase0 = train_phase(net, optimizer, explicit, steps, 0)
    latent = torch.tensor([[1, 3, START, THOUGHT, THOUGHT, END, 9, 10],
                           [1, 4, START, THOUGHT, THOUGHT, END, 9, 11]])
    phase1 = train_phase(net, optimizer, latent, steps, 2)

    net.eval()
    with torch.no_grad():
        primary = call(net, latent).logits
        control = call(net, latent, replace_thoughts=False).logits
    difference = float((primary - control).abs().max())
    if not math.isfinite(difference) or difference <= 0:
        raise RuntimeError("Feedback and static placeholders produced identical logits")
    expected = predict(net)

    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "tiny-coconut-smoke.pt"
    torch.save({"model": net.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": torch.get_rng_state(), "seed": SEED, "latent_phase_steps": steps}, checkpoint)
    command = [sys.executable, str(Path(__file__).resolve()), "--verify-checkpoint", str(checkpoint)]
    fresh = json.loads(subprocess.check_output(command, text=True))
    if expected != fresh:
        raise RuntimeError("Fresh-process reload changed logits or greedy tokens")
    with checkpoint.open("rb") as handle:
        checkpoint_digest = hashlib.file_digest(handle, "sha256").hexdigest()
    report = {"classification": "engineering_only", "device": "cpu", "torch": str(torch.__version__),
              "seed": SEED, "parameters": sum(p.numel() for p in net.parameters()),
              "explicit_phase": phase0, "latent_phase": phase1,
              "max_absolute_logit_difference_vs_static_placeholders": difference,
              "checkpoint_sha256": checkpoint_digest, "fresh_process_reload_exact": True, **expected}
    result = json.dumps(report, indent=2, allow_nan=False) + "\n"
    (output / "smoke-result.json").write_text(result, encoding="utf-8")
    print(result, end="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output-dir", type=Path, help="New directory for smoke outputs")
    mode.add_argument("--verify-checkpoint", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    if args.verify_checkpoint:
        net = make_model()
        checkpoint = torch.load(args.verify_checkpoint, map_location="cpu", weights_only=True)
        net.load_state_dict(checkpoint["model"], strict=True)
        print(json.dumps(predict(net)))
    elif args.output_dir:
        run(args.output_dir, args.steps)
    else:
        with tempfile.TemporaryDirectory(prefix="coconut-cpu-smoke-") as directory:
            run(Path(directory) / "result", args.steps)


if __name__ == "__main__":
    main()
