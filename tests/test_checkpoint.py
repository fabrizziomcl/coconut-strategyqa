"""Local subprocess parity and failure cases for private scientific resume files."""
import hashlib
import random
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from smoke_coconut import END, START, THOUGHT, make_model
from coconut_small.checkpoint import ResumeProgress, load_resume, save_resume


def objects(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(seed)
    model = make_model()
    model.model.block.dropout.p = 0.15
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    generators = {"data": torch.Generator().manual_seed(seed + 10)}
    return model, optimizer, scheduler, generators


def contract():
    return {"model": {"fixture": "tiny-coconut-v1"}, "data": {
        "digest": hashlib.sha256(b"synthetic-coconut-v1").hexdigest()},
        "training": {"optimizer": "adamw", "seed": 11},
        "software": {"pytorch": str(torch.__version__)}}


def step(model, optimizer, scheduler, generators):
    ids = torch.randint(1, START, (2, 7), generator=generators["data"])
    ids[:, 2:6] = torch.tensor([START, THOUGHT, THOUGHT, END])
    ids[0, 0] = random.randrange(1, START)
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        ids[1, 1] = int(np.random.randint(1, START))
    labels = ids.clone()
    labels[:, :2] = -100
    loss = model(ids, labels=labels).loss
    loss.backward()
    optimizer.step()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return float(loss.detach())


def run_training(mode, prefix):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    model, optimizer, scheduler, generators = objects(987 if mode == "resume" else 11)
    kwargs = dict(scheduler=scheduler, generators=generators)
    midpoint = prefix / "midpoint.pt"
    start = 0
    if mode == "resume":
        progress = load_resume(midpoint, model, optimizer, contract(), **kwargs)
        assert progress == ResumeProgress(3, 1, 0, 3)
        start = progress.next_batch
    losses = []
    for idx in range(start, 3 if mode == "stop" else 6):
        loss = step(model, optimizer, scheduler, generators)
        if idx >= 3:
            losses.append(loss)
    if mode == "stop":
        save_resume(midpoint, model, optimizer, ResumeProgress(3, 1, 0, 3), contract(), **kwargs)
    else:
        save_resume(prefix / f"{mode}.pt", model, optimizer, ResumeProgress(6, 1, 0, 6),
                    contract(), **kwargs)
        print(losses)


class CheckpointTests(unittest.TestCase):
    def assert_nested_exact(self, a, b):
        self.assertIs(type(a), type(b))
        if isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        elif isinstance(a, dict):
            self.assertEqual(list(a), list(b))
            for key in a:
                self.assert_nested_exact(a[key], b[key])
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b))
            for x, y in zip(a, b):
                self.assert_nested_exact(x, y)
        else:
            self.assertEqual(a, b)

    def test_fresh_process_exact_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = {}
            for mode in ("full", "stop", "resume"):
                results[mode] = subprocess.run(
                    [sys.executable, __file__, mode, tmp], capture_output=True, text=True)
                self.assertEqual(results[mode].returncode, 0, results[mode].stderr)
            self.assertEqual(results["full"].stdout, results["resume"].stdout)
            a, b = [torch.load(Path(tmp) / f"{mode}.pt", weights_only=True)
                    for mode in ("full", "resume")]
            self.assert_nested_exact(a, b)

    def test_failed_replace_keeps_last_good_checkpoint_and_cleans_temp(self):
        model, optimizer, scheduler, generators = objects(11)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            kwargs = dict(scheduler=scheduler, generators=generators)
            save_resume(path, model, optimizer, ResumeProgress(0, 0, 0, 0), contract(), **kwargs)
            original = path.read_bytes()
            with patch("coconut_small.checkpoint.os.replace", side_effect=OSError("interrupted")):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    save_resume(path, model, optimizer, ResumeProgress(1, 0, 0, 1), contract(), **kwargs)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(tmp).iterdir()), [path])

    def test_rejects_fingerprint_mismatch_and_pilot_artifact(self):
        model, optimizer, scheduler, generators = objects(11)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            kwargs = dict(scheduler=scheduler, generators=generators)
            original = contract()
            save_resume(path, model, optimizer, ResumeProgress(0, 0, 0, 0), original, **kwargs)
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                load_resume(path, model, optimizer, dict(original, data={"changed": True}), **kwargs)
            torch.save({"model": model.state_dict(), "kind": "engineering_pilot"}, path)
            with self.assertRaisesRegex(ValueError, "not a supported"):
                load_resume(path, model, optimizer, original, **kwargs)

    def test_rejects_live_gradients(self):
        model, optimizer, _, _ = objects(11)
        next(model.parameters()).sum().backward()
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "optimizer boundaries"):
                save_resume(Path(tmp) / "latest.pt", model, optimizer, ResumeProgress(0, 0, 0, 0),
                            contract())


if __name__ == "__main__":
    run_training(sys.argv[1], Path(sys.argv[2]))
