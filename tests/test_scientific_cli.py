"""Scientific plan and tiny runner CLI tests; no model downloads."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_prontoqa_scientific import RECIPE, curriculum


class ScientificCLI(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run([sys.executable, str(ROOT / "scripts/train_prontoqa_scientific.py"),
                               *map(str, args)], capture_output=True, text=True,
                              env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})

    def test_pinned_schedule(self):
        epochs = curriculum()
        self.assertEqual(len(epochs), 50)
        self.assertEqual(RECIPE["optimizer_reset"], "every_epoch")
        self.assertEqual((epochs[4].scheduled_stage, epochs[5].scheduled_stage), (0, 1))
        self.assertEqual((epochs[34].skipped_steps, epochs[35].skipped_steps), (6, None))
        self.assertEqual((epochs[49].scheduled_stage, epochs[49].latent_tokens), (9, 6))

    def test_tiny_cli_resume_across_stage_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outcomes = []
            for args in (("tiny", "--output", root / "full"),
                         ("tiny", "--output", root / "resume", "--stop-after", 34),
                         ("tiny", "--output", root / "resume", "--resume")):
                result = self.cli(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                outcomes.append(json.loads(result.stdout))
            full, stop, resume = outcomes
            self.assertFalse(stop["completed"])
            self.assertTrue(full["completed"] and resume["completed"])
            self.assertEqual(full["progress"], resume["progress"])
            self.assertEqual(full["fixture_greedy"], resume["fixture_greedy"])
            self.assertEqual(len(full["fixture_greedy"]["new_token_ids"]), 1)
            self.assertEqual(full["losses_this_invocation"],
                             stop["losses_this_invocation"] + resume["losses_this_invocation"])
            final = [torch.load(root / mode / "final.pt", weights_only=True)
                     for mode in ("full", "resume")]
            for k in ("model", "optimizer"):
                torch.testing.assert_close(final[0][k], final[1][k], rtol=0, atol=0)
            self.assertEqual(len(list((root / "resume").glob("end-stage-*.pt"))), 9)
            self.assertEqual(self.cli("tiny", "--output", root / "full").returncode, 2)

    def test_plan_rejects_wrong_manifest_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "manifest.json").write_text("{}")
            result = self.cli("plan", "--data-dir", directory, "--manifest-sha", "0" * 64)
            self.assertEqual(result.returncode, 2)
            self.assertIn("manifest digest mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main()
