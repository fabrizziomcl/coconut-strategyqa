"""Tests for the deterministic subset and ID-strict ProntoQA evaluator."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
from prepare_prontoqa import choose, json_bytes, prepare, read_source  # noqa: E402
from score_predictions import score  # noqa: E402


def source(prefix, count=10):
    return [
        {"question": f"{prefix} theory {k} is provable.", "steps": ["evidence"] * (k % 3 + 1),
         "answer": "True" if k < 6 else "False"}
        for k in range(count)
    ]


def lines(rows):
    return "\n".join(json.dumps(x) for x in rows).encode("utf-8")


class DataAndEval(unittest.TestCase):
    def test_selection_stable_under_source_permutation_and_stratified(self):
        with TemporaryDirectory() as directory:
            p = Path(directory) / "a.json"
            rows = source("train")
            p.write_bytes(json_bytes(rows))
            a, _ = read_source(p, {}, "train")
            p.write_bytes(json_bytes(rows[::-1]))
            b, _ = read_source(p, {}, "train")
            selected = choose(a, 5, 10)
            self.assertEqual(selected, choose(b, 5, 10))
            self.assertEqual(sum(x["answer"] == "True" for x in selected), 3)
            self.assertTrue(all(x["id"].startswith("prontoqa-") and len(x["id"]) == 73 for x in selected))

    def test_rejects_duplicate_source_questions_and_cross_split_leakage(self):
        with TemporaryDirectory() as directory:
            p = Path(directory) / "data.json"
            a = source("shared", 1)[0]
            b = {**a, "question": "  SHARED  theory 0  is provable.  "}
            p.write_bytes(json_bytes([a, b]))
            with self.assertRaisesRegex(ValueError, "duplicate question"):
                read_source(p, {}, "train")
            p.write_bytes(json_bytes([a]))
            seen = {}
            read_source(p, seen, "train")
            p.write_bytes(json_bytes([b]))
            with self.assertRaisesRegex(ValueError, "cross-split question leakage"):
                read_source(p, seen, "test")

    def test_rejects_missing_unknown_and_duplicate_predictions(self):
        reference = json_bytes([{"id": "x", "answer": "True", "steps": ["s"]}])
        valid = {"id": "x", "prediction": "True"}
        for rows, error in [
            ([], "missing"),
            ([{"id": "unseen", "prediction": "False"}], "unexpected"),
            ([valid, valid], "duplicate"),
            ([{"id": "x", "prediction": True}], "string"),
        ]:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                score(reference, lines(rows))

    def test_exact_normalized_and_invalid_outputs_stay_separate(self):
        reference = json_bytes([
            {"id": "x", "answer": "True", "steps": ["a"]},
            {"id": "y", "answer": "False", "steps": ["a", "b"]},
            {"id": "z", "answer": "True", "steps": ["a"]},
        ])
        predictions = lines([
            {"id": "z", "prediction": "The answer is True"},
            {"id": "x", "prediction": " true. "},
            {"id": "y", "prediction": "False"},
        ])
        got = score(reference, predictions)
        self.assertEqual(got["exact_accuracy"], 1 / 3)
        self.assertEqual(got["normalized_accuracy"], 2 / 3)
        self.assertEqual(got["invalid_predictions"], 1)
        self.assertEqual(got["by_step_count"]["1"]["normalized_accuracy"], 0.5)

    def test_full_order_mode_preserves_rows_and_refuses_subsampling(self):
        with TemporaryDirectory() as directory:
            d = Path(directory)
            splits = ("train", "validation", "test")
            sources = {split: d / f"{split}.raw.json" for split in splits}
            originals = {split: source(split)[::-1] for split in splits}
            for split, path in sources.items():
                path.write_bytes(json_bytes(originals[split]))
            sizes = dict.fromkeys(splits, 10)
            out = d / "full"
            prepare(sources, sizes, 2026, out, preserve_source_order=True)
            for split in splits:
                read = json.loads((out / f"{split}.json").read_bytes())
                self.assertEqual([{k: v for k, v in row.items() if k != "id"} for row in read],
                                 originals[split])
            self.assertIn("no subsampling", json.loads((out / "manifest.json").read_bytes())["selection"])
            bad = d / "bad"
            with self.assertRaisesRegex(ValueError, "requires the full split"):
                prepare(sources, {**sizes, "test": 9}, 2026, bad, preserve_source_order=True)
            self.assertFalse(bad.exists())

    def test_exact_cli_round_trip_and_manifest(self):
        with TemporaryDirectory() as directory:
            d = Path(directory)
            out = d / "prepared"
            command = [sys.executable, "-B", str(SCRIPTS / "prepare_prontoqa.py")]
            for name in ("train", "validation", "test"):
                src = d / (name + ".raw.json")
                src.write_bytes(json_bytes(source(name)))
                command.extend([f"--{name}", str(src), f"--{name}-size", "5"])
            command.extend(["--output-dir", str(out)])
            subprocess.run(command, check=True, capture_output=True)
            manifest = json.loads((out / "manifest.json").read_bytes())
            ref = out / "test.json"
            self.assertEqual(manifest["splits"]["test"]["sha256"], hashlib.sha256(ref.read_bytes()).hexdigest())
            self.assertEqual(manifest["splits"]["test"]["selected_label_counts"], {"false": 2, "true": 3})
            pred = d / "pred.jsonl"
            pred.write_bytes(lines([{"id": x["id"], "prediction": x["answer"]} for x in json.loads(ref.read_bytes())]))
            metrics = d / "metrics.json"
            subprocess.run([sys.executable, "-B", str(SCRIPTS / "score_predictions.py"),
                            "--reference", str(ref), "--predictions", str(pred), "--output", str(metrics)],
                           check=True, capture_output=True)
            self.assertEqual(json.loads(metrics.read_bytes())["normalized_accuracy"], 1.0)
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
