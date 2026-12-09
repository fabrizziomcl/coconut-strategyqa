import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from prontoqa_calibrate import (  # noqa: E402
    EFFECTIVE_BATCH, GENERATOR, GPU_LIMIT_SECONDS, L4_FULL_RATE, UPSTREAM,
    bounded_config, configure_features, json_bytes, safe_id, sha, verify_data,
)


class FakeTokenizer:
    eos_token_id = 0

    def encode(self, s, add_special_tokens):
        return [len(s)]


def package(*, duplicate=False):
    files = {}
    manifest = {"schema_version": 1, "upstream_coconut_commit": UPSTREAM,
                "upstream_generator_commit": GENERATOR, "splits": {}}
    counts = {"train": 1, "validation": 1, "test": 1}
    for split in counts:
        question = "shared" if duplicate else "synthetic-" + split
        data = [{"id": "prontoqa-" + sha(question.encode()), "question": question,
                 "steps": ["first", "second"], "answer": "True"}]
        raw = json_bytes(data)
        files[split + ".json"] = raw
        manifest["splits"][split] = {"selected_rows": 1, "sha256": sha(raw)}
    files["manifest.json"] = json_bytes(manifest)
    return files, sha(files["manifest.json"]), counts


class PilotTest(unittest.TestCase):
    def test_cap_and_effective_batch(self):
        self.assertLessEqual(L4_FULL_RATE * GPU_LIMIT_SECONDS / 3600, 2)
        for batch in (8, 16, 32):
            cfg = bounded_config(25, batch, 3)
            self.assertEqual(cfg["micro_batch"] * cfg["accumulation"], EFFECTIVE_BATCH)
            self.assertEqual(cfg["stages"], [0, 6])
        for args in ((34, 16, 3), (90, 16, 3), (0, 16, 3), (25, 17, 3), (25, 16, 1), (25, 16, 13)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bounded_config(*args)
        with self.assertRaises(ValueError):
            safe_id("../wrong")
        self.assertEqual(safe_id("pil-test-0"), "pil-test-0")

    def test_verified_data(self):
        files, digest, counts = package()
        _, rows = verify_data(files.__getitem__, digest, True, counts)
        self.assertEqual(set(rows), set(counts))
        tampered = copy.copy(files)
        tampered["train.json"] += b" "
        with self.assertRaisesRegex(ValueError, "split digest"):
            verify_data(tampered.__getitem__, digest, True, counts)
        with self.assertRaisesRegex(ValueError, "manifest digest"):
            verify_data(files.__getitem__, "a" * 64, True, counts)
        with self.assertRaisesRegex(ValueError, "9000 verified"):
            verify_data(files.__getitem__, digest)

    def test_does_not_accept_duplicate_questions(self):
        files, digest, counts = package(duplicate=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            verify_data(files.__getitem__, digest, True, counts)

    def test_supervision_matches_upstream_projection(self):
        row = {"question": "question?", "steps": ["r1", "r2"], "answer": "True"}
        stage0 = configure_features(row, FakeTokenizer(), 0, 100, 101, 102, training=True)
        stage6 = configure_features(row, FakeTokenizer(), 6, 100, 101, 102, training=True)
        val6 = configure_features(row, FakeTokenizer(), 6, 100, 101, 102, training=False)
        self.assertEqual(stage0["input_ids"], [10, 100, 101, 3, 3, 8, 0])
        self.assertEqual(stage0["labels"], [-100, -100, -100, 3, 3, 8, 0])
        self.assertEqual(stage6["input_ids"], [10, 100, *[102] * 6, 101, 8, 0])
        self.assertEqual(stage6["labels"], [-100] * 9 + [8, 0])
        self.assertNotIn("labels", val6)
        self.assertEqual(val6["input_ids"], stage6["input_ids"][:-2])


class PreemptionGuardTest(unittest.TestCase):
    def test_execution_claim_cannot_replay_after_container_restart(self):
        from prontoqa_calibrate import claim_execution_once

        class Ledger:
            def __init__(self):
                self.data = {}

            def put(self, key, value, *, skip_if_exists):
                if skip_if_exists and key in self.data:
                    return False
                self.data[key] = value
                return True

        ledger = Ledger()
        claim_execution_once(ledger, "coco-pilot-20261209")
        with self.assertRaisesRegex(RuntimeError, "already began"):
            claim_execution_once(ledger, "coco-pilot-20261209")
