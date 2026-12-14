"""Freeze a balanced ProntoQA screening subset without accessing test."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path

from gpt2_l4_preflight_worker import MANIFEST_SHA, verify_preflight_data

SEED = 2026
PER_LABEL = 500


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"),
                                    sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def label(row):
    value = str(row["answer"]).strip().lower()
    if value not in {"true", "false"}:
        raise ValueError("unexpected ProntoQA label")
    return value


def key(row):
    return hashlib.sha256(f"{SEED}:{row['id']}".encode()).hexdigest(), row["id"]


def balanced(rows, each=PER_LABEL):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate training ID")
    groups = {v: [] for v in ("true", "false")}
    for row in rows:
        groups[label(row)].append(row)
    if any(len(g) < each for g in groups.values()):
        raise ValueError("not enough rows in each label")
    return sorted((r for g in groups.values() for r in sorted(g, key=key)[:each]), key=key)


def freeze(directory):
    permitted = {"manifest.json", "train.json", "validation.json"}

    def read(name):
        if name not in permitted:
            raise ValueError("non-training/validation split access blocked")
        return (directory / name).read_bytes()

    manifest, rows = verify_preflight_data(read, MANIFEST_SHA)
    train = balanced(rows["train"])
    validation = sorted(rows["validation"], key=lambda r: r["id"])
    assert not ({r["id"] for r in train} & {r["id"] for r in validation})
    summary = {"schema": "coconut-smollm2-screening-input-v1", "selection_seed": SEED,
               "source_manifest_sha256": MANIFEST_SHA, "test_opened": False,
               "train_source_sha256": manifest["splits"]["train"]["sha256"],
               "validation_source_sha256": manifest["splits"]["validation"]["sha256"],
               "train_order_sha256": digest([r["id"] for r in train]),
               "validation_order_sha256": digest([r["id"] for r in validation]),
               "train_labels": dict(sorted(Counter(map(label, train)).items())),
               "validation_labels": dict(sorted(Counter(map(label, validation)).items()))}
    return train, validation, summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, nargs="?")
    p.add_argument("--receipt", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        rows = [{"id": str(i), "answer": i % 2 == 0} for i in range(14)]
        first = balanced(rows, 3)
        assert first == balanced(rows[::-1], 3)
        assert Counter(map(label, first)) == {"true": 3, "false": 3}
        try:
            balanced(rows+[rows[0]], 3)
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate ID was accepted")
        print("balanced subset synthetic checks passed")
        return
    if a.data is None:
        p.error("data directory required")
    _, _, summary = freeze(a.data)
    if a.receipt is not None:
        with a.receipt.open("x", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
