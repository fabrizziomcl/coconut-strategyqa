"""Validate and select reproducible subsets from Meta-preprocessed ProntoQA."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

META_COMMIT = "27273cb8cca4bb763c041a63b036d0c3b7cbbb48"
GENERATOR_COMMIT = "f0145b867b3c106285ec9ea1941a3f6eb7c6162d"


def sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def question_key(question: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", question).casefold().split())


def normalize_answer(text: str) -> str | None:
    value = unicodedata.normalize("NFKC", text).strip().casefold()
    if value.endswith("."):
        value = value[:-1].strip()
    return value if value in {"true", "false"} else None


def read_source(path: Path, seen: dict[str, str], split: str):
    raw = path.read_bytes()
    items = json.loads(raw)
    if not isinstance(items, list) or not items:
        raise ValueError(f"{split}: expected a non-empty JSON array")
    rows = []
    for index, item in enumerate(items):
        here = f"{split}[{index}]"
        if not isinstance(item, dict) or any(k not in item for k in ("question", "steps", "answer")):
            raise ValueError(f"{here}: expected question, steps and answer")
        q, steps, answer = (item[k] for k in ("question", "steps", "answer"))
        if not isinstance(q, str) or not question_key(q):
            raise ValueError(f"{here}: empty or non-string question")
        if not isinstance(steps, list) or not steps or any(not isinstance(s, str) or not s.strip() for s in steps):
            raise ValueError(f"{here}: expected a non-empty list of non-empty reasoning steps")
        if not isinstance(answer, str) or normalize_answer(answer) is None:
            raise ValueError(f"{here}: expected a True/False answer string")
        key = question_key(q)
        if key in seen:
            earlier = seen[key]
            kind = "duplicate question" if earlier.startswith(split + "[") else "cross-split question leakage"
            raise ValueError(f"{here}: {kind}; already present at {earlier}")
        seen[key] = here
        rows.append({"id": "prontoqa-" + sha256(key.encode("utf-8")), "question": q, "steps": steps, "answer": answer})
    return rows, sha256(raw)


def choose(rows: list[dict], limit: int, seed: int) -> list[dict]:
    """Source-label-proportional allocation, integer largest remainder; SHA ranking."""
    if not 1 <= limit <= len(rows):
        raise ValueError(f"requested {limit} rows, but split contains {len(rows)}")
    by_label = defaultdict(list)
    for row in rows:
        by_label[normalize_answer(row["answer"])].append(row)
    scaled = {label: divmod(len(group) * limit, len(rows)) for label, group in by_label.items()}
    sizes = {label: value[0] for label, value in scaled.items()}
    for label in sorted(scaled, key=lambda label: (-scaled[label][1], label))[:limit - sum(sizes.values())]:
        sizes[label] += 1

    def rank(row):
        return sha256(f"{seed}:{row['id']}".encode("utf-8")), row["id"]

    chosen = [row for label, group in by_label.items() for row in sorted(group, key=rank)[:sizes[label]]]
    return sorted(chosen, key=rank)


def prepare(sources: dict[str, Path], sizes: dict[str, int], seed: int, output_dir: Path, *, preserve_source_order: bool = False) -> None:
    shared: dict[str, str] = {}
    outputs: dict[str, bytes] = {}
    provenance = {}
    for split in ("train", "validation", "test"):
        rows, source_hash = read_source(sources[split], shared, split)
        if preserve_source_order and sizes[split] != len(rows):
            raise ValueError(f"{split}: preserving source order requires the full split ({len(rows)} rows)")
        selected = rows if preserve_source_order else choose(rows, sizes[split], seed)
        payload = json_bytes(selected)
        outputs[f"{split}.json"] = payload
        provenance[split] = {
            "source_filename": sources[split].name, "source_sha256": source_hash,
            "source_rows": len(rows), "selected_rows": len(selected),
            "selected_label_counts": dict(sorted(Counter(normalize_answer(row["answer"]) for row in selected).items())),
            "selected_step_count_histogram": dict(sorted(Counter(len(row["steps"]) for row in selected).items())),
            "sha256": sha256(payload),
        }
    outputs["manifest.json"] = json_bytes({
        "schema_version": 1, "seed": seed, "splits": provenance,
        "source_contract": "Caller-provided JSON from Meta's preprocessing, hashed but not independently certified as official.",
        "upstream_coconut_commit": META_COMMIT, "upstream_generator_commit": GENERATOR_COMMIT,
        "selection": (
            "All rows in original Meta-preprocessing order; no subsampling or row reordering."
            if preserve_source_order else
            "Source-label proportional largest remainder; rank by SHA256(seed:stable_id)."
        ),
        "stable_id": "prontoqa- plus SHA256 of NFKC casefolded, whitespace-collapsed question",
        "leakage_check": "Normalized exact-question duplicates rejected within and across all full source splits; no structural or semantic deduplication claimed.",
    })
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, raw in outputs.items():
        (output_dir / name).write_bytes(raw)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    defaults = {"train": 2000, "validation": 200, "test": 400}
    for split, default in defaults.items():
        p.add_argument(f"--{split}", type=Path, required=True)
        p.add_argument(f"--{split}-size", type=int, default=default)
    p.add_argument("--preserve-source-order", action="store_true",
                   help="retain every row in its original order; requested sizes must match all source splits")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output-dir", type=Path, required=True, help="new directory; existing data is never overwritten")
    a = p.parse_args()
    try:
        prepare({k: getattr(a, k) for k in defaults}, {k: getattr(a, k + "_size") for k in defaults}, a.seed, a.output_dir, preserve_source_order=a.preserve_source_order)
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
