"""Score strictly one answer per ProntoQA ID, refusing incomplete or padded evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from prepare_prontoqa import json_bytes, normalize_answer, sha256


def score(reference_raw: bytes, prediction_raw: bytes) -> dict:
    reference = json.loads(reference_raw)
    if not isinstance(reference, list) or not reference:
        raise ValueError("reference must be a non-empty JSON array")
    expected = {}
    for index, row in enumerate(reference):
        if not isinstance(row, dict):
            raise ValueError(f"reference row {index}: expected object")
        ident, answer = row.get("id"), row.get("answer")
        if not isinstance(ident, str) or not ident or ident in expected:
            raise ValueError(f"reference row {index}: missing, invalid or duplicate id")
        if not isinstance(answer, str) or normalize_answer(answer) is None:
            raise ValueError(f"reference row {index}: invalid True/False answer")
        steps = row.get("steps")
        if not isinstance(steps, list) or not steps or any(not isinstance(s, str) or not s.strip() for s in steps):
            raise ValueError(f"reference row {index}: expected non-empty reasoning steps")
        expected[ident] = (answer, len(steps))
    seen = {}
    for index, line in enumerate(prediction_raw.decode("utf-8").splitlines(), start=1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"prediction line {index}: expected object")
        ident, prediction = row.get("id"), row.get("prediction")
        if not isinstance(ident, str) or ident not in expected:
            raise ValueError(f"prediction line {index}: unexpected or invalid id")
        if ident in seen:
            raise ValueError(f"prediction line {index}: duplicate prediction id {ident}")
        if not isinstance(prediction, str):
            raise ValueError(f"prediction line {index}: prediction must be a string")
        seen[ident] = prediction
    missing = expected.keys() - seen.keys()
    if missing:
        raise ValueError(f"missing {len(missing)} predictions; first missing id: {min(missing)}")

    exact = normalized = invalid = 0
    by_depth = {}
    for ident, (answer, depth) in expected.items():
        output = seen[ident]
        parsed = normalize_answer(output)
        match_exact = output == answer
        match_norm = parsed == normalize_answer(answer)
        exact += match_exact
        normalized += match_norm
        invalid += parsed is None
        stats = by_depth.setdefault(depth, Counter(n=0, exact_correct=0, normalized_correct=0, invalid=0))
        stats.update({"n": 1, "exact_correct": match_exact, "normalized_correct": match_norm, "invalid": parsed is None})
    n = len(expected)
    return {
        "schema_version": 1, "n": n,
        "exact_correct": exact, "exact_accuracy": exact / n,
        "normalized_correct": normalized, "normalized_accuracy": normalized / n,
        "invalid_predictions": invalid, "invalid_prediction_rate": invalid / n,
        "normalization": "NFKC, surrounding whitespace, casefold, optional one terminal period; only true/false.",
        "reference_sha256": sha256(reference_raw), "predictions_sha256": sha256(prediction_raw),
        "by_step_count": {
            str(k): {**counts, "exact_accuracy": counts["exact_correct"] / counts["n"],
                     "normalized_accuracy": counts["normalized_correct"] / counts["n"]}
            for k, counts in sorted(by_depth.items())
        },
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True, help="selected split JSON array")
    p.add_argument("--predictions", type=Path, required=True, help="UTF-8 JSONL with id and prediction")
    p.add_argument("--output", type=Path, required=True, help="new metrics JSON file")
    a = p.parse_args()
    try:
        metrics = score(a.reference.read_bytes(), a.predictions.read_bytes())
        with a.output.open("xb") as f:
            f.write(json_bytes(metrics))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
