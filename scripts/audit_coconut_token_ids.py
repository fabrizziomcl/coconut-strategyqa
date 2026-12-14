"""Audit returned Coconut token IDs without changing the scientific score.

The answer-marker token sequence is caller-specified. In a real study, test
its context-dependent tokenization on synthetic fixtures and report unmatched
markers; this helper does not rewrite the original string-based parser.
"""
import argparse
import json


def audit(returned, prompt, *, eos_id, marker, latent_id, cap):
    if not marker or cap < 1:
        raise ValueError("marker and a positive generation cap are required")
    if list(returned[:len(prompt)]) != list(prompt):
        raise ValueError("generation must preserve the exact prompt")
    continuation = list(returned[len(prompt):])
    if len(continuation) > cap:
        raise ValueError("continuation exceeds configured cap")
    eos_at = continuation.index(eos_id) if eos_id in continuation else None
    visible = continuation if eos_at is None else continuation[:eos_at]
    hits = [i for i in range(len(visible) - len(marker) + 1)
            if visible[i:i + len(marker)] == list(marker)]
    first = hits[0] if hits else None
    last = hits[-1] if hits else None
    latent_count = list(prompt).count(latent_id)
    return {
        "returned_new_ids": len(continuation),
        "visible_ids_before_first_eos": len(visible),
        "first_returned_eos_index": eos_at,
        "returned_ids_after_first_eos": 0 if eos_at is None else len(continuation) - eos_at - 1,
        "latent_positions_in_prompt": latent_count,
        "combined_latent_and_pre_eos_ids": latent_count + len(visible),
        "first_marker_index": first,
        "last_marker_index": last,
        "marker_occurrences": len(hits),
        "hits_cap": len(continuation) == cap,
        "rationale_ids_before_first_marker": first,
        "tail_ids_after_last_marker": None if last is None else len(visible) - last - len(marker),
    }


def self_test():
    kw = dict(eos_id=99, marker=(7, 8), latent_id=1, cap=8)
    prompt = [40, 1, 1, 41]
    x = audit(prompt + [10, 7, 8, 20, 99, 30], prompt, **kw)
    assert x["returned_new_ids"] == 6
    assert x["visible_ids_before_first_eos"] == 4
    assert x["returned_ids_after_first_eos"] == 1
    assert x["latent_positions_in_prompt"] == 2
    assert x["combined_latent_and_pre_eos_ids"] == 6
    assert x["rationale_ids_before_first_marker"] == 1
    assert x["tail_ids_after_last_marker"] == 1
    y = audit(prompt + [99], prompt, **kw)
    assert y["first_returned_eos_index"] == 0 and y["first_marker_index"] is None
    z = audit(prompt + [7, 8, 20, 7, 8, 21, 22, 23], prompt, **kw)
    assert z["marker_occurrences"] == 2 and z["last_marker_index"] == 3
    assert z["hits_cap"] and z["first_returned_eos_index"] is None
    try:
        audit([11] + prompt, prompt, **kw)
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched prompt accepted")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", required=True, action="store_true")
    parser.parse_args()
    self_test()
    print(json.dumps({"suite": "synthetic-only", "fixtures": 4, "passed": True}))
