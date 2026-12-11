"""Offline ProntoQA segment handoff. Provider claims/commits are caller duties."""
from dataclasses import dataclass

from select_prontoqa_checkpoint import check_pin

SCOPE = "prontoqa_scientific_segment_v1"
RANGES = ((0, 5), (5, 24), (24, 39), (39, 50))


@dataclass(frozen=True)
class Boundary:
    index: int
    start: int
    stop: int

    @classmethod
    def get(cls, index):
        if type(index) is not int or not 0 <= index < len(RANGES):
            raise ValueError("unknown or invalid scientific segment")
        return cls(index, *RANGES[index])


def artifact_inventory(journal, count):
    if journal.next_epoch != count:
        raise ValueError("journal does not stop at the requested boundary")
    if journal.checkpoint_ready() is not None:
        raise ValueError("handoff must not cross an unscored epoch")
    return {
        "committed_epochs": count,
        "journal_sha256": check_pin(journal.prior, "journal"),
        "latest_checkpoint_sha256": (
            check_pin(journal.latest["checkpoint_sha256"], "latest") if count else None
        ),
        "best_checkpoint_sha256": (
            check_pin(journal.best["checkpoint_sha256"], "best") if count else None
        ),
    }


def complete(journal, index, attempt_id, prior_segment_sha256=None):
    """Create the receipt that will be committed once by the only writer."""
    b = Boundary.get(index)
    if not isinstance(attempt_id, str) or not attempt_id.isascii() or not attempt_id.isalnum():
        raise ValueError("invalid attempt nonce")
    if index:
        check_pin(prior_segment_sha256, "prior segment")
    elif prior_segment_sha256 is not None:
        raise ValueError("initial segment must not inherit an earlier run")
    return {
        "schema": SCOPE,
        "segment": index,
        "start_epoch": b.start,
        "stop_epoch_exclusive": b.stop,
        "protocol_sha256": check_pin(journal.pin, "protocol"),
        "prior_segment_sha256": prior_segment_sha256,
        "attempt_id": attempt_id,
        "test_read": False,
        **artifact_inventory(journal, b.stop),
    }


def validate_start(journal, index, previous=None):
    """Verify the completed receipt supplied after a remote readback.

    The caller must verify SHA-256 over the provider's exact bytes, not merely
    pass locally synthesized or uncommitted data, before claiming a worker.
    """
    b = Boundary.get(index)
    observed = artifact_inventory(journal, b.start)
    if not index:
        if previous is not None or journal.prior != journal.pin:
            raise ValueError("initial segment is not a clean pinned run")
        return
    if not isinstance(previous, dict):
        raise ValueError("missing committed prior-segment receipt")
    p = Boundary.get(index - 1)
    fixed = {"schema": SCOPE, "segment": p.index, "start_epoch": p.start,
             "stop_epoch_exclusive": b.start, "protocol_sha256": journal.pin,
             "test_read": False, **observed}
    if any(previous.get(k) != v for k, v in fixed.items()):
        raise ValueError("prior segment does not match restored journal and checkpoints")
