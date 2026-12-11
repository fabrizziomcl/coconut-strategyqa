"""Replayable, versioned CPU batch plans for the independent scientific runner."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

from .checkpoint import ResumeProgress


def _encode(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


@dataclass(frozen=True)
class BatchPlan:
    """Deterministic plans without DataLoader prefetch or mutable iterator state."""

    sample_ids: tuple[str, ...]
    seed: int
    micro_batch: int
    accumulation: int
    order: str = "hash_shuffle"
    tail: str = "error"

    def __post_init__(self):
        if (not isinstance(self.sample_ids, tuple) or not self.sample_ids
                or any(not isinstance(x, str) or not x for x in self.sample_ids)
                or len(set(self.sample_ids)) != len(self.sample_ids)):
            raise ValueError("sample IDs must be a nonempty tuple of unique strings")
        if type(self.seed) is not int:
            raise ValueError("seed must be an integer")
        if any(type(x) is not int or x <= 0 for x in (self.micro_batch, self.accumulation)):
            raise ValueError("batch and accumulation must be positive integers")
        if self.order not in {"hash_shuffle", "source"} or self.tail not in {"error", "drop"}:
            raise ValueError("choose explicit source/hash_shuffle and error/drop policies")
        if not self.batches_per_epoch:
            raise ValueError("not enough examples for one complete optimizer update")
        if self.tail == "error" and self.dropped_per_epoch:
            raise ValueError("incomplete optimizer group; choose an explicit tail policy")

    @property
    def effective_batch(self):
        return self.micro_batch * self.accumulation

    @property
    def batches_per_epoch(self):
        """Count of consumable microbatches, always a multiple of accumulation."""
        return (len(self.sample_ids) // self.effective_batch) * self.accumulation

    @property
    def dropped_per_epoch(self):
        return len(self.sample_ids) % self.effective_batch

    def contract(self) -> dict:
        """Record under the training section of the resume fingerprint."""
        ids = self.sample_ids if self.order == "source" else sorted(self.sample_ids)
        return {"version": "replay-batch-plan-v1", "seed": self.seed, "order": self.order,
                "tail": self.tail, "sample_count": len(ids), "dropped": self.dropped_per_epoch,
                "sample_ids_sha256": hashlib.sha256(_encode(ids)).hexdigest(),
                "micro_batch": self.micro_batch, "accumulation": self.accumulation}

    def epoch_plan(self, stage: int, epoch: int) -> EpochPlan:
        if any(type(x) is not int or x < 0 for x in (stage, epoch)):
            raise ValueError("stage and epoch must be nonnegative integers")
        ids = self.sample_ids
        if self.order == "hash_shuffle":
            def key(sample_id):
                return hashlib.sha256(_encode(["replay-batch-plan-v1", self.seed, stage, epoch,
                                                sample_id])).digest(), sample_id
            ids = tuple(sorted(ids, key=key))
        return EpochPlan(stage, epoch, ids, self.micro_batch, self.accumulation,
                         self.batches_per_epoch)


@dataclass(frozen=True)
class EpochPlan:
    stage: int
    epoch: int
    ordered_ids: tuple[str, ...]
    micro_batch: int
    accumulation: int
    batches_per_epoch: int

    def next_group(self, progress: ResumeProgress) -> StepBatchGroup | None:
        """Return a planned optimizer update, or None at the epoch boundary."""
        cursor = progress.next_batch
        if (progress.stage, progress.epoch) != (self.stage, self.epoch):
            raise ValueError("cursor does not match this stage and epoch")
        if cursor > self.batches_per_epoch or cursor % self.accumulation:
            raise ValueError("cursor is not a valid optimizer-step boundary")
        if cursor == self.batches_per_epoch:
            return None
        end = cursor + self.accumulation
        return StepBatchGroup(
            tuple(self.ordered_ids[i*self.micro_batch:(i+1)*self.micro_batch]
                  for i in range(cursor, end)),
            ResumeProgress(progress.optimizer_steps + 1, self.stage, self.epoch, end),
        )


@dataclass(frozen=True)
class StepBatchGroup:
    batches: tuple[tuple[str, ...], ...]
    after_step: ResumeProgress
