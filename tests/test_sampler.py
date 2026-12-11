import unittest

from coconut_small.checkpoint import ResumeProgress
from coconut_small.sampler import BatchPlan


class BatchReplayTest(unittest.TestCase):
    def setUp(self):
        self.ids = tuple(f"id-{i}" for i in range(16))

    def test_restart_after_two_steps_replays_same_ids(self):
        spec = BatchPlan(self.ids, 13, 2, 2)
        epoch = spec.epoch_plan(2, 1)
        initial = ResumeProgress(8, 2, 1, 0)
        first = epoch.next_group(initial)
        second = epoch.next_group(first.after_step)
        later_epoch = BatchPlan(tuple(reversed(self.ids)), 13, 2, 2).epoch_plan(2, 1)
        third = later_epoch.next_group(second.after_step)
        self.assertEqual(third, epoch.next_group(second.after_step))
        fourth = epoch.next_group(third.after_step)
        self.assertIsNone(epoch.next_group(fourth.after_step))
        self.assertEqual(fourth.after_step, ResumeProgress(12, 2, 1, 8))
        all_ids = [i for group in (first, second, third, fourth)
                   for batch in group.batches for i in batch]
        self.assertCountEqual(all_ids, self.ids)

    def test_stage_seed_epoch_and_identity(self):
        spec = BatchPlan(self.ids, 13, 2, 2)
        self.assertNotEqual(spec.epoch_plan(1, 0), spec.epoch_plan(0, 0))
        self.assertNotEqual(spec.epoch_plan(0, 1).ordered_ids, spec.epoch_plan(0, 0).ordered_ids)
        self.assertNotEqual(spec.epoch_plan(1, 0).ordered_ids, spec.epoch_plan(0, 0).ordered_ids)
        other = BatchPlan(tuple(reversed(self.ids)), 13, 2, 2)
        self.assertEqual(spec.contract(), other.contract())
        self.assertNotEqual(spec.contract(), BatchPlan(self.ids, 14, 2, 2).contract())

    def test_source_policy_tail_is_explicit(self):
        with self.assertRaisesRegex(ValueError, "tail policy"):
            BatchPlan(self.ids[:15], 13, 2, 2)
        spec = BatchPlan(self.ids[:15], 13, 2, 2, order="source", tail="drop")
        self.assertEqual(spec.dropped_per_epoch, 3)
        epoch = spec.epoch_plan(0, 0)
        self.assertEqual(epoch.next_group(ResumeProgress(0, 0, 0, 0)).batches,
                         (("id-0", "id-1"), ("id-2", "id-3")))
        self.assertEqual(epoch.next_group(ResumeProgress(2, 0, 0, 4)).batches,
                         (("id-8", "id-9"), ("id-10", "id-11")))
        self.assertIsNone(epoch.next_group(ResumeProgress(3, 0, 0, 6)))

    def test_rejects_invalid_cursors_and_duplicates(self):
        epoch = BatchPlan(self.ids, 13, 2, 2).epoch_plan(1, 1)
        with self.assertRaisesRegex(ValueError, "stage and epoch"):
            epoch.next_group(ResumeProgress(0, 0, 0, 0))
        for batch in (1, 9, 10):
            with self.assertRaisesRegex(ValueError, "boundary"):
                epoch.next_group(ResumeProgress(0, 1, 1, batch))
        with self.assertRaisesRegex(ValueError, "unique"):
            BatchPlan(("dup",) * 4, 13, 2, 2)
