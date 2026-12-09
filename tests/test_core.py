import io
import unittest
from types import SimpleNamespace

import torch
from torch import nn

from coconut_small.core import CoconutReference


class TinyDecoder(nn.Module):
    """Synthetic causal prefix mean; independent of internet or Transformers."""

    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(16, 8)
        self.mix = nn.Linear(8, 8, bias=False)
        self.head = nn.Linear(8, 16, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, *, inputs_embeds, attention_mask, **kwargs):
        mask = attention_mask[:, :, None]
        mean = (inputs_embeds * mask).cumsum(1) / mask.cumsum(1).clamp_min(1)
        state = torch.tanh(self.mix(mean))
        return SimpleNamespace(logits=self.head(state), hidden_states=(state,))


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        self.wrapper = CoconutReference(TinyDecoder(), thought_id=9, start_id=8, end_id=10)
        self.ids = torch.tensor([[1, 8, 9, 9, 10, 3], [2, 8, 9, 9, 10, 0]])
        self.mask = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]])

    def test_two_differentiable_thoughts_and_ablation(self):
        out = self.wrapper(self.ids, self.mask, labels=self.ids)
        self.assertEqual(len(out.thought_states), 2)
        through_first = torch.autograd.grad(out.thought_states[1].sum(), out.thought_states[0],
                                            retain_graph=True)[0]
        self.assertGreater(through_first.abs().sum().item(), 0)
        self.assertTrue(torch.isfinite(out.loss).item())
        out.loss.backward()
        self.assertGreater(self.wrapper.model.emb.weight.grad[1].abs().sum().item(), 0)
        self.assertEqual(self.wrapper.model.emb.weight.grad[9].abs().sum().item(), 0)
        no_thought = self.wrapper(self.ids, self.mask, replace_thoughts=False)
        self.assertEqual(no_thought.thought_states, ())
        self.assertFalse(torch.allclose(out.logits[:, 4], no_thought.logits[:, 4]))

    def test_batch_vs_single_with_right_padding(self):
        batched = self.wrapper(self.ids, self.mask).logits
        single = self.wrapper(self.ids[1:2, :5]).logits
        torch.testing.assert_close(batched[1:2, :5], single)

    def test_shift_and_mask(self):
        labels = self.ids.clone()
        labels[1, 5] = 99  # padding, ignored even if not in vocabulary
        out = self.wrapper(self.ids, self.mask, labels)
        expected = nn.functional.cross_entropy(
            out.logits[[0], [4]].float(),
            torch.tensor([3]),
        )
        torch.testing.assert_close(out.loss, expected)

    def test_reload_and_no_markers(self):
        before = self.wrapper(self.ids, self.mask).logits
        buf = io.BytesIO()
        torch.save(self.wrapper.state_dict(), buf)
        buf.seek(0)
        clone = CoconutReference(TinyDecoder(), thought_id=9, start_id=8, end_id=10)
        clone.load_state_dict(torch.load(buf, weights_only=True), strict=True)
        torch.testing.assert_close(before, clone(self.ids, self.mask).logits, atol=0, rtol=0)
        self.assertEqual(clone(torch.tensor([[1, 3]])).thought_states, ())
        self.assertEqual(clone(torch.tensor([[1, 8, 10, 3]])).thought_states, ())

    def test_reject_malformed_and_unaligned_inputs(self):
        for ids, mask, pattern in (
            (torch.tensor([[1, 8, 9, 4, 10]]), None, "contiguous"),
            (torch.tensor([[1, 8, 9, 10, 3], [1, 2, 8, 9, 10]]), None, "align"),
            (self.ids, torch.tensor([[0, 1, 1, 1, 1, 1]] * 2), "right-padded"),
        ):
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, pattern):
                    self.wrapper(ids, mask)


if __name__ == "__main__":
    unittest.main()
