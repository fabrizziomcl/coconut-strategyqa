import importlib.util
from pathlib import Path
import sys
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from coconut_small.gpt2_backend import (MARKERS, backward_rank_means, generated_result,
                                        initialize_markers, parse_answer, project)
from train_prontoqa_scientific import curriculum


class Tokenizer:
    eos_token = "<eos>"
    eos_token_id = 1

    def __init__(self):
        self.ids = {"<<": 2}

    def add_tokens(self, token):
        self.ids[token] = len(self.ids) + 3
        return 1

    def convert_tokens_to_ids(self, token):
        return self.ids[token]

    def __len__(self):
        return 7

    def encode(self, value, add_special_tokens):
        return [3] if add_special_tokens else ([2] if value.startswith("###") else [0])

    def decode(self, values, skip_special_tokens):
        return "Question\nReason\n### True,"


class Heads(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(7, 4)
        self.lm_head = nn.Linear(4, 7, bias=False)

    def get_input_embeddings(self):
        return self.embedding

    def resize_token_embeddings(self, count):
        assert count == self.embedding.num_embeddings

    def generate(self, *, input_ids, attention_mask, max_new_tokens, synced_gpus):
        assert max_new_tokens == 2 and not synced_gpus
        return torch.cat((input_ids, torch.tensor([[2, 1]])), dim=1)


class BackendTest(unittest.TestCase):
    def test_initializer_and_projection_boundaries(self):
        tokenizer = Tokenizer()
        model = Heads()
        original = model.embedding.weight.clone(), model.lm_head.weight.clone()
        ids = initialize_markers(model, tokenizer)
        self.assertEqual(list(tokenizer.ids)[1:], list(MARKERS))
        self.assertEqual(tokenizer.pad_token, tokenizer.eos_token)
        for index in ids:
            torch.testing.assert_close(model.embedding.weight[index], original[0][2], rtol=0, atol=0)
            torch.testing.assert_close(model.lm_head.weight[index], original[1][2], rtol=0, atol=0)
        row = {"question": "Q", "steps": ["a"] * 7, "answer": "True"}
        early = project(row, tokenizer, ids, curriculum()[30], training=True)
        capped = project(row, tokenizer, ids, curriculum()[35], training=True)
        self.assertEqual(early["labels"][:9], [-100] * 9)
        self.assertEqual(early["labels"][9:], [0, 2, 1])
        self.assertEqual(capped["labels"][9:], [2, 1])

    def test_greedy_result_and_paper_parser(self):
        tokenizer = Tokenizer()
        model = Heads()
        ids = initialize_markers(model, tokenizer)
        row = {"id": "a", "question": "Q", "steps": [], "answer": "True"}
        result = generated_result(model, tokenizer, ids, row, curriculum()[40], max_new_tokens=2)
        self.assertEqual((result["exact"], result["new_token_ids"]), (True, [2, 1]))
        self.assertEqual(parse_answer("Q # before ### False, \n"), "False")
        self.assertEqual(parse_answer("no marker"), "no marker")
        self.assertEqual(parse_answer(" ### true"), "true")  # no forced normalization

    def test_rank_means_full_or_partial_and_not_global_token_mean(self):
        for rank_size in (32, 10):
            w = torch.tensor(1.0, requires_grad=True)
            groups = [[rank + 1] * rank_size for rank in range(4)]
            observed = backward_rank_means(groups, lambda batch: w * batch[0],
                                           expected_rows=4 * rank_size)
            self.assertEqual(observed, 2.5)
            self.assertEqual(w.grad.item(), 2.5)
        with self.assertRaisesRegex(ValueError, "four logical rank batches"):
            backward_rank_means([[0]*16, [0]*16, [0]*8], lambda _: None, expected_rows=40)

    @unittest.skipUnless(importlib.util.find_spec("transformers"), "transformers not installed")
    def test_random_transformers_gpt2_marker_copy(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        model = GPT2LMHeadModel(GPT2Config(vocab_size=4, n_embd=16, n_layer=1, n_head=2,
                                           n_positions=32, bos_token_id=0, eos_token_id=1))
        goal = model.get_input_embeddings().weight[2].clone()
        ids = initialize_markers(model, Tokenizer())
        for index in ids:
            torch.testing.assert_close(model.get_input_embeddings().weight[index], goal)
            torch.testing.assert_close(model.lm_head.weight[index], goal)
