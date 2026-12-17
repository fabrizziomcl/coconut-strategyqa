"""CPU parity test for Qwen's bounded warmup snapshot (synthetic data only)."""
import copy
import tempfile
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import run_smollm2_prontoqa_screen as screen
from probe_coconut_qwen3_pretrained_cpu import forward


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    screen.forward = forward
    cfg = Qwen3Config(vocab_size=64, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=2, head_dim=8, tie_word_embeddings=True)
    initial = Qwen3ForCausalLM(cfg)
    initial.register_buffer("parity_int_buffer", torch.tensor([2, 3]))
    class CapturingTokenizer(screen.ToyTokenizer):
        def __init__(self):
            self.continuations = []

        def decode(self, tokens, skip_special_tokens=True):
            self.continuations.append(tuple(tokens))
            return super().decode(tokens, skip_special_tokens=skip_special_tokens)
    rows = [{"question": "A?", "steps": ["A", "B", "C"], "answer": "True"},
            {"question": "B?", "steps": ["D", "E", "F"], "answer": "False"}]
    markers = (3, 4, 5)
    fixed = torch.tensor([[12, 13, 14]])
    arms = ("cot", "coconut", "answer_only")

    def run(snapshot):
        model = copy.deepcopy(initial)
        tok = CapturingTokenizer()
        states, logits = {}, {}

        def trace(stage):
            if stage.endswith(("host_reload_end", "snapshot_restore_end")):
                assert model.get_input_embeddings().weight is model.get_output_embeddings().weight
                with torch.no_grad():
                    logits[stage.split(".")[0]] = model(fixed, use_cache=False).logits.clone()
            if stage.endswith("first_optimizer_step_end"):
                states[stage.split(".")[0]] = copy.deepcopy(model.state_dict())

        result = screen.paired(model, tok, rows, rows[:1], markers, "cpu", accum=2,
                               cap=2, three_arm=True, seed=2026, trace=trace,
                               disk_snapshot=snapshot)
        return result, states, logits, tok.continuations

    with tempfile.TemporaryDirectory() as tmp:
        baseline, expected_states, expected_logits, expected_tokens = run(None)
        changed, actual_states, actual_logits, actual_tokens = run(Path(tmp) / "snapshot")
    assert expected_tokens == actual_tokens and len(actual_tokens) == 3
    for arm in arms:
        assert torch.equal(expected_logits[arm], actual_logits[arm])
        assert expected_states[arm].keys() == actual_states[arm].keys()
        for key in expected_states[arm]:
            assert torch.equal(expected_states[arm][key], actual_states[arm][key]), (arm, key)
        assert changed[arm]["train"]["updates"] == baseline[arm]["train"]["updates"] == 1
        assert changed[arm]["train"]["example_mean_loss"] == baseline[arm]["train"]["example_mean_loss"]
        assert changed[arm]["dev"]["rows"] == baseline[arm]["dev"]["rows"]
    print("Qwen3 CPU: three arms match logits, first update, loss and greedy rows; tied weights intact.")


if __name__ == "__main__":
    main()
