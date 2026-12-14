"""CPU-only random-config feasibility test; not a pretrained result."""
import json

import torch
import transformers


def probe(model, name):
    """Force two latent replacements and test gradient plus reload parity."""
    model.eval()
    tokens = torch.tensor([[4, 9, 7, 7, 13, 20]])
    embeddings = model.get_input_embeddings()(tokens)
    bridge = []
    for i in (2, 3):
        result = model(inputs_embeds=embeddings[:, :i], use_cache=False,
                       output_hidden_states=True)
        vector = result.hidden_states[-1][:, -1:, :]
        vector.retain_grad()
        bridge.append(vector)
        embeddings = torch.cat((embeddings[:, :i], vector, embeddings[:, i + 1:]), dim=1)
    logits = model(inputs_embeds=embeddings, use_cache=False).logits
    assert logits.shape == (1, 6, 64)
    loss = torch.nn.functional.cross_entropy(logits[:, -2, :], tokens[:, -1])
    loss.backward()
    grad = [float(v.grad.norm()) for v in bridge]
    assert all(g > 0 and torch.isfinite(v.grad).all() for g, v in zip(grad, bridge))
    labels = torch.tensor([[-100, -100, -100, -100, -100, 20]])
    zero = model(input_ids=tokens, labels=labels, use_cache=False)
    assert torch.isfinite(zero.loss) and not torch.allclose(logits, zero.logits)
    copy = type(model)(model.config).eval()
    copy.load_state_dict(model.state_dict(), strict=True)
    with torch.no_grad():
        rescored = copy(inputs_embeds=embeddings.detach(), use_cache=False).logits
    torch.testing.assert_close(logits.detach(), rescored, rtol=0, atol=0)
    return {"architecture": name, "latent_gradient_norms": grad, "exact_reload": True}


def main():
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    params = dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, max_position_embeddings=64, pad_token_id=0)
    findings = [
        probe(transformers.LlamaForCausalLM(transformers.LlamaConfig(**params)), "Llama/SmolLM2 family"),
        probe(transformers.Qwen3ForCausalLM(transformers.Qwen3Config(head_dim=8, **params)), "Qwen3 family"),
    ]
    print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__,
                      "device": "cpu", "random_config_only": True, "findings": findings}))


if __name__ == "__main__":
    main()
