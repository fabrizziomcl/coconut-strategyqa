"""One CPU engineering update with actual pinned SmolLM2 weights; synthetic only."""
import argparse
import gc
import hashlib
import json
import tempfile
import time
from pathlib import Path

import torch
import transformers
from huggingface_hub import snapshot_download

REPO = "HuggingFaceTB/SmolLM2-135M"
REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
MARKERS = ("<|start-latent|>", "<|end-latent|>", "<|latent|>")


def forward(model, tokens, mask, positions, *, retain=False):
    embeddings = model.get_input_embeddings()(tokens)
    bridges = []
    for i in positions:
        hidden = model(inputs_embeds=embeddings[:, :i], attention_mask=mask[:, :i],
                       output_hidden_states=True, use_cache=False).hidden_states[-1][:, -1:, :]
        if retain:
            hidden.retain_grad()
            bridges.append(hidden)
        embeddings = torch.cat((embeddings[:, :i], hidden, embeddings[:, i + 1:]), 1)
    logits = model(inputs_embeds=embeddings, attention_mask=mask, use_cache=False).logits
    return logits, bridges


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--receipt", type=Path)
    args = p.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(3)
    torch.manual_seed(2026)
    cache = Path.home()/".cache"/"coconut-public-models"/REV
    root = Path(snapshot_download(REPO, revision=REV, token=False, local_files_only=args.offline,
                                  local_dir=cache, max_workers=2,
                                  allow_patterns=["*.safetensors", "*.json", "vocab.*", "merges.txt"]))
    assert root.name == REV
    with (root / "model.safetensors").open("rb") as f:
        weight_sha = hashlib.file_digest(f, "sha256").hexdigest()
    if weight_sha != "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1":
        raise ValueError("Pretrained weights do not match the pinned Hub digest")
    tokenizer = transformers.AutoTokenizer.from_pretrained(root, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = transformers.AutoModelForCausalLM.from_pretrained(
        root, local_files_only=True, use_safetensors=True, torch_dtype=torch.float32).eval()
    assert model.config.model_type == "llama"
    original = len(tokenizer)
    assert all(tokenizer.add_tokens(m) == 1 for m in MARKERS)
    st, en, latent = tokenizer.convert_tokens_to_ids(MARKERS)
    assert (st, en, latent) == tuple(range(original, original + 3))
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    donor = tokenizer.encode(":", add_special_tokens=False)
    assert len(donor) == 1
    with torch.no_grad():
        for head in (model.get_input_embeddings(), model.get_output_embeddings()):
            assert head.weight.shape[0] == len(tokenizer)
            head.weight[original:].copy_(head.weight[donor[0]].expand(3, -1))
    prefix = tokenizer.encode("Does a maple count as a tree?", add_special_tokens=False)
    future = tokenizer.encode(" Yes.", add_special_tokens=False)
    assert prefix and len(future) >= 2
    rows = prefix + [st, latent, latent, en] + future
    x = torch.tensor([rows])
    mask = torch.ones_like(x)
    pos = (len(prefix) + 1, len(prefix) + 2)
    target = x[:, 1:].clone()
    target[:, :len(prefix) + 3] = -100
    opt = torch.optim.SGD(model.parameters(), lr=0.0001)
    out, bridges = forward(model, x, mask, pos, retain=True)
    before = out.detach()[:, -2, :].clone()
    loss = torch.nn.functional.cross_entropy(out[:, :-1].reshape(-1, len(tokenizer)), target.reshape(-1))
    with torch.no_grad():
        changed = out.detach().clone()
        changed[:, :len(prefix) + 3] = 0
        other = torch.nn.functional.cross_entropy(changed[:, :-1].reshape(-1, len(tokenizer)), target.reshape(-1))
        torch.testing.assert_close(other, loss.detach(), rtol=0, atol=0)
    loss.backward()
    norms = [float(h.grad.norm()) for h in bridges]
    assert all(torch.isfinite(h.grad).all() and n > 0 for h, n in zip(bridges, norms))
    opt.step()
    opt.zero_grad(set_to_none=True)
    del out, changed, bridges, opt
    with torch.no_grad():
        after, _ = forward(model, x, mask, pos)
        assert not torch.equal(after[:, -2, :], before)
        direct, _ = forward(model, x, mask, ())
        assert not torch.allclose(after[:, -2, :], direct[:, -2, :])
        padded = torch.nn.functional.pad(x, (0, 2), value=tokenizer.pad_token_id)
        pm = torch.nn.functional.pad(mask, (0, 2), value=0)
        batch, _ = forward(model, padded.repeat(2, 1), pm.repeat(2, 1), pos)
        torch.testing.assert_close(batch[0, :x.shape[1]], after[0], atol=0.00015, rtol=0.00002)
        reference = after[:, -2:, :].clone()
    config = model.config
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)/"engineering.pt"
        torch.save(model.state_dict(), path)
        del model
        gc.collect()
        loaded = transformers.AutoModelForCausalLM.from_config(config).eval()
        loaded.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        with torch.no_grad():
            out, _ = forward(loaded, x, mask, pos)
            torch.testing.assert_close(out[:, -2:, :], reference, rtol=0, atol=0)
    receipt = {"model": REPO, "revision": REV, "safetensors_sha256": weight_sha,
               "markers": [st, en, latent], "torch": torch.__version__, "transformers": transformers.__version__,
               "device": "cpu", "scope": "full-recompute; one SGD update on one synthetic prompt, no benchmark rows",
               "checks": ["finite nonzero latent gradients", "ignored-label invariance", "weights update affecting logits",
                          "latent intervention changes logits", "same-prefix duplicate-batch/right-padding invariance",
                          "exact post-update state-dict round trip"],
               "latent_gradient_norms": norms, "seconds": round(time.perf_counter()-start, 3)}
    if args.receipt:
        with args.receipt.open("x", encoding="utf8") as f: json.dump(receipt, f, indent=2)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
