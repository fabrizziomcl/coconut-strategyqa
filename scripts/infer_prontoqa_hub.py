"""Run greedy ProntoQA-format generation from a local private Hub snapshot."""
import argparse
import hashlib
from pathlib import Path
import subprocess

SOURCE_REVISION = "27273cb8cca4bb763c041a63b036d0c3b7cbbb48"
SOURCE_SHA256 = "b8e36fc5005cdb824730dbf59b7c7424198225ec685b16662822c24779d8e13d"
WEIGHT_SHA256 = "f314d6b0c8e3aca5f28f7a734094ba1f3a10b1c54fe041cc591c7ec6a22dde0d"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--upstream", required=True, type=Path,
                        help="Local checkout of facebookresearch/coconut at the pinned revision")
    parser.add_argument("--question", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 128:
        parser.error("--max-new-tokens must be 1 to 128")
    import torch
    import transformers
    import tokenizers
    from safetensors.torch import load_file

    if (transformers.__version__, tokenizers.__version__) != ("4.46.2", "0.20.3"):
        raise RuntimeError("Install transformers==4.46.2 and tokenizers==0.20.3")
    revision = subprocess.check_output(
        ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    source = subprocess.check_output(["git", "-C", str(args.upstream), "show", f"{SOURCE_REVISION}:coconut.py"])
    if revision != SOURCE_REVISION or hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("The local Coconut source does not match the pinned revision and digest")
    weight_file = args.snapshot / "coconut.safetensors"
    with weight_file.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != WEIGHT_SHA256:
            raise ValueError("Inference weights do not match the verified export")
    namespace = {"__name__": "coconut_pinned_inference"}
    exec(compile(source, "coconut.py", "exec"), namespace)
    coconut = namespace["Coconut"]
    assets = args.snapshot / "inference_assets"
    tokenizer = transformers.AutoTokenizer.from_pretrained(assets, local_files_only=True)
    start, end, thought = tokenizer.convert_tokens_to_ids(
        ["<|start-latent|>", "<|end-latent|>", "<|latent|>"])
    if (start, end, thought) != (50257, 50258, 50259):
        raise ValueError("Wrong latent token IDs")
    config = transformers.AutoConfig.from_pretrained(assets, local_files_only=True)
    if config.model_type != "gpt2" or config.vocab_size != len(tokenizer):
        raise ValueError("Inconsistent GPT-2 config and tokenizer")
    torch.set_num_threads(2)
    backbone = transformers.AutoModelForCausalLM.from_config(config)
    backbone.generation_config = transformers.GenerationConfig.from_pretrained(
        assets, local_files_only=True)
    model = coconut(backbone, thought, start, end, tokenizer.eos_token_id)
    model.load_state_dict(load_file(str(weight_file)), strict=True)
    model.eval()
    inputs = torch.tensor([tokenizer.encode(args.question + "\n") + [start] + [thought] * 6 + [end]])
    with torch.inference_mode():
        outputs = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                                 max_new_tokens=args.max_new_tokens, synced_gpus=False)
    new_tokens = outputs[0, inputs.shape[1]:].tolist()
    print(tokenizer.decode(new_tokens, skip_special_tokens=True))


if __name__ == "__main__":
    main()
