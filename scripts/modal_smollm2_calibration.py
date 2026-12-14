"""No-image-build Modal launcher for the bounded SmolLM2 calibration."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

IMAGE_ID = "im-GYYHaMJMKETlbgCvh62lOr"
ENVIRONMENT = "main"
RUNTIME_VOLUME = "coconut-gpt2-runtime-assets-v1"
ASSETS_SITE = "/runtime/prepared-v1/coco-runtime-arm-20261210-a1/site"
OUTPUT_VOLUME = "coconut-small-artifacts"
GPU = "L4"
TIMEOUT = 600
SCREEN_TIMEOUT = 2700
THREE_ARM_TIMEOUT = 3000
STARTUP = 120
SCALEDOWN = 2
IMAGE_PYTHON = (3, 12)
SOURCES = ("run_smollm2_prontoqa_screen.py", "probe_coconut_smollm2_pretrained_cpu.py",
           "freeze_smollm2_prontoqa_subset.py", "gpt2_l4_preflight_worker.py", "prepare_prontoqa.py")
DATA = {
    "manifest.json": "96bb0b10bbf9e3f56757002ce37770467428f480cc59634ce5c464debd63f282",
    "train.json": "4534fb8be85bf2d4e919abcb6cfc2fc080a1d5bd3cb0565bb8b492c331ff2eb4",
    "validation.json": "a5ce6763bc2483cc2c35b172271f05df69940799dc7aea57605e899cce46b6ac",
}
MODEL_REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
MODEL = {
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "generation_config.json": "2056c988e990b0d13670f63f2f3b87b3b6d07edaf7a3416998ba27dab2d8a059",
    "merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
    "special_tokens_map.json": "e786b595b9a23148bf1630df78d9037a048ea671e48bfd3549a1e3c233742bb3",
    "tokenizer_config.json": "4bb9af56a342753d39374f4016a16574cab299fe088e896f425ce3c433f61424",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
}
WHEELS = {
    "huggingface_hub-0.36.2-py3-none-any.whl": "48f0c8eac16145dfce371e9d2d7772854a4f591bcb56c9cf548accf531d54270",
    "safetensors-0.7.0-cp38-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "dac7252938f0696ddea46f5e855dd3138444e82236e3be475f54929f0c510d48",
    "tokenizers-0.22.1-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "e2ef6063d7a84994129732b47e7915e8710f27f99f3a3260b8a38fc7ccd083f4",
    "transformers-4.57.1-py3-none-any.whl": "b10d05da8fa67dc41644dbbf9bc45a44cb86ae33da6f9295f5fbf5b7890bd267",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(directory, required):
    for name, digest in required.items():
        path = directory / name
        if not path.is_file() or sha(path) != digest:
            raise ValueError(f"Missing or invalid input: {name}")


def inputs(data, snapshot, wheels, source):
    if snapshot.name != MODEL_REV:
        raise ValueError("snapshot path must end with the model revision")
    if (data / "test.json").exists():
        raise ValueError("use a physically separated train/dev-only directory")
    for where, required in ((data, DATA), (snapshot, MODEL), (wheels, WHEELS)):
        verify(where, required)
    mounts = [(source / name, str(PurePosixPath("/work/code") / name)) for name in SOURCES]
    for local, remote, files in ((data, "/work/data", DATA),
                                  (snapshot, "/work/model/"+MODEL_REV, MODEL),
                                  (wheels, "/work/wheels", WHEELS)):
        mounts.extend((local / name, str(PurePosixPath(remote) / name)) for name in files)
    if not all(local.is_file() for local, _ in mounts):
        raise ValueError("source set is incomplete")
    return mounts


def worker(run_id, code_sha, gate=False, screen=False, confirm=False, seed=2026):
    import modal
    run = Path("/out/smollm2-gpu-calibration-v1") / run_id
    run.mkdir(parents=True, exist_ok=False)
    artifact_volume = modal.Volume.from_name(OUTPUT_VOLUME, environment_name=ENVIRONMENT)
    env = {**os.environ, "PYTHONPATH": f"/tmp/smollm-overlay:{ASSETS_SITE}:/work/code",
           "USE_TF": "0", "USE_TORCH": "1", "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "2",
           "OPENBLAS_NUM_THREADS": "2", "PIP_NO_INDEX": "1"}
    try:
        verify(Path("/work/code"), code_sha)
        if (Path("/work/data") / "test.json").exists():
            raise ValueError("test must not be mounted")
        verify(Path("/work/data"), DATA)
        verify(Path("/work/model") / MODEL_REV, MODEL)
        verify(Path("/work/wheels"), WHEELS)
        if not Path(ASSETS_SITE, "torch", "__init__.py").is_file():
            raise FileNotFoundError("previous CUDA Torch overlay unavailable")
        with (run / "worker.log").open("x", encoding="utf8") as log:
            def once(cmd, timeout):
                subprocess.run(cmd, check=True, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)

            once([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                  "--target", "/tmp/smollm-overlay", *[f"/work/wheels/{n}" for n in WHEELS]], 75)

            once([sys.executable, "-c",
                  "import torch,transformers,tokenizers; "
                  "assert torch.__version__=='2.5.1+cu124' and torch.version.cuda=='12.4'; "
                  "assert torch.cuda.device_count()==1 and 'L4' in torch.cuda.get_device_name(0); "
                  "assert transformers.__version__=='4.57.1' and tokenizers.__version__=='0.22.1'; "
                  "print(torch.__version__, torch.cuda.get_device_name(0))"], 45)

            mode = "--authorize-gpu" if screen else ("--gpu-overfit-gate" if gate else "--gpu-calibration")
            params = ["--three-arm", "--seed", str(seed)] if confirm else []
            once([sys.executable, "/work/code/run_smollm2_prontoqa_screen.py", mode, *params,
                  "--data", "/work/data", "--snapshot", f"/work/model/{MODEL_REV}",
                  "--receipt", str(run/"receipt.json"), "--artifacts", str(run/"weights")], 2750 if confirm else (2500 if screen else 430))
        result = json.loads((run / "receipt.json").read_text())
        assert result["classification"] == ("development_screen_only" if screen else ("engineering_gpu_overfit_gate" if gate else "engineering_gpu_calibration"))
        assert result["data"]["actual_train_rows"] == (1000 if screen else (8 if gate else 16))
        assert result["data"]["actual_dev_rows"] == (40 if screen else (2 if gate else 4))
        if screen:
            assert result["decode_cap"] == 128
        if confirm:
            assert result["seed"] == seed and result["result"]["answer_only"]["train"]["updates"] == 125
            assert all(len(result["result"][a]["dev"]["rows"]) == 40 for a in ("cot", "coconut", "answer_only"))
        assert result["data"]["test_opened"] is False
        assert all(result["result"][k]["train"]["updates"] == (125 if screen else (16 if gate else 2)) for k in ("cot", "coconut"))
        return result
    finally:
        artifact_volume.commit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--wheels", required=True, type=Path)
    p.add_argument("--run-id", required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--overfit-gate", action="store_true")
    mode.add_argument("--screen", action="store_true")
    mode.add_argument("--three-arm", action="store_true")
    p.add_argument("--seed", type=int, choices=(2026, 2027, 2028), default=2026)
    p.add_argument("--approved-calibration", action="store_true")
    a = p.parse_args()
    if not re.fullmatch(r"smol-cal-[a-z0-9-]{8,45}", a.run_id):
        p.error("unique run ID required, prefixed smol-cal-")
    if a.approved_calibration and sys.version_info[:2] != IMAGE_PYTHON:
        p.error("the serialized worker requires local Python 3.12 to match the existing Modal image")
    if a.seed != 2026 and not a.three_arm:
        p.error("nondefault seed requires the three-arm screen")
    screen = a.screen or a.three_arm
    runtime_timeout = THREE_ARM_TIMEOUT if a.three_arm else (SCREEN_TIMEOUT if screen else TIMEOUT)
    mounts = inputs(a.data, a.snapshot, a.wheels, Path(__file__).resolve().parent)
    code_sha = {local.name: sha(local) for local, dest in mounts if dest.startswith("/work/code/")}
    print(json.dumps({"dry_run": not a.approved_calibration, "run_id": a.run_id,
                      "image": IMAGE_ID, "overfit_gate": a.overfit_gate, "screen": screen, "three_arm": a.three_arm, "seed": a.seed, "data_mounts": list(DATA), "test_mounted": False,
                      "mount_count": len(mounts), "mounted_bytes": sum(s.stat().st_size for s,_ in mounts),
                      "gpu": GPU, "cpu": 2, "memory_mb": 8192, "runtime_timeout_s": runtime_timeout,
                      "startup_timeout_s": STARTUP, "scaledown_window_s": SCALEDOWN,
                      "image_python": ".".join(map(str, IMAGE_PYTHON)), "retry_count": 0, "code_sha256": code_sha}), flush=True)
    if not a.approved_calibration:
        return
    import modal
    image = modal.Image.from_id(IMAGE_ID)
    for local, dest in mounts:
        image = image.add_local_file(local, dest, copy=False)
    runtime = modal.Volume.from_name(RUNTIME_VOLUME, environment_name=ENVIRONMENT)
    out = modal.Volume.from_name(OUTPUT_VOLUME, environment_name=ENVIRONMENT)
    app = modal.App("coconut-smollm2-calibration-v1")
    if hasattr(runtime, "with_mount_options"):
        runtime = runtime.with_mount_options(read_only=True)
    job = app.function(image=image, gpu=GPU, cpu=2.0, memory=8192, serialized=True,
                       volumes={"/runtime": runtime, "/out": out}, timeout=runtime_timeout,
                       startup_timeout=STARTUP, retries=0, max_containers=1, min_containers=0,
                       scaledown_window=SCALEDOWN, single_use_containers=True, block_network=True,
                       include_source=False)(worker)
    with modal.enable_output(), app.run(environment_name=ENVIRONMENT, detach=screen):
        call = job.spawn(a.run_id, code_sha, a.overfit_gate, screen, a.three_arm, a.seed)
        print(json.dumps({"modal_app": app.app_id, "modal_call": call.object_id}), flush=True)
        if not screen:
            print(json.dumps(call.get(timeout=runtime_timeout+STARTUP+30)), flush=True)


if __name__ == "__main__":
    main()
