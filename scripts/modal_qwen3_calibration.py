"""No-image-build Modal launcher for the bounded Qwen3 calibration."""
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
TIMEOUT = 1080
DIAGNOSTIC_TIMEOUT = 480
DIAGNOSTIC_CHILD_TIMEOUT = 300
STARTUP = 120
SCALEDOWN = 2
IMAGE_PYTHON = (3, 12)
SOURCES = ("run_smollm2_prontoqa_screen.py", "probe_coconut_smollm2_pretrained_cpu.py",
           "freeze_smollm2_prontoqa_subset.py", "gpt2_l4_preflight_worker.py", "prepare_prontoqa.py", "run_qwen3_l4_calibration.py", "probe_coconut_qwen3_pretrained_cpu.py", "stage_l4_runtime_assets.py", "verify_l4_runtime_overlay.py")
DATA = {
    "manifest.json": "96bb0b10bbf9e3f56757002ce37770467428f480cc59634ce5c464debd63f282",
    "train.json": "4534fb8be85bf2d4e919abcb6cfc2fc080a1d5bd3cb0565bb8b492c331ff2eb4",
    "validation.json": "a5ce6763bc2483cc2c35b172271f05df69940799dc7aea57605e899cce46b6ac",
}
MODEL_REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
MODEL = {'config.json': '504a6b58c4271583724e66584b6b7698aea18450209df6b2f7582df0e89cee59', 'generation_config.json': '8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8', 'merges.txt': '8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5', 'model.safetensors': 'cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba', 'tokenizer_config.json': '3c04ed3ca964ea2f6b2b5faf0dc4d31aec1cb1e8b4bcf63f402d295046b422b5', 'tokenizer.json': 'c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539', 'vocab.json': 'ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910'}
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


def worker(run_id, code_sha, diagnostic=False):
    import modal
    run = Path("/out/qwen3-gpu-calibration-v1") / run_id
    claim = modal.Dict.from_name("coconut-qwen3-calibration-v1-claims", environment_name=ENVIRONMENT, create_if_missing=True)
    if not claim.put(run_id, {"started": True}, skip_if_exists=True):
        raise RuntimeError("run already claimed")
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

            child = [sys.executable, "/work/code/run_qwen3_l4_calibration.py",
                  "--data", "/work/data", "--snapshot", f"/work/model/{MODEL_REV}",
                  "--receipt", str(run/"receipt.json")]
            if diagnostic:
                child.append("--diagnose-first-cot-step")
            once(child, DIAGNOSTIC_CHILD_TIMEOUT if diagnostic else 935)
        result = json.loads((run / "receipt.json").read_text())
        assert (result["train_rows"],result["dev_rows"],result["decode_cap"],result["test_opened"]) == (16,4,128,False)
        if diagnostic:
            assert result["stopped_after"] == "cot.first_optimizer_step_end"
            assert result["dev_scored"] is False and "result" not in result
        else:
            assert all(result["result"][n]["train"]["updates"] == 2 for n in ("cot","coconut","answer_only"))
        return result
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
        last_stage = None
        log_path = run / "worker.log"
        if log_path.is_file():
            for line in log_path.read_text(encoding="utf8", errors="replace").splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get("event") == "qwen_stage":
                    last_stage = event
        with (run / "failure.json").open("x", encoding="utf8") as out:
            failure = {"last_stage": last_stage, "test_mounted": False,
                       "diagnostic_only": diagnostic}
            if isinstance(error, subprocess.TimeoutExpired):
                failure.update(status="child_timeout", timeout_s=error.timeout)
            else:
                failure.update(status="child_exit_error", returncode=error.returncode)
            json.dump(failure, out, indent=2)
        raise
    finally:
        artifact_volume.commit()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--wheels", required=True, type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--approved-calibration", action="store_true")
    p.add_argument("--diagnose-first-cot-step", action="store_true")
    a = p.parse_args()
    prefix = "qwen-diag" if a.diagnose_first_cot_step else "qwen-cal"
    if not re.fullmatch(prefix + r"-[a-z0-9-]{8,45}", a.run_id):
        p.error(f"unique run ID required, prefixed {prefix}-")
    if a.approved_calibration and sys.version_info[:2] != IMAGE_PYTHON:
        p.error("the serialized worker requires local Python 3.12 to match the existing Modal image")
    runtime_timeout = DIAGNOSTIC_TIMEOUT if a.diagnose_first_cot_step else TIMEOUT
    mounts = inputs(a.data, a.snapshot, a.wheels, Path(__file__).resolve().parent)
    code_sha = {local.name: sha(local) for local, dest in mounts if dest.startswith("/work/code/")}
    print(json.dumps({"dry_run": not a.approved_calibration, "run_id": a.run_id,
                      "image": IMAGE_ID, "arms": ["cot"] if a.diagnose_first_cot_step else ["cot","coconut","answer_only"], "diagnostic_only": a.diagnose_first_cot_step, "dev_scored": not a.diagnose_first_cot_step, "train": 16, "dev": 4, "decode_cap": 128, "data_mounts": list(DATA), "test_mounted": False,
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
    app = modal.App("coconut-qwen3-calibration-v1")
    runtime = runtime.read_only()
    job = app.function(image=image, gpu=GPU, cpu=(2.0,2.0), memory=(8192,8192), serialized=True,
                       volumes={"/runtime": runtime, "/out": out}, timeout=runtime_timeout,
                       startup_timeout=STARTUP, retries=0, max_containers=1, min_containers=0,
                       scaledown_window=SCALEDOWN, single_use_containers=True, block_network=True,
                       include_source=False)(worker)
    with modal.enable_output(), app.run(environment_name=ENVIRONMENT, detach=False):
        call = job.spawn(a.run_id, code_sha, a.diagnose_first_cot_step)
        print(json.dumps({"modal_app": app.app_id, "modal_call": call.object_id}), flush=True)
        try:
            print(json.dumps(call.get(timeout=runtime_timeout+STARTUP)), flush=True)
        except (TimeoutError, KeyboardInterrupt):
            call.cancel(terminate_containers=True)
            raise


if __name__ == "__main__":
    main()
