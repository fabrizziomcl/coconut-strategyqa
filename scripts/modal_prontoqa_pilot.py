"""Prepare or launch exactly one conditional budget-approved Coconut L4 calibration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time

import modal

from prontoqa_calibrate import (
    DEFAULT_MINUTES, GPU_LIMIT_SECONDS, GRACE_SECONDS, L4_FULL_RATE, MOUNT,
    PROJECT_LEASE, PROJECT_VOLUME, UPSTREAM, UPSTREAM_ROOT, atomic_write,
    bounded_config, claim_execution_once, safe_id, verify_data,
)

APP_NAME = "coconut-prontoqa-l4-calibration"
app = modal.App(APP_NAME)
volume = modal.Volume.from_name(PROJECT_VOLUME, create_if_missing=False)
local = Path(__file__).resolve().parent
remote = "/opt/coconut-pilot"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.5.1", "numpy==2.1.3", "transformers==4.46.2",
        "wandb==0.18.7", "datasets==3.1.0", "tqdm==4.67.0", "PyYAML==6.0.2",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .run_commands(
        f"git init -q {UPSTREAM_ROOT}",
        f"git -C {UPSTREAM_ROOT} fetch --depth 1 https://github.com/facebookresearch/coconut.git {UPSTREAM}",
        f"git -C {UPSTREAM_ROOT} -c advice.detachedHead=false checkout --detach FETCH_HEAD",
        f'test "$(git -C {UPSTREAM_ROOT} rev-parse HEAD)" = "{UPSTREAM}"',
    )
    .add_local_file(str(local / "prontoqa_calibrate.py"), f"{remote}/prontoqa_calibrate.py")
    .add_local_file(str(local / "prepare_prontoqa.py"), f"{remote}/prepare_prontoqa.py")
)


@app.function(image=image, gpu="L4", cpu=(4.0, 4.0), memory=(16384, 16384),
              timeout=GPU_LIMIT_SECONDS, max_containers=1, retries=0,
              volumes={MOUNT: volume})
def run_calibration(run_id: str, data_id: str, manifest_sha: str,
                    minutes: int, micro_batch: int, measured_steps: int):
    safe_id(run_id)
    safe_id(data_id)
    cfg = bounded_config(minutes, micro_batch, measured_steps)
    # Preemption can re-enter the function even with retries=0.
    # Persist this claim outside the container before opening model or starting the worker.
    claim_execution_once(modal.Dict.from_name(PROJECT_LEASE, create_if_missing=False), run_id)
    started = time.monotonic()
    out = Path(MOUNT) / "runs" / run_id
    out.mkdir(parents=True, exist_ok=False)
    state = {"status": "running", "run_id": run_id, "data_id": data_id,
             "manifest_sha256": manifest_sha, "config": cfg,
             "gross_gpu_cpu_memory_hard_timeout_estimate_usd": L4_FULL_RATE * GPU_LIMIT_SECONDS / 3600,
             "scope": "engineering_only"}
    parent_record = out / "provider.json"
    atomic_write(parent_record, state)
    volume.commit()
    with (out / "runner.log").open("w", encoding="utf-8") as log:
        child = None
        try:
            deadline = started + minutes * 60
            seconds = int(deadline - time.monotonic())
            if seconds <= 0:
                raise TimeoutError("deadline reached before worker startup")
            env = dict(os.environ, HF_HOME="/tmp/hf-coconut-pilot", TOKENIZERS_PARALLELISM="false",
                       PYTHONUNBUFFERED="1", WANDB_MODE="disabled")
            child = subprocess.Popen(
                ["python", f"{remote}/prontoqa_calibrate.py", "--data-dir", f"{MOUNT}/datasets/{data_id}",
                 "--out", str(out), "--manifest-sha", manifest_sha, "--minutes", str(minutes),
                 "--micro-batch", str(micro_batch), "--measured-steps", str(measured_steps),
                 "--seconds", str(seconds)],
                env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
            if child.wait(timeout=max(1, deadline - time.monotonic())) != 0:
                raise RuntimeError("calibration worker failed; inspect runner.log; no retry")
            measurement = json.loads((out / "measurement.json").read_bytes())
            if measurement.get("status") != "completed" or [x["stage"] for x in measurement["stage_results"]] != [0, 6]:
                raise RuntimeError("worker did not complete both calibration stages")
            state["status"] = "completed"
        except BaseException as exc:
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=10)
            state.update(status="failed", error_type=type(exc).__name__)
            raise
        finally:
            state["wall_seconds"] = time.monotonic() - started
            atomic_write(parent_record, state)
            volume.commit()
    return state


@app.local_entrypoint()
def main(run_id: str, data_id: str, manifest_sha: str,
         minutes: int = DEFAULT_MINUTES, micro_batch: int = 16, measured_steps: int = 3,
         authorized: bool = False):
    """Start only after the operator verifies credits, approval and no PFM overlap."""
    if not authorized:
        raise RuntimeError("--authorized is required after operator approval and billing/PFM checks")
    safe_id(run_id)
    safe_id(data_id)
    bounded_config(minutes, micro_batch, measured_steps)
    # Read all approved data before scheduling an L4; nothing on an ephemeral disk is trusted.
    prefix = f"/datasets/{data_id}/"
    verify_data(lambda n: b"".join(volume.read_file(prefix + n)), manifest_sha)
    if any(str(e.path).lstrip("/").split("/", 2)[:2] == ["runs", run_id]
           for e in volume.iterdir("/", recursive=True)):
        raise RuntimeError("run path already exists; do not resubmit")
    lease = modal.Dict.from_name(PROJECT_LEASE, create_if_missing=True)
    claim = {"run_id": run_id, "manifest_sha256": manifest_sha, "created_unix": int(time.time())}
    if not lease.put("single-authorized-pilot", claim, skip_if_exists=True):
        raise RuntimeError("Coconut pilot already claimed; inspect provider, do not retry blindly")
    call = run_calibration.spawn(run_id, data_id, manifest_sha, minutes, micro_batch, measured_steps)
    print(f"Modal call ID: {call.object_id}; volume: {PROJECT_VOLUME}; run: {run_id}", flush=True)
    # Intentionally leave the lease after any outcome. Releasing it needs a distinct approval.
