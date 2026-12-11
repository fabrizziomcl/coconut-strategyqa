"""Runtime-only Modal preparation and verification, no provider imports."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from urllib.parse import unquote, urlparse

from gpt2_l4_preflight_worker import MODEL, REVISION, UPSTREAM, WEIGHT_SHA, sha_file
from verify_l4_runtime_overlay import MAX_BYTES, SCHEMA, assert_host, canonical, name_key, scan, verify

EXACT_WHEELS_SHA = "1621c2826d73f7e589450b356fe7f2ea3ea0e09207291b51a0997cf871b48735"
SKIP_WINDOWS = {"gui-64.exe", "gui.exe", "gui-32.exe", "gui-arm64.exe",
                "cli-arm64.exe", "cli.exe", "cli-32.exe", "cli-64.exe"}
LOCK_SHA = "20f4b70f32324bc7959bd38e947126e2a66afa75a043f85ee5c20b632c69674f"
HOOK_SHA = "2638ce9e2500e572a5e0de7faed6661eb569d1b696fcba07b0dd223da5f5d224"
TORCH_WHEEL_SHA = "bf6484bfe5bc4f92a4a1a1bf553041505e19a911f717065330eb061afe0e14d7"
SOURCE_HASHES = {"coconut.py": "b8e36fc5005cdb824730dbf59b7c7424198225ec685b16662822c24779d8e13d",
                 "dataset.py": "210295572f79cd2dc46ac813eeea95fbf5835978be075e2184c0d76d424d3451"}
MODEL_HASHES = {
    "config.json": "0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4",
    "generation_config.json": "ed0b32ac72c0f5f44a719abb2d7786ea5146c871f83717b7f2018065954de02b",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "model.safetensors": WEIGHT_SHA,
    "tokenizer.json": "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
    "tokenizer_config.json": "5e04eb606e3a1583530a42e36c2a6b6615c86f34fe77e44d9ddeb43ff940931f",
    "vocab.json": "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
}
TOTAL_ASSET_CAP = 8 * 1024**3
HEX = re.compile(r"[a-f0-9]{64}\Z")


def expected_versions(lock_path):
    if sha_file(lock_path) != LOCK_SHA:
        raise ValueError("staged lock is not the independently selected cu124 pin")
    lines = lock_path.read_text().splitlines()
    pins = {}
    for line in lines:
        if not line or line[0].isspace() or line.startswith("#"):
            continue
        top = line.rstrip("\\ ").strip()
        standard = re.fullmatch(r"([a-zA-Z0-9_.-]+)==([a-zA-Z0-9_.+!-]+)", top)
        if standard:
            name, version = standard.groups()
        elif (top == "torch @ https://download-r2.pytorch.org/whl/cu124/"
              "torch-2.5.1%2Bcu124-cp312-cp312-linux_x86_64.whl#sha256=" + TORCH_WHEEL_SHA):
            name, version = "torch", "2.5.1+cu124"
        else:
            raise ValueError(f"unexpected requirements declaration: {top[:80]}")
        key = name_key(name)
        if key in pins:
            raise ValueError(f"duplicate lock entry: {key}")
        pins[key] = version
    return pins



def exact_wheel_lock(path, versions):
    if sha_file(path) != EXACT_WHEELS_SHA:
        raise ValueError("wrong independently verified platform wheel list")
    wheels = json.loads(path.read_text())
    if {k: v["version"] for k, v in wheels.items()} != versions:
        raise ValueError("exact wheel and semantic registry locks disagree")
    return wheels


def verify_pip_report(path, wheels):
    report = json.loads(path.read_text())
    found = set()
    for item in report["install"]:
        meta = item["metadata"]
        key = name_key(meta["name"])
        info = item["download_info"]
        expected = wheels.get(key)
        url = urlparse(info["url"])
        h = info["archive_info"]["hashes"]["sha256"]
        if (not expected or key in found or meta["version"] != expected["version"]
                or url.scheme != "https"
                or url.netloc not in ({"download-r2.pytorch.org"} if key == "torch"
                                       else {"files.pythonhosted.org"})
                or unquote(url.path.rsplit("/", 1)[-1]) != expected["wheel"]
                or h != expected["sha256"]):
            raise ValueError(f"unexpected wheel recorded by pip: {key}")
        found.add(key)
    if found != set(wheels):
        raise ValueError("pip report did not account for every pinned wheel")

def fetch_verified(url, target, sha, limit):
    digest = hashlib.sha256()
    count = 0
    with urllib.request.urlopen(url, timeout=30) as stream, target.open("xb") as dest:
        while chunk := stream.read(1024**2):
            count += len(chunk)
            if count > limit:
                raise ValueError("pinned artifact exceeded its transfer ceiling")
            digest.update(chunk)
            dest.write(chunk)
    if digest.hexdigest() != sha:
        raise ValueError(f"pinned download hash mismatch: {target.name}")
    return count


def strip_known_hook(site):
    hook = site / "distutils-precedence.pth"
    if not hook.is_file() or hook.is_symlink() or sha_file(hook) != HOOK_SHA:
        raise ValueError("unexpected setuptools startup hook")
    hook.unlink()
    for name in sorted(SKIP_WINDOWS):
        file = site / "setuptools" / name
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"missing exact vetted Windows-only setuptools launcher: {name}")
        file.unlink()


def verify_ready(raw, confirm_sha):
    if (not HEX.fullmatch(confirm_sha) or len(raw) > 65536
            or hashlib.sha256(raw).hexdigest() != confirm_sha):
        raise ValueError("no independently confirmed preparation receipt")
    ready = json.loads(raw)
    if (ready.get("lock_sha256"), ready.get("wheel_lock_sha256"), ready.get("meta_commit"), ready.get("model_revision"),
            ready.get("model_files"), ready.get("source_files")) != (
            LOCK_SHA, EXACT_WHEELS_SHA, UPSTREAM, REVISION, MODEL_HASHES, SOURCE_HASHES):
        raise ValueError("asset receipt disagrees with hard-coded public source identities")
    if not 0 < ready.get("asset_bytes", 0) <= TOTAL_ASSET_CAP:
        raise ValueError("runtime assets exceed allowed project footprint")
    if (ready.get("phase") != "prepared_unapproved_for_gpu"
            or not HEX.fullmatch(ready.get("runtime_manifest_sha256", ""))):
        raise ValueError("invalid readiness metadata")
    return ready


def check_assets(root, confirm_sha, *, rehash_overlay=True):
    ready = verify_ready((root / "ready.json").read_bytes(), confirm_sha)
    if sha_file(root / "runtime-manifest.json") != ready["runtime_manifest_sha256"]:
        raise ValueError("sealed overlay manifest digest mismatch")
    if rehash_overlay:
        verify(root / "site", root / "runtime-manifest.json", ready["runtime_manifest_sha256"])
    for folder, hashes in ((root / "meta", SOURCE_HASHES), (root / "model" / REVISION, MODEL_HASHES)):
        if folder.is_symlink() or set(x.name for x in folder.iterdir()) != set(hashes):
            raise ValueError("unexpected extra or missing runtime input")
        for name, digest in hashes.items():
            f = folder / name
            if not f.is_file() or f.is_symlink() or sha_file(f) != digest:
                raise ValueError(f"invalid staged runtime input: {name}")
    return ready


def prepare_assets(destination, lock_path, wheel_lock_path):
    assert_host("2.28")
    pins = expected_versions(lock_path)
    wheels = exact_wheel_lock(wheel_lock_path, pins)
    if destination.exists():
        raise ValueError("refusing to overwrite an existing preparation")
    env = dict(os.environ, PIP_CONFIG_FILE=os.devnull, PIP_NO_CACHE_DIR="1",
               PIP_DISABLE_PIP_VERSION_CHECK="1", PIP_NO_INPUT="1", PYTHONDONTWRITEBYTECODE="1")
    with tempfile.TemporaryDirectory(prefix="coconut-runtime-cpu-") as directory:
        stage = Path(directory) / "assets"
        stage.mkdir()
        site = stage / "site"
        report = Path(directory) / "pip-report.json"
        exact_requirements = Path(directory) / "runtime-exact.requirements"
        torch_url = ("https://download-r2.pytorch.org/whl/cu124/"
                     "torch-2.5.1%2Bcu124-cp312-cp312-linux_x86_64.whl")
        exact_requirements.write_text("".join(
            (f"torch @ {torch_url}" if name == "torch" else f"{name}=={r['version']}")
            + f" --hash=sha256:{r['sha256']}\n" for name, r in sorted(wheels.items())))
        subprocess.run([sys.executable, "-IB", "-m", "pip", "--isolated", "--disable-pip-version-check",
                        "install", "--no-cache-dir", "--no-compile", "--no-deps",
                        "--index-url", "https://pypi.org/simple", "--only-binary=:all:",
                        "--require-hashes", "--target", str(site), "--report", str(report),
                        "-r", str(exact_requirements)],
                       check=True, env=env, timeout=410)
        verify_pip_report(report, wheels)
        strip_known_hook(site)
        actual = scan(site)
        assert_host(actual["glibc_min"])
        if {k: v["version"] for k, v in actual["distributions"].items()} != pins:
            raise ValueError("installed distribution inventory does not match the approved lock")
        manifest = {"schema": SCHEMA, "target": "linux-x86_64-cp312-glibc-cu124",
                    "installed_byte_cap": MAX_BYTES, "wheel_lock_sha256": EXACT_WHEELS_SHA, **actual}
        manifest_bytes = canonical(manifest)
        (stage / "runtime-manifest.json").write_bytes(manifest_bytes)
        meta = stage / "meta"
        model = stage / "model" / REVISION
        meta.mkdir()
        model.mkdir(parents=True)
        total = actual["bytes"] + len(manifest_bytes)
        for name, h in SOURCE_HASHES.items():
            total += fetch_verified(f"https://raw.githubusercontent.com/facebookresearch/coconut/{UPSTREAM}/{name}",
                                    meta / name, h, 256 * 1024)
        for name, h in MODEL_HASHES.items():
            bound = 550_000_000 if name.endswith(".safetensors") else 2_000_000
            total += fetch_verified(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}",
                                    model / name, h, bound)
        receipt = {"lock_sha256": LOCK_SHA, "wheel_lock_sha256": EXACT_WHEELS_SHA,
                   "meta_commit": UPSTREAM, "model_revision": REVISION,
                   "source_files": SOURCE_HASHES, "model_files": MODEL_HASHES,
                   "runtime_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                   "asset_bytes": total, "phase": "prepared_unapproved_for_gpu",
                   "removed_startup_hook_sha256": HOOK_SHA}
        if total > TOTAL_ASSET_CAP:
            raise ValueError("verified assets exceed predeclared byte cap")
        # Copy into a unique, never-overwritten directory; ready.json is written last.
        shutil.copytree(stage, destination)
        raw = canonical(receipt)
        (destination / "ready.json").write_bytes(raw)
    return {"receipt_sha256": hashlib.sha256(raw).hexdigest(), **receipt}
