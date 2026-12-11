#!/usr/bin/env python3
"""Offline manifest/ABI check for a private runtime-only L4 Python overlay."""
from __future__ import annotations

import argparse
from email.parser import BytesParser
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import stat
import sys
import sysconfig

SCHEMA = "coconut-linux-cp312-cu124-runtime-v1"
MAX_BYTES = 7 * 1024**3
MIN_GLIBC = (2, 28)
REQUIRED = {"torch": "2.5.1+cu124", "transformers": "4.46.2", "datasets": "3.1.0",
            "numpy": "2.1.3", "huggingface-hub": "0.26.2", "safetensors": "0.8.0",
            "tokenizers": "0.20.3", "pyyaml": "6.0.2", "tqdm": "4.67.0"}
HEX = re.compile(r"[a-f0-9]{64}\Z")
GLIBC = re.compile(rb"GLIBC_(2)\.([0-9]{1,3})(?![0-9.])")
FORBIDDEN_ENDINGS = (".pth", ".pyc", ".pyo", ".dll", ".dylib", ".pyd", ".exe")


def name_key(value):
    return re.sub(r"[-_.]+", "-", value).lower()


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
            + "\n").encode("utf-8")


def compatible_tags(tags):
    """Supported CPython wheel tag subset; return the minimum listed glibc floor."""
    possible = []
    legacy = {"manylinux1_x86_64": (2, 5), "manylinux2010_x86_64": (2, 12),
              "manylinux2014_x86_64": (2, 17), "linux_x86_64": MIN_GLIBC}
    for tag in tags:
        try:
            interpreters, abis, platforms = tag.split("-")
        except ValueError:
            raise ValueError(f"invalid wheel tag: {tag}")
        for interpreter in interpreters.split("."):
            for abi in abis.split("."):
                valid = (interpreter in {"py3", "py312", "cp312"} and abi == "none")
                valid |= interpreter == "cp312" and abi == "cp312"
                m = re.fullmatch(r"cp3([0-9]{1,2})", interpreter)
                valid |= bool(abi == "abi3" and m and 2 <= int(m[1]) <= 12)
                if not valid:
                    continue
                for status in platforms.split("."):
                    if status == "any" and abi == "none":
                        possible.append(MIN_GLIBC)
                    elif status in legacy:
                        possible.append(legacy[status])
                    elif (g := re.fullmatch(r"manylinux_2_([0-9]+)_x86_64", status)):
                        possible.append((2, int(g[1])))
    if not possible:
        raise ValueError(f"no compatible Linux x86_64 / CPython 3.12 tag: {tags}")
    return min(possible)


def read_identity(file, info):
    hash_engine = hashlib.sha256()
    maximum = MIN_GLIBC
    native = False
    seen = 0
    overlap = b""
    with file.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            if seen == 0:
                if chunk.startswith(b"\x7fELF"):
                    native = True
                    if len(chunk) < 20 or chunk[4:7] != b"\x02\x01\x01" or chunk[18:20] != b"\x3e\x00":
                        raise ValueError(f"unexpected native arch: {file.name}")
                elif re.search(r"\.so(?:\.\d+)*\Z", file.name):
                    raise ValueError(f"non-ELF shared object: {file.name}")
                elif chunk[:2] == b"MZ" and file.suffix in {".bin", ".so"}:
                    raise ValueError(f"unexpected executable: {file.name}")
            hash_engine.update(chunk)
            if native:
                # Conservative string scan, not a full dynamic linker/CUDA test.
                for match in GLIBC.finditer(overlap + chunk):
                    if match.end() < len(overlap + chunk) or len(chunk) < 1024 * 1024:
                        maximum = max(maximum, (int(match[1]), int(match[2])))
                overlap = chunk[-40:]
            seen += len(chunk)
        if native:
            for match in GLIBC.finditer(overlap):
                maximum = max(maximum, (int(match[1]), int(match[2])))
        after = os.fstat(stream.fileno())
    if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (
            info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns) or seen != info.st_size:
        raise ValueError(f"overlay file changed during verification: {file.name}")
    return hash_engine.hexdigest(), maximum, native


def scan(site, *, cap=MAX_BYTES, required=REQUIRED):
    if not stat.S_ISDIR(site.lstat().st_mode):
        raise ValueError("site overlay must be a real directory")
    inventory, distributions = {}, {}
    total, min_libc, native_files = 0, MIN_GLIBC, 0
    for folder, children, files in os.walk(site, followlinks=False):
        current = Path(folder)
        for child in sorted(children):
            if not stat.S_ISDIR((current / child).lstat().st_mode) or child == "__pycache__":
                raise ValueError(f"forbidden directory or alias: {child}")
        for filename in sorted(files):
            file = current / filename
            rel = file.relative_to(site).as_posix()
            info = file.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or
                    filename.endswith(FORBIDDEN_ENDINGS) or filename in {"sitecustomize.py", "usercustomize.py"}):
                raise ValueError(f"forbidden overlay file: {rel}")
            total += info.st_size
            if total > cap:
                raise ValueError("installed overlay exceeds byte cap")
            hashed, floor, native = read_identity(file, info)
            min_libc = max(min_libc, floor)
            native_files += native
            inventory[rel] = {"sha256": hashed, "bytes": info.st_size}
    for dist in sorted(site.glob("*.dist-info")):
        for filename in ("METADATA", "WHEEL"):
            if (dist / filename).relative_to(site).as_posix() not in inventory:
                raise ValueError(f"missing distribution metadata: {dist.name}/{filename}")
        meta = BytesParser().parsebytes((dist / "METADATA").read_bytes())
        wheel = BytesParser().parsebytes((dist / "WHEEL").read_bytes())
        tags = wheel.get_all("Tag", [])
        min_libc = max(min_libc, compatible_tags(tags))
        package, version = meta["Name"], meta["Version"]
        if not package or not version or name_key(package) in distributions:
            raise ValueError(f"invalid or duplicate installed distribution: {dist.name}")
        distributions[name_key(package)] = {"version": version, "wheel_tags": sorted(tags)}
    for package, expected in required.items():
        if distributions.get(package, {}).get("version") != expected:
            raise ValueError(f"missing required pinned distribution: {package}=={expected}")
    return {"files": inventory, "distributions": distributions, "bytes": total,
            "glibc_min": ".".join(map(str, min_libc)), "native_files": native_files}


def make_manifest(site, wheel_lock, lock_sha256):
    raw = wheel_lock.read_bytes()
    if not HEX.fullmatch(lock_sha256) or hashlib.sha256(raw).hexdigest() != lock_sha256:
        raise ValueError("wheel lock digest mismatch")
    lock = json.loads(raw)
    if not isinstance(lock, dict) or not lock:
        raise ValueError("wheel lock must map canonical package names to entries")
    for package, entry in lock.items():
        if (package != name_key(package) or not isinstance(entry, dict)
                or set(entry) != {"version", "wheel", "sha256"}
                or not isinstance(entry["wheel"], str)
                or not re.fullmatch(r"[a-zA-Z0-9_.+-]+\.whl", entry["wheel"])
                or not HEX.fullmatch(entry["sha256"])):
            raise ValueError(f"invalid wheel-lock entry for {package}")
    collected = scan(site)
    observed = {k: v["version"] for k, v in collected["distributions"].items()}
    if observed != {k: v["version"] for k, v in lock.items()}:
        raise ValueError("wheel lock and installed package/version inventory differ")
    return {"schema": SCHEMA, "target": "linux-x86_64-cp312-glibc-cu124",
            "installed_byte_cap": MAX_BYTES, "wheel_lock_sha256": lock_sha256,
            **collected}


def assert_host(min_libc):
    if (sys.platform != "linux" or platform.machine() not in {"x86_64", "AMD64"}
            or sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12)
            or not str(sysconfig.get_config_var("SOABI")).startswith("cpython-312-")):
        raise ValueError("requires Linux x86_64 CPython 3.12 release ABI")
    name, actual = platform.libc_ver()
    if (name != "glibc" or not re.fullmatch(r"2\.\d+", actual) or
            tuple(map(int, actual.split("."))) < tuple(map(int, min_libc.split(".")))):
        raise ValueError(f"requires glibc >= {min_libc}; reported {name} {actual}")


def verify(site, manifest_path, expected):
    if not HEX.fullmatch(expected) or manifest_path.stat().st_size > 16 * 1024**2:
        raise ValueError("invalid manifest pin or manifest too large")
    raw = manifest_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("unapproved runtime manifest digest")
    approved = json.loads(raw)
    if (approved.get("schema"), approved.get("target"), approved.get("installed_byte_cap")) != (
            SCHEMA, "linux-x86_64-cp312-glibc-cu124", MAX_BYTES):
        raise ValueError("invalid manifested runtime target or cap")
    observed = scan(site)
    if {k: approved.get(k) for k in observed} != observed:
        raise ValueError("runtime overlay bytes, content or ABI markers changed")
    assert_host(observed["glibc_min"])
    return {"manifest_sha256": expected, "bytes": observed["bytes"],
            "native_files": observed["native_files"], "glibc_min": observed["glibc_min"],
            "status": "content_and_static_abi_verified_not_cuda_driver_verified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    seal = modes.add_parser("seal")
    seal.add_argument("--site", type=Path, required=True)
    seal.add_argument("--wheel-lock", type=Path, required=True)
    seal.add_argument("--wheel-lock-sha", required=True)
    seal.add_argument("--manifest", type=Path, required=True)
    check = modes.add_parser("verify")
    check.add_argument("--site", type=Path, required=True)
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--manifest-sha", required=True)
    options = parser.parse_args()
    try:
        if options.mode == "seal":
            data = make_manifest(options.site, options.wheel_lock, options.wheel_lock_sha)
            raw = canonical(data)
            with options.manifest.open("xb") as f:
                f.write(raw)
            print(hashlib.sha256(raw).hexdigest())
        else:
            print(json.dumps(verify(options.site, options.manifest, options.manifest_sha)))
    except (ValueError, OSError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
