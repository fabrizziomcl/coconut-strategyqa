"""Provider-neutral production bridge; imports no Modal SDK and dispatches nothing."""
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import uuid

from gpt2_l4_preflight_worker import MANIFEST_SHA, verify_preflight_data
from prontoqa_epoch_journal import Journal, hash_file
from prontoqa_segment_contract import Boundary, complete, validate_start
from run_prontoqa_scientific_epochs import train_loop
from select_prontoqa_checkpoint import check_pin, read_json, write_once
from verify_l4_runtime_overlay import canonical

FILES = frozenset(("manifest.json", "train.json", "validation.json"))
SAFE = re.compile(r"(protocol\.json|segment-[0-3]\.json|epochs/epoch-0[0-4][0-9]\.json|checkpoints/epoch-0[0-4][0-9]\.pt)\Z")
SCHEMA = "prontoqa-provider-bridge-v1"


def isolated_rows(data, scratch, output):
    data, scratch, output = (Path(x).resolve() for x in (data, scratch, output))
    for a, b in ((data, scratch), (data, output), (scratch, output)):
        if a == b or a in b.parents or b in a.parents:
            raise ValueError("train/dev, output and Linux scratch must be distinct roots")
    files = {x.name: x for x in data.iterdir()}
    if files.keys() != FILES or any(p.is_symlink() or not p.is_file() for p in files.values()):
        raise ValueError("expected exactly three regular train/dev files; no held-out file")
    return verify_preflight_data(lambda n: files[n].read_bytes(), MANIFEST_SHA)[1]


def safe_name(name):
    if not isinstance(name, str) or not SAFE.fullmatch(name):
        raise ValueError("snapshot contains a non-allowlisted path")
    return name


def copy_exact(source, target, digest):
    if source.is_symlink() or not source.is_file():
        raise ValueError("file missing or alias")
    if target.exists() or target.is_symlink():
        if hash_file(target) != digest:
            raise ValueError("content-addressed object was changed")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    p = target.parent / (".partial-" + uuid.uuid4().hex)
    try:
        with source.open("rb") as n, p.open("xb") as w:
            shutil.copyfileobj(n, w, 4*1024*1024)
            w.flush()
            os.fsync(w.fileno())
        if hash_file(p) != digest:
            raise ValueError("object checksum mismatch")
        os.replace(p, target)
    finally:
        p.unlink(missing_ok=True)


def publish(store, j, commit):
    names = {"protocol.json"}
    names.update(f"epochs/epoch-{n:03}.json" for n in range(j.next_epoch))
    names.update(f"checkpoints/epoch-{x['epoch']:03}.pt" for x in (j.best,j.latest) if x)
    names.update(f"segment-{n}.json" for n in range(4) if (j.root/f"segment-{n}.json").is_file())
    items = {}
    for name in sorted(names):
        file = j.root / safe_name(name)
        digest = hash_file(file)
        copy_exact(file,store/"objects"/digest,digest)
        items[name] = digest
    commit()  # index never precedes its objects
    raw = canonical({"schema":SCHEMA,"protocol":j.pin,"files":items})
    digest = sha256(raw).hexdigest()
    local = j.root/(".index-"+uuid.uuid4().hex)
    local.write_bytes(raw)
    try:
        copy_exact(local,store/"index"/(digest+".json"),digest)
    finally:
        local.unlink(missing_ok=True)
    commit()
    return digest


def restore(store, target, snapshot, protocol):
    check_pin(snapshot,"snapshot")
    check_pin(protocol,"protocol")
    decoded, actual = read_json(store/"index"/(snapshot+".json"),32768)
    items = decoded.get("files")
    if (actual != snapshot or decoded.get("schema") != SCHEMA or decoded.get("protocol") != protocol
            or not isinstance(items, dict) or items.get("protocol.json") != protocol):
        raise ValueError("invalid content-addressed index")
    for name, code in items.items():
        safe_name(name)
        check_pin(code,"object")
    target.mkdir(mode=0o700,parents=True,exist_ok=False)
    for name, code in sorted(items.items()):
        copy_exact(store/"objects"/code,target/name,code)


def verify_boundary(store, reader, protocol, gold, index, ticket):
    if type(index) is not int or ticket.get("segment") != index:
        raise ValueError("handoff index mismatch")
    restore(store,reader,ticket["snapshot"],protocol)
    value, digest = read_json(reader/f"segment-{index}.json",8192)
    j = Journal(reader,protocol,gold).recover()
    if (digest != ticket["boundary"] or value != complete(
            j,index,ticket["attempt"],ticket["prior_boundary"])):
        raise ValueError("handoff does not match committed bytes and scientific journal")
    return value


def run_segment(store, writer, protocol, plan, gold, index, attempt,
                prior, claim, commit, executor, record_progress=lambda _: None):
    window = Boundary.get(index)
    if not isinstance(attempt,str) or not attempt.isascii() or not attempt.isalnum():
        raise ValueError("bad attempt nonce")
    if (index == 0) != (prior is None):
        raise ValueError("exactly subsequent segments need a predecessor")
    if prior is not None:
        predecessor = verify_boundary(store,writer,protocol,gold,index-1,prior)
        boundary = prior["boundary"]
    else:
        writer.mkdir(mode=0o700,parents=True,exist_ok=False)
        if write_once(writer/"protocol.json",plan) != protocol:
            raise ValueError("scientific protocol pin mismatch")
        boundary = predecessor = None
    j = Journal(writer,protocol,gold).recover()
    validate_start(j,index,predecessor)
    if claim(index,attempt) is not True:
        raise ValueError("another worker already claimed this segment")
    for _ in train_loop(j,window.stop,executor(j.plan),prune=False):
        digest = publish(store,j,commit)
        record_progress(digest)
        j.release_obsolete_local_checkpoints()
    digest = write_once(writer/f"segment-{index}.json",complete(j,index,attempt,boundary))
    return {"segment":index,"attempt":attempt,"prior_boundary":boundary,
            "boundary":digest,"snapshot":publish(store,j,commit)}
