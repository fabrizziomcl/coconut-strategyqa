#!/usr/bin/env python3
"""Local scientific controller for native GPT-2 single-device emulation.

Training requires an explicitly approved environment. This is not an FSDP runner.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gpt2_l4_preflight_worker import atomic_torch, cpu_tree, verify_preflight_data
from prontoqa_epoch_journal import Journal
from select_prontoqa_checkpoint import MANIFEST_SHA, MODEL, REVISION, SCORE, SCHEMA, UPSTREAM, WEIGHT_SHA
from select_prontoqa_checkpoint import check_pin, write_once
from stage_l4_runtime_assets import SOURCE_HASHES, check_assets
from train_prontoqa_scientific import RECIPE, curriculum
from verify_l4_runtime_overlay import canonical

EXECUTION="single_device_declared_departure"
ORDER="disclosed_single_device_emulation_with_pinned_epoch_permutations"
LOCAL_CONSENT="approved-scientific-single-device-execution"


def protocol(runtime_receipt):
    return {"schema":SCHEMA,"upstream_commit":UPSTREAM,"model_repo":MODEL,"model_revision":REVISION,
            "initial_model_sha256":WEIGHT_SHA,"initialization":"pinned_base_gpt2_no_checkpoint",
            "data_manifest_sha256":MANIFEST_SHA,"epochs":50,"train_rows":9000,"dev_rows":200,
            "test_rows":800,"optimizer_updates_per_epoch":71,"optimizer_reset":"every_epoch",
            "metric":SCORE,"checkpoint_selection":"maximize_dev_exact_then_earliest",
            "seed":0,"training_order":ORDER,"execution_class":EXECUTION,
            "resume":"last_completed_epoch_or_recover_posttrain_pending_dev",
            "microbatch":8,"runtime_receipt_sha256":check_pin(runtime_receipt,"runtime"),
            "tf32":False,"dtype":"float32",
            "program_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def order_batches(ordered_ids, *, world_size=4, rank_batch=32):
    """Rebuild the actual 4 fixed-seed DistributedSampler rank views."""
    import torch
    from torch.utils.data.distributed import DistributedSampler
    if len(ordered_ids)!=9000 or len(set(ordered_ids))!=9000:
        raise ValueError("distributed batch plan requires 9000 disjoint training IDs")
    ranks=[tuple(ordered_ids[i] for i in DistributedSampler(
        ordered_ids,num_replicas=world_size,rank=rank,shuffle=True,seed=0,drop_last=False))
           for rank in range(world_size)]
    batches=[tuple(rank[i:i+rank_batch] for rank in ranks)
             for i in range(0,len(ranks[0]),rank_batch)]
    if len(batches)!=71 or tuple(map(len,batches[-1]))!=(10,10,10,10):
        raise ValueError("invalid optimizer batches or tail per rank")
    if set(v for group in batches for block in group for v in block)!=set(ordered_ids):
        raise ValueError("rank order failed coverage")
    return batches


def epoch_batches(ids):
    from datasets import Dataset
    # Intentionally no explicit generator or seed: mirrors upstream .shuffle().
    # The CUDA/host checkpoint restores NumPy immediately before constructing it.
    after_shuffle=Dataset.from_dict({"id":list(ids)}).shuffle()["id"]
    return order_batches(after_shuffle)


def train_loop(journal, last, executor, *, prune=False):
    """Only this orchestration layer handles crash/skip and immutable dev receipts."""
    if not journal.next_epoch<=last<=50:
        raise ValueError("invalid launch end epoch")
    resident=None
    for n in range(journal.next_epoch,last):
        stage=curriculum()[n]
        pending=journal.checkpoint_ready()
        if pending:
            executor.load(journal.ckpt(n),n,pending["sample_order_sha256"])
        else:
            if journal.latest and resident!=n-1:
                prior=journal.latest
                executor.load(journal.ckpt(n-1),n-1,prior["sample_order_sha256"])
            ordersha=executor.train(stage,journal.ckpt(n))
            pending=journal.mark_posttrain(ordersha)
        resident=n
        genome=executor.develop(stage)
        # Development model stays loaded; the journal rechecks committed bytes.
        complete=journal.complete_dev(genome)
        if prune:
            journal.release_obsolete_local_checkpoints()
        yield complete


@contextmanager
def single_writer(root):
    import fcntl  # Linux only; remotely use independently verified compare-and-set.
    lock=root/".scientific-writer"
    if lock.is_symlink():
        raise ValueError("scientific writer lock may not be a link")
    with lock.open("a+b") as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as err:
            raise ValueError("scientific folder already has a writer") from err
        yield


class CudaExecutor:
    def __init__(self, plan, receipt, assets, rows, deadline):
        self.plan,self.deadline=plan,deadline
        if plan!=protocol(receipt):
            raise ValueError("sealed protocol differs from this executor or runtime receipt")
        check_assets(assets,receipt)
        sys.path[:0]=[str(assets/"site"),str(HERE.parent/"src")]
        import numpy as np
        import torch
        from coconut_small.gpt2_backend import load_backend

        self.torch=torch
        if (torch.__version__!="2.5.1+cu124" or torch.version.cuda!="12.4"
                or torch.cuda.device_count()!=1 or "L4" not in torch.cuda.get_device_name(0)):
            raise ValueError("this variant requires pinned FP32 on one L4")
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        random.seed(0)
        np.random.seed(0)
        self.model,self.tokenizer,self.markers,self.collate,_=load_backend(
            assets/"meta",UPSTREAM,MODEL,REVISION,
            verified_snapshot=assets/"model"/REVISION,verified_source_hashes=SOURCE_HASHES)
        self.model.cuda()
        self.rows={r["id"]:r for r in rows["train"]}
        self.dev=rows["validation"]
        self.optimizer=None

    def timecheck(self):
        if time.monotonic()>=self.deadline:
            raise TimeoutError("scientific local deadline reached; no automatic retry")

    def load(self, path, epoch, ordersha):
        from coconut_small.checkpoint import _restore_rng
        blob=self.torch.load(path,map_location="cpu",weights_only=True)
        if (blob.get("kind"),blob.get("plan"),blob.get("epoch"),blob.get("sample_order_sha256"))!=(
                "scientific_epoch_end_model_and_rng",self.plan,epoch,ordersha):
            raise ValueError("wrong or engineering checkpoint")
        self.model.load_state_dict(blob["model"],strict=True)
        _restore_rng(blob["rng"],{})
        self.torch.cuda.set_rng_state(blob["cuda_rng"])
        # Raw incumbent optimizer state is retained for evidence, but the next
        # epoch intentionally always constructs a fresh AdamW as upstream.

    def train(self, stage, ckpt):
        from coconut_small.checkpoint import _rng_state
        from coconut_small.gpt2_backend import project
        torch=self.torch
        self.timecheck()
        optimizer=torch.optim.AdamW(self.model.parameters(),lr=RECIPE["learning_rate"],
                                     weight_decay=RECIPE["weight_decay"],foreach=False)
        batches=epoch_batches(self.rows)
        ordersha=hashlib.sha256(canonical(batches)).hexdigest()
        self.model.train()
        for ranks in batches:
            optimizer.zero_grad(set_to_none=True)
            for rank in ranks:
                micro=[self.collate([project(self.rows[k],self.tokenizer,self.markers,stage,
                                            training=True) for k in rank[i:i+8]])
                       for i in range(0,len(rank),8)]
                counts=[int((x["labels"][:,1:]!=-100).sum()) for x in micro]
                if not all(counts):
                    raise ValueError("empty supervised microbatch")
                for count,batch in zip(counts,micro):
                    self.timecheck()
                    kwargs={k:v.cuda() for k,v in batch.items() if k!="idx" and v is not None}
                    loss=self.model(**kwargs).loss
                    if not torch.isfinite(loss):
                        raise ValueError("non-finite scientific training loss")
                    (loss*(count/(4*sum(counts)))).backward()
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.timecheck()
        if ckpt.exists() or not optimizer.state:
            raise ValueError("checkpoint path exists or optimizer state missing")
        atomic_torch(ckpt,{"kind":"scientific_epoch_end_model_and_rng","epoch":stage.epoch,
                           "sample_order_sha256":ordersha,"plan":self.plan,
                           "model":cpu_tree(self.model.state_dict()),
                           "optimizer":cpu_tree(optimizer.state_dict()),
                           "rng":_rng_state({}),"cuda_rng":torch.cuda.get_rng_state()})
        return ordersha

    def develop(self, stage):
        from coconut_small.gpt2_backend import generated_result
        from coconut_small.checkpoint import _rng_state,_restore_rng
        # Preserve checkpoint RNG across pure validation, including upon retry.
        state=_rng_state({})
        cuda=self.torch.cuda.get_rng_state()
        try:
            outputs=[]
            for row in self.dev:
                self.timecheck()
                outputs.append(generated_result(self.model,self.tokenizer,self.markers,row,stage,
                                                max_new_tokens=128,device="cuda"))
            return outputs
        finally:
            _restore_rng(state,{})
            self.torch.cuda.set_rng_state(cuda)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("freeze","train"))
    cli.add_argument("--run-dir",type=Path,required=True)
    cli.add_argument("--data-dir",type=Path,required=True)
    cli.add_argument("--receipt-sha",required=True)
    cli.add_argument("--protocol-sha")
    cli.add_argument("--assets",type=Path)
    cli.add_argument("--last-epoch-exclusive",type=int)
    cli.add_argument("--seconds",type=int)
    cli.add_argument("--authorization",default="")
    cli.add_argument("--retain-best-and-latest",action="store_true")
    a=cli.parse_args()
    try:
        if a.mode=="train" and (a.authorization!=LOCAL_CONSENT or not a.protocol_sha
             or not a.assets or not a.last_epoch_exclusive or not a.seconds or a.seconds<=0):
            raise ValueError("scientific execution requires independent approval, full pins and limits")
        _,rows=verify_preflight_data(lambda f:(a.data_dir/f).read_bytes(),MANIFEST_SHA)
        if a.mode=="freeze":
            a.run_dir.mkdir(parents=True,exist_ok=False)
            print(write_once(a.run_dir/"protocol.json",protocol(a.receipt_sha)))
            return
        if os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8" or os.environ.get("HF_HUB_OFFLINE")!="1":
            raise ValueError("explicit deterministic CUBLAS and HF offline environment required")
        with single_writer(a.run_dir):
            gold={r["id"]:r["answer"].replace(",","").strip() for r in rows["validation"]}
            journal=Journal(a.run_dir,a.protocol_sha,gold).recover()
            if journal.next_epoch==a.last_epoch_exclusive:
                print(json.dumps({"already_complete":journal.next_epoch}))
                return
            executor=CudaExecutor(journal.plan,a.receipt_sha,a.assets,rows,time.monotonic()+a.seconds)
            for receipt in train_loop(journal,a.last_epoch_exclusive,executor,
                                      prune=a.retain_best_and_latest):
                print(json.dumps({"completed_epoch":receipt["epoch"],
                                  "dev_exact":receipt["validation_exact"]}),flush=True)
    except (ValueError,OSError,KeyError,TypeError) as err:
        cli.error(str(err))


if __name__=="__main__":
    main()
