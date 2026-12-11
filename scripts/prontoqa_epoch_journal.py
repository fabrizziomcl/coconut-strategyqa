"""Single-writer ProntoQA epoch journal; no model or provider dependencies."""
from __future__ import annotations

import hashlib
from pathlib import Path

from select_prontoqa_checkpoint import EPOCH_SCHEMA, verified_plan, read_json, check_pin, write_once
from train_prontoqa_scientific import curriculum


def hash_file(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"not a normal checkpoint: {path.name}")
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def make_epoch_record(protocol_sha, previous, stage, ordersha, weightsha, ckptsha, preds):
    return {"schema":EPOCH_SCHEMA,"protocol_sha256":protocol_sha,"prior_receipt_sha256":previous,
            "epoch":stage.epoch,"scheduled_stage":stage.scheduled_stage,"latent_tokens":stage.latent_tokens,
            "train_rows":9000,"optimizer_updates":71,"tail_rows":40,"initial_model_sha256":weightsha,
            "test_read":False,"checkpoint_sha256":ckptsha,"sample_order_sha256":ordersha,
            "validation":preds,"validation_exact":sum(x["exact"] for x in preds)}


class Journal:
    def __init__(self, root, pin, gold):
        self.root, self.pin, self.gold = root,pin,gold
        self.plan=verified_plan(root,pin)
        if len(gold)!=200:
            raise ValueError("journal requires all 200 dev gold IDs")
        self.epochs=root/"epochs"
        self.checkpoints=root/"checkpoints"
        self.epochs.mkdir(exist_ok=True)
        self.checkpoints.mkdir(exist_ok=True)
        if self.epochs.is_symlink() or self.checkpoints.is_symlink():
            raise ValueError("journal directories may not be aliases")
        self.prior=pin
        self.best=None
        self.latest=None
        self.next_epoch=0

    def ckpt(self, n):
        return self.checkpoints/f"epoch-{n:03}.pt"

    def pending(self,n):
        return self.checkpoints/f"epoch-{n:03}.posttrain.json"

    def receipt(self,n):
        return self.epochs/f"epoch-{n:03}.json"

    def check_preds(self,preds):
        if not isinstance(preds,list) or len(preds)!=len(self.gold):
            raise ValueError("all development IDs must be present")
        seen=set()
        for r in preds:
            i=r.get("id")
            if i not in self.gold or i in seen or r.get("expected")!=self.gold[i]:
                raise ValueError("unexpected, repeated or mismatched dev item")
            answer=r.get("answer")
            if not isinstance(answer,str) or type(r.get("exact")) is not bool or r["exact"]!=(answer==self.gold[i]):
                raise ValueError("invalid computed dev exact match")
            seen.add(i)

    def _remember(self, record, sha):
        stage=curriculum()[self.next_epoch]
        if (record.get("schema"),record.get("epoch"),record.get("protocol_sha256"),
            record.get("prior_receipt_sha256"),record.get("scheduled_stage"),record.get("latent_tokens"),
            record.get("initial_model_sha256"),record.get("test_read"),record.get("train_rows"),
            record.get("optimizer_updates"),record.get("tail_rows")) != (
            EPOCH_SCHEMA,stage.epoch,self.pin,self.prior,stage.scheduled_stage,stage.latent_tokens,
            self.plan["initial_model_sha256"],False,9000,71,40):
            raise ValueError("broken epoch receipt chain or protocol")
        check_pin(record.get("checkpoint_sha256"),"checkpoint")
        check_pin(record.get("sample_order_sha256"),"sample order")
        self.check_preds(record.get("validation"))
        if record.get("validation_exact")!=sum(r["exact"] for r in record["validation"]):
            raise ValueError("incorrect development score receipt")
        self.latest=record
        if self.best is None or record["validation_exact"]>self.best["validation_exact"]:
            self.best=record
        self.next_epoch+=1
        self.prior=sha

    def recover(self):
        if self.next_epoch:
            raise ValueError("new journal required for recovery")
        missing=False
        for n in range(50):
            path=self.receipt(n)
            if path.exists():
                if missing:
                    raise ValueError("noncontiguous epoch receipts")
                record,sha=read_json(path,4*1024**2)
                self._remember(record,sha)
            else:
                missing=True
        for record in (self.best,self.latest):
            if record and hash_file(self.ckpt(record["epoch"]))!=record["checkpoint_sha256"]:
                raise ValueError("resume or selected checkpoint digest changed")
        return self

    def checkpoint_ready(self):
        n=self.next_epoch
        if n>=50:
            return None
        file,marker=self.ckpt(n),self.pending(n)
        if file.exists() != marker.exists():
            raise ValueError("uncommitted checkpoint found; refuse silent overwrite or retraining")
        if not file.exists():
            return None
        body,_=read_json(marker,8192)
        if (body.get("epoch"),body.get("protocol_sha256"),body.get("prior_receipt_sha256"))!=(
                n,self.pin,self.prior) or hash_file(file)!=body.get("checkpoint_sha256"):
            raise ValueError("pending checkpoint is not bound to current epoch lineage")
        check_pin(body.get("sample_order_sha256"),"pending sample order")
        return body

    def mark_posttrain(self,ordersha):
        n=self.next_epoch
        check_pin(ordersha,"sample order")
        record={"epoch":n,"protocol_sha256":self.pin,"prior_receipt_sha256":self.prior,
                "sample_order_sha256":ordersha,"checkpoint_sha256":hash_file(self.ckpt(n))}
        write_once(self.pending(n),record)
        return record

    def complete_dev(self,preds):
        self.check_preds(preds)
        body=self.checkpoint_ready()
        if body is None:
            raise ValueError("checkpoint must be durable before committing dev")
        n=self.next_epoch
        record=make_epoch_record(self.pin,self.prior,curriculum()[n],body["sample_order_sha256"],
                                 self.plan["initial_model_sha256"],body["checkpoint_sha256"],preds)
        sha=write_once(self.receipt(n),record)
        self._remember(record,sha)
        return record

    def release_obsolete_local_checkpoints(self):
        """Optional private retention: Keep best/latest; provider durability is not asserted."""
        if not self.latest or not self.best:
            return
        keep={self.latest["epoch"],self.best["epoch"]}
        for n in range(self.next_epoch):
            if n not in keep:
                self.ckpt(n).unlink(missing_ok=True)
