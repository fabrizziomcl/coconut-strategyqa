#!/usr/bin/env python3
"""Private one-shot 800-example ProntoQA test evaluator.

Planning verifies the frozen selection and measure; only a new local durable
claim may open test.json. This file has no provider entrypoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gpt2_l4_preflight_worker import MANIFEST_SHA, MODEL, REVISION, UPSTREAM, GENERATOR
from select_prontoqa_checkpoint import SCHEMA, EPOCH_SCHEMA, SCORE, check_pin, read_json
from select_prontoqa_checkpoint import verified_plan, write_once
from prontoqa_epoch_journal import hash_file
from stage_l4_runtime_assets import SOURCE_HASHES, check_assets
from train_prontoqa_scientific import curriculum
from prepare_prontoqa import normalize_answer, question_key

TEST_SIZE=800
RAW_STAGE=8
EVAL_EPOCH=40
MAX_TOKENS=128
AUTH="approved-single-heldout-evaluation"
SCHEMA_TEST="prontoqa-heldout-single-evaluation-v1"


def precheck(run, selection_sha, protocol_sha, data_dir):
    """Check exact selection/checkpoint lineage; never choose a different epoch."""
    check_pin(selection_sha,"external selection")
    plan=verified_plan(run,protocol_sha)
    frozen,observed=read_json(run/"selection.json",2*1024**2)
    if (observed,frozen.get("schema"),frozen.get("status"),frozen.get("protocol_sha256"),
        frozen.get("epoch_count"),frozen.get("test_examples_opened"))!=(
            selection_sha,SCHEMA,"selection_locked_before_test",protocol_sha,50,0):
        raise ValueError("invalid frozen selection provenance")
    ranked=frozen.get("validated_epoch_receipts")
    if not isinstance(ranked,list) or len(ranked)!=50:
        raise ValueError("frozen selection lacks the 50-epoch journal commitment")
    selected=frozen["selected"]
    epoch=selected["epoch"]
    if type(epoch) is not int or not 0<=epoch<50:
        raise ValueError("bad selected training epoch")
    if {k:v for k,v in selected.items() if k!="checkpoint"}!=ranked[epoch]:
        raise ValueError("selected record differs from index")
    if selected["checkpoint"]!=f"checkpoints/epoch-{epoch:03}.pt":
        raise ValueError("invalid selected checkpoint path")
    prev=protocol_sha
    for n,r in enumerate(ranked):
        receipt,hash0=read_json(run/"epochs"/f"epoch-{n:03}.json",4*1024**2)
        stage=curriculum()[n]
        if (r["epoch"],r["receipt_sha256"],r["checkpoint_sha256"],r["validation_exact"],
            receipt.get("epoch"),receipt.get("protocol_sha256"),receipt.get("prior_receipt_sha256"),
            receipt.get("schema"),receipt.get("test_read"),receipt.get("scheduled_stage"),
            receipt.get("latent_tokens"))!=(
                n,hash0,receipt["checkpoint_sha256"],receipt["validation_exact"],
                n,protocol_sha,prev,EPOCH_SCHEMA,False,stage.scheduled_stage,stage.latent_tokens):
            raise ValueError("changed scientific journal or inconsistent frozen index")
        prev=hash0
    model_file=run/selected["checkpoint"]
    if hash_file(model_file)!=selected["checkpoint_sha256"]:
        raise ValueError("frozen selected checkpoint does not match bytes")
    manifest, actual=read_json(data_dir/"manifest.json",128*1024)
    test=manifest["splits"]["test"]
    if (actual,manifest.get("schema_version"),manifest.get("upstream_coconut_commit"),
        manifest.get("upstream_generator_commit"),test["selected_rows"],test["sha256"])!=(
            MANIFEST_SHA,1,UPSTREAM,GENERATOR,TEST_SIZE,frozen["test_split_commitment_sha256"]):
        raise ValueError("test split manifest is not the independently frozen digest")
    check_pin(test["sha256"],"test split")
    eval_stage=curriculum()[EVAL_EPOCH]
    if (eval_stage.scheduled_stage,eval_stage.latent_tokens,eval_stage.skipped_steps)!=(RAW_STAGE,6,None):
        raise ValueError("upstream only-eval must be raw stage 8, cap six")
    return {"plan":plan,"selected":selected,"model_file":model_file,"test_digest":test["sha256"],
            "prior_epoch_sha256":prev,"selection_sha256":selection_sha,
            "protocol_sha256":protocol_sha,"eval_stage":eval_stage}


def read_heldout(file,digest):
    rows,observed=read_json(file,32*1024**2)
    if observed!=digest or not isinstance(rows,list) or len(rows)!=TEST_SIZE:
        raise ValueError("held-out test digest or cardinality mismatch")
    seen=set()
    for row in rows:
        q=question_key(row["question"])
        rid="prontoqa-"+hashlib.sha256(q.encode()).hexdigest()
        if (not q or row["id"]!=rid or rid in seen or normalize_answer(row["answer"]) is None
                or not isinstance(row["steps"],list) or len(row["steps"])!=6):
            raise ValueError("invalid or repeated held-out test ID")
        seen.add(rid)
    return rows


def execute(run,data_dir,pre,scorer_factory):
    claim={"schema":SCHEMA_TEST,"status":"started_no_retry",
           "selection_sha256":pre["selection_sha256"],"protocol_sha256":pre["protocol_sha256"],
           "checkpoint_sha256":pre["selected"]["checkpoint_sha256"],
           "selected_training_epoch":pre["selected"]["epoch"],"test_sha256":pre["test_digest"],
           "raw_eval_stage":RAW_STAGE,"latent_tokens":6,"max_new_tokens":MAX_TOKENS,
           "metric":SCORE}
    # Fail before touching test rows if a claim or orphan result already exists.
    claim_path=run/"test-once.claim.json"
    ok_path=run/"test-once.result.json"
    fail_path=run/"test-once.failed.json"
    if any(p.exists() or p.is_symlink() for p in (claim_path,ok_path,fail_path)):
        raise ValueError("held-out evaluation already claimed; no retry or reselection")
    claim_sha=write_once(claim_path,claim)
    completed=0
    try:
        scorer=scorer_factory(pre)
        rows=read_heldout(data_dir/"test.json",pre["test_digest"])
        scored=[]
        for row in rows:
            pred=scorer(row,pre["eval_stage"])
            answer=pred["answer"]
            tokens=pred["new_token_ids"]
            if (pred["id"]!=row["id"] or not isinstance(answer,str)
                or not isinstance(tokens,list) or not 0<len(tokens)<=MAX_TOKENS
                or any(type(t) is not int or not 0<=t<50260 for t in tokens)):
                raise ValueError("invalid held-out inference output")
            gold=row["answer"].replace(",","").strip()
            scored.append({"id":row["id"],"answer":answer,"expected":gold,"exact":answer==gold,
                           "new_token_ids":tokens})
            completed+=1
        if completed!=TEST_SIZE:
            raise RuntimeError("partial held-out run")
        result={**claim,"status":"complete","claim_sha256":claim_sha,"n":completed,
                "answer_exact":sum(r["exact"] for r in scored),
                "mean_new_tokens":sum(len(r["new_token_ids"]) for r in scored)/completed,
                "predictions":scored}
        result_sha=write_once(ok_path,result)
        return {"status":"complete","receipt_sha256":result_sha,"claim_sha256":claim_sha,
                "n":completed,"answer_exact":result["answer_exact"]}
    except BaseException as error:
        write_once(fail_path,{**claim,"status":"failed_no_retry","claim_sha256":claim_sha,
                             "completed_without_publishing_predictions":completed,
                             "error_type":type(error).__name__})
        raise


def native_scorer(pre,assets,receipt,device):
    if pre["plan"].get("runtime_receipt_sha256")!=receipt:
        raise ValueError("model runtime differs from frozen protocol")
    check_assets(assets,receipt)
    sys.path[:0]=[str(assets/"site"),str(HERE.parent/"src")]
    import torch
    from coconut_small.gpt2_backend import generated_result, load_backend
    if (torch.__version__!="2.5.1+cu124" or torch.version.cuda!="12.4"
        or (device=="cuda" and (torch.cuda.device_count()!=1 or "L4" not in torch.cuda.get_device_name(0)))):
        raise ValueError("invalid pinned model runtime/device")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(0)
    path=pre["model_file"]
    if hash_file(path)!=pre["selected"]["checkpoint_sha256"]:
        raise ValueError("selected checkpoint changed after precheck")
    state=torch.load(path,map_location="cpu",weights_only=True)
    if (state.get("kind"),state.get("plan"),state.get("epoch"))!=(
        "scientific_epoch_end_model_and_rng",pre["plan"],pre["selected"]["epoch"]):
        raise ValueError("checkpoint is not from this frozen scientific runner")
    model,tokenizer,markers,_,_=load_backend(assets/"meta",UPSTREAM,MODEL,REVISION,
        verified_source_hashes=SOURCE_HASHES,verified_snapshot=assets/"model"/REVISION)
    model.load_state_dict(state["model"],strict=True)
    del state
    model.to(device)
    return lambda row,stage:generated_result(model,tokenizer,markers,row,stage,
                                            max_new_tokens=MAX_TOKENS,device=device)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("check","evaluate"))
    cli.add_argument("--run-dir",type=Path,required=True)
    cli.add_argument("--data-dir",type=Path,required=True)
    cli.add_argument("--selection-sha",required=True)
    cli.add_argument("--protocol-sha",required=True)
    cli.add_argument("--assets",type=Path)
    cli.add_argument("--receipt-sha")
    cli.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    cli.add_argument("--authorization",default="")
    a=cli.parse_args()
    try:
        if a.mode=="evaluate" and (a.authorization!=AUTH or not a.assets or not a.receipt_sha
            or os.environ.get("HF_HUB_OFFLINE")!="1"
            or (a.device=="cuda" and os.environ.get("CUBLAS_WORKSPACE_CONFIG")!=":4096:8")):
            raise ValueError("separately authorized and pinned offline evaluation is required")
        pre=precheck(a.run_dir,a.selection_sha,a.protocol_sha,a.data_dir)
        if a.mode=="check":
            print(json.dumps({"status":"selection_verified_test_unopened",
                              "epoch":pre["selected"]["epoch"],"eval_stage":RAW_STAGE}))
            return
        report=execute(a.run_dir,a.data_dir,pre,
                       lambda check:native_scorer(check,a.assets,a.receipt_sha,a.device))
        print(json.dumps(report))
    except (ValueError,OSError,KeyError,TypeError) as err:
        cli.error(str(err))


if __name__=="__main__":
    main()
