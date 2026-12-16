"""Qwen3 shared-warmup three-arm engineering calibration."""
import argparse,json,time
from pathlib import Path
import torch, transformers
import run_smollm2_prontoqa_screen as shared
from freeze_smollm2_prontoqa_subset import balanced, freeze, digest
from probe_coconut_qwen3_pretrained_cpu import MARKERS, REPO, REV, forward

def _read_count(path):
    try:
        return int(Path(path).read_text().strip())
    except (ValueError, OSError):
        return None


def _rss():
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) * 1024
    except (ValueError, OSError, IndexError):
        pass
    return None


def stage_trace(started, stage):
    # Flush each boundary so even a hard subprocess timeout leaves evidence.
    torch.cuda.synchronize()
    print(json.dumps({'event':'qwen_stage', 'stage':stage,
                      'elapsed_s':time.monotonic()-started,
                      'rss_bytes':_rss(),
                      'cgroup_current_bytes':_read_count('/sys/fs/cgroup/memory.current'),
                      'cgroup_max_bytes':_read_count('/sys/fs/cgroup/memory.max'),
                      'gpu_allocated_bytes':torch.cuda.memory_allocated(),
                      'gpu_reserved_bytes':torch.cuda.memory_reserved(),
                      'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated()}),flush=True)


def main():
    p=argparse.ArgumentParser()
    for name in ('data','snapshot','receipt'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    if a.snapshot.name != REV or a.receipt.exists() or (a.data/'test.json').exists():
        p.error('invalid input or output scope')
    if torch.cuda.device_count()!=1 or 'L4' not in torch.cuda.get_device_name(0):
        p.error('exactly one L4 required')
    train,dev,info=freeze(a.data)
    train,dev=balanced(train,8),balanced(dev,2)
    assert len(train)==16 and len(dev)==4 and not info['test_opened']
    torch.manual_seed(2026)
    tok=transformers.AutoTokenizer.from_pretrained(a.snapshot,local_files_only=True)
    model=transformers.AutoModelForCausalLM.from_pretrained(a.snapshot,local_files_only=True,
        use_safetensors=True,dtype=torch.float32)
    assert model.config.model_type=='qwen3' and model.config.vocab_size==151936
    assert all(tok.add_tokens(x)==1 for x in MARKERS)
    ids=tuple(tok.convert_tokens_to_ids(MARKERS))
    assert ids==(151669,151670,151671) and tok.eos_token_id is not None
    donor=tok.encode(':',add_special_tokens=False)
    assert len(donor)==1
    with torch.no_grad():
        for head in (model.get_input_embeddings(),model.get_output_embeddings()):
            head.weight[list(ids)] = head.weight[donor[0]].expand(3,-1)
    def bounded_forward(model,*args,**kwargs):
        logits,hidden=forward(model,*args,**kwargs)
        return (logits if model.training else logits[...,:len(tok)]),hidden
    shared.forward=bounded_forward
    started=time.monotonic()
    result=shared.paired(model,tok,train,dev,ids,'cuda',accum=8,cap=128,three_arm=True,
                         trace=lambda stage: stage_trace(started,stage))
    assert all(result[n]['train']['updates']==2 and len(result[n]['dev']['rows'])==4
               for n in ('cot','coconut','answer_only'))
    with a.receipt.open('x') as out:
        json.dump({'classification':'engineering_gpu_calibration_not_accuracy','model':REPO,
          'revision':REV,'train_rows':16,'dev_rows':4,'test_opened':False,'decode_cap':128,
          'train_ids_sha256':digest([x['id'] for x in train]),'dev_ids_sha256':digest([x['id'] for x in dev]),
          'result':result},out,indent=2)
if __name__=='__main__':
    main()

