from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import select_prontoqa_checkpoint as select


class ScientificSelection(unittest.TestCase):
    def fixture(self, root):
        run_dir=root/"run"
        (run_dir/"epochs").mkdir(parents=True)
        (run_dir/"checkpoints").mkdir()
        protocol={"schema":select.SCHEMA,"upstream_commit":select.UPSTREAM,
                  "model_repo":select.MODEL,"model_revision":select.REVISION,
                  "initial_model_sha256":select.WEIGHT_SHA,
                  "initialization":"pinned_base_gpt2_no_checkpoint",
                  "data_manifest_sha256":select.MANIFEST_SHA,
                  "epochs":50,"train_rows":9000,"dev_rows":200,"test_rows":800,
                  "optimizer_updates_per_epoch":71,"optimizer_reset":"every_epoch",
                  "metric":select.SCORE,"checkpoint_selection":"maximize_dev_exact_then_earliest",
                  "seed":0,"training_order":"upstream_datasets_shuffle_then_distributed_sampler",
                  "execution_class":"upstream_four_rank_fsdp"}
        proto_raw=select.canonical(protocol)
        (run_dir/"protocol.json").write_bytes(proto_raw)
        pin=prev=select.digest(proto_raw)
        examples=[{"id":f"v{i}","answer":"True"} for i in range(200)]
        for e in select.curriculum():
            raw=f"test-only-checkpoint-epoch-{e.epoch}".encode()
            path=run_dir/"checkpoints"/f"epoch-{e.epoch:03}.pt"
            path.write_bytes(raw)
            n=200 if e.epoch in (10,11) else 150
            receipt={"schema":select.EPOCH_SCHEMA,"protocol_sha256":pin,
                     "prior_receipt_sha256":prev,"epoch":e.epoch,"scheduled_stage":e.scheduled_stage,
                     "latent_tokens":e.latent_tokens,"train_rows":9000,"optimizer_updates":71,
                     "tail_rows":40,"initial_model_sha256":select.WEIGHT_SHA,"test_read":False,
                     "checkpoint_sha256":select.digest(raw),"sample_order_sha256":"5"*64,
                     "validation_exact":n,
                     "validation":[{"id":r["id"],"expected":"True","exact":i<n,
                                    "answer":"True" if i<n else "False"}
                                   for i,r in enumerate(examples)]}
            payload=select.canonical(receipt)
            (run_dir/"epochs"/f"epoch-{e.epoch:03}.json").write_bytes(payload)
            prev=select.digest(payload)
        isolated={"splits":{"validation":{"sha256":"1"*64},"test":{"sha256":"2"*64}}}
        return run_dir,pin,(isolated,{"validation":examples})

    def test_earliest_tie_choice_and_immutability(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            root,pin,verified=self.fixture(p)
            with patch.object(select,"verify_preflight_data",return_value=verified):
                result=select.pick(root,p,pin)
            self.assertEqual(result["selected"]["epoch"],10)
            self.assertEqual(result["selected"]["checkpoint"],"checkpoints/epoch-010.pt")
            self.assertEqual(result["selected"]["validation_exact"],200)
            self.assertEqual(result["epoch_count"],50)
            self.assertEqual(result["test_examples_opened"],0)
            path=root/"selection.json"
            sha=select.write_once(path,result)
            self.assertEqual(sha,select.digest(path.read_bytes()))
            with self.assertRaises(FileExistsError):
                select.write_once(path,{"changed":True})
            self.assertEqual(sha,select.digest(path.read_bytes()))

    def test_checkpoint_tamper_missing_epoch_and_bad_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            root,pin,verified=self.fixture(p)
            with self.assertRaisesRegex(ValueError,"protocol digest"):
                select.verified_plan(root,"0"*64)
            (root/"checkpoints/epoch-010.pt").write_bytes(b"tampered")
            with patch.object(select,"verify_preflight_data",return_value=verified):
                with self.assertRaisesRegex(ValueError,"checkpoint bytes"):
                    select.pick(root,p,pin)
                path=root/"epochs/epoch-049.json"
                path.unlink()
                with self.assertRaisesRegex(ValueError,"missing"):
                    select.pick(root,p,pin)

    def test_cannot_promote_ordered_engineering_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root,_,_=self.fixture(Path(tmp))
            import json
            p=root/"protocol.json"
            protocol=json.loads(p.read_bytes())
            protocol["initialization"]="ordered_engineering_checkpoint"
            raw=select.canonical(protocol)
            p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,"engineering resumes forbidden"):
                select.verified_plan(root,select.digest(raw))
