import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import test_prontoqa_heldout_once as holdout
import select_prontoqa_checkpoint as select
import test_prontoqa_model_selection as fixture_utils


class HeldoutOnce(unittest.TestCase):
    def fixture(self,base):
        run,pin,verified=fixture_utils.ScientificSelection().fixture(base)
        data=base/"data"
        data.mkdir()
        examples=[]
        for n in range(800):
            q=f"Synthetic held-out question {n}?"
            rid="prontoqa-"+select.digest(holdout.question_key(q).encode())
            examples.append({"id":rid,"question":q,"answer":"True","steps":["fake"]*6})
        raw=select.canonical(examples)
        manifest={"schema_version":1,"upstream_generator_commit":holdout.GENERATOR,
                  "upstream_coconut_commit":holdout.UPSTREAM,
                  "splits":{"test":{"selected_rows":800,"sha256":select.digest(raw)}}}
        manifest_sha=select.write_once(data/"manifest.json",manifest)
        verified[0]["splits"]["test"]["sha256"]=select.digest(raw)
        with patch.object(select,"verify_preflight_data",return_value=verified):
            result=select.pick(run,data,pin)
        chosen=select.write_once(run/"selection.json",result)
        return run,data,pin,chosen,manifest_sha,raw

    def test_precheck_without_test_file_and_800_scored_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,data,pin,chosen,manifest_sha,raw=self.fixture(Path(tmp))
            self.assertFalse((data/"test.json").exists())
            with patch.object(holdout,"MANIFEST_SHA",manifest_sha):
                pre=holdout.precheck(run,chosen,pin,data)
            self.assertEqual(pre["eval_stage"].scheduled_stage,8)
            self.assertEqual(pre["eval_stage"].latent_tokens,6)
            self.assertEqual(pre["selected"]["epoch"],10)
            (data/"test.json").write_bytes(raw)
            def factory(pre):
                self.assertTrue((run/"test-once.claim.json").is_file())
                def score(row,stage):
                    self.assertEqual(stage.scheduled_stage,8)
                    return {"id":row["id"],"answer":"True","new_token_ids":[42]}
                return score
            result=holdout.execute(run,data,pre,factory)
            self.assertEqual((result["status"],result["n"],result["answer_exact"]),
                             ("complete",800,800))
            original=(run/"test-once.result.json").read_bytes()
            self.assertEqual(select.digest(original),result["receipt_sha256"])
            self.assertEqual(len(json.loads(original)["predictions"]),800)
            (data/"test.json").unlink()
            with self.assertRaisesRegex(ValueError,"already claimed"):
                holdout.execute(run,data,pre,lambda _:self.fail("scorer touched"))
            self.assertEqual((run/"test-once.result.json").read_bytes(),original)

    def test_interrupted_run_no_result_and_permanent_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,data,pin,chosen,manifest_sha,raw=self.fixture(Path(tmp))
            with patch.object(holdout,"MANIFEST_SHA",manifest_sha):
                pre=holdout.precheck(run,chosen,pin,data)
            (data/"test.json").write_bytes(raw)
            def factory(pre):
                def abort(row,stage):
                    raise KeyboardInterrupt
                return abort
            with self.assertRaises(KeyboardInterrupt):
                holdout.execute(run,data,pre,factory)
            self.assertTrue((run/"test-once.claim.json").is_file())
            self.assertFalse((run/"test-once.result.json").exists())
            failed=json.loads((run/"test-once.failed.json").read_bytes())
            self.assertEqual(failed["status"],"failed_no_retry")
            (data/"test.json").unlink()
            with self.assertRaisesRegex(ValueError,"already claimed"):
                holdout.execute(run,data,pre,lambda _:self.fail("scorer touched"))

    def test_hash_changes_fail_before_model_or_test_access(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,data,pin,chosen,manifest_sha,raw=self.fixture(Path(tmp))
            with patch.object(holdout,"MANIFEST_SHA",manifest_sha):
                with self.assertRaisesRegex(ValueError,"frozen selection"):
                    holdout.precheck(run,"0"*64,pin,data)
                (run/"checkpoints/epoch-010.pt").write_bytes(b"tampered")
                with self.assertRaisesRegex(ValueError,"match bytes"):
                    holdout.precheck(run,chosen,pin,data)
            self.assertFalse((run/"test-once.claim.json").exists())
            self.assertFalse((data/"test.json").exists())

    def test_duplicate_and_malformed_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            run,data,_,_,_,raw=self.fixture(Path(tmp))
            rows=json.loads(raw)
            rows[-1]=rows[0]
            edited=select.canonical(rows)
            file=data/"test.json"
            file.write_bytes(edited)
            with self.assertRaisesRegex(ValueError,"digest"):
                holdout.read_heldout(file,select.digest(raw))
            with self.assertRaisesRegex(ValueError,"repeated"):
                holdout.read_heldout(file,select.digest(edited))

    def test_real_cli_requires_approval_before_reading_paths(self):
        p=subprocess.run([sys.executable,"-IBS",str(ROOT/"scripts/test_prontoqa_heldout_once.py"),
                          "evaluate","--run-dir","not-present","--data-dir","not-present",
                          "--selection-sha","a"*64,"--protocol-sha","b"*64],
                          capture_output=True,text=True)
        self.assertEqual(p.returncode,2)
        self.assertIn("separately authorized and pinned",p.stderr)
