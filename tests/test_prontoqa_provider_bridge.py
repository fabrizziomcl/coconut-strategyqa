from hashlib import sha256
from pathlib import Path
import tempfile
import unittest

import prontoqa_provider_bridge as bridge
from run_prontoqa_scientific_epochs import protocol
from test_prontoqa_scientific_epochs import ExecutorFixture
from verify_l4_runtime_overlay import canonical


class BridgeTests(unittest.TestCase):
    def test_full_chain_and_guarded_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)
            store = p/"store"
            store.mkdir()
            plan = protocol("a"*64)
            pin = sha256(canonical(plan)).hexdigest()
            previous = None
            claims = set()
            def claim(i, nonce):
                if i in claims:
                    return False
                claims.add(i)
                return True
            for i,(a,b) in enumerate(((0,5),(5,24),(24,39),(39,50))):
                f = ExecutorFixture()
                progress = []
                previous = bridge.run_segment(
                    store,p/f"writer-{i}",pin,plan,f.gold,i,f"fixture{i}",
                    previous,claim,lambda: None,lambda _: f,progress.append)
                self.assertEqual(f.trained,list(range(a,b)))
                self.assertEqual(f.loaded,[a-1] if a else [])
                self.assertEqual(len(progress),b-a)
                observed = bridge.verify_boundary(store,p/f"reader-{i}",pin,f.gold,i,previous)
                self.assertEqual(observed["committed_epochs"],b)
                self.assertFalse(observed["test_read"])
            with self.assertRaisesRegex(ValueError,"claimed"):
                bridge.run_segment(store,p/"dup",pin,plan,f.gold,0,"dup",None,
                                   claim,lambda: self.fail("commit"),lambda _: self.fail("GPU"))
            with self.assertRaisesRegex(ValueError,"allowlisted"):
                bridge.safe_name("../test.json")
            with self.assertRaisesRegex(ValueError,"distinct roots"):
                bridge.isolated_rows(store,store,p/"out")
            with self.assertRaisesRegex(ValueError,"exactly three"):
                bridge.isolated_rows(store,p/"scratch",p/"out")
            path=store/"objects"/observed["latest_checkpoint_sha256"]
            path.write_bytes(b"tamper")
            with self.assertRaisesRegex(ValueError,"checksum"):
                bridge.verify_boundary(store,p/"tamper",pin,f.gold,3,previous)
