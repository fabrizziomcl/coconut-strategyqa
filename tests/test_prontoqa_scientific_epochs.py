from pathlib import Path
import sys
import tempfile
import unittest
from importlib.util import find_spec

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import prontoqa_epoch_journal as j
import run_prontoqa_scientific_epochs as runner
import select_prontoqa_checkpoint as selector


class ExecutorFixture:
    def __init__(self):
        self.gold={f"v{i}":"True" for i in range(200)}
        self.trained=[]
        self.loaded=[]
        self.validated=[]
        self.abort=False
    def load(self,path,epoch,orderhash):
        self.loaded.append(epoch)
        if path.read_bytes()!=f"fixture-epoch-{epoch}".encode():
            raise ValueError("unexpected checkpoint bytes during simulated restore")
    def train(self,stage,path):
        self.trained.append(stage.epoch)
        path.write_bytes(f"fixture-epoch-{stage.epoch}".encode())
        return selector.digest(str(stage.epoch).encode())
    def develop(self,stage):
        self.validated.append(stage.epoch)
        if self.abort:
            raise RuntimeError("interrupt before dev commit")
        correct=200 if stage.epoch in (10,11) else 100
        return [{"id":k,"answer":"True" if i<correct else "False","expected":"True","exact":i<correct}
                for i,k in enumerate(self.gold)]


class ScientificEpochs(unittest.TestCase):
    def init(self,root):
        pin=selector.write_once(root/"protocol.json",runner.protocol("a"*64))
        exe=ExecutorFixture()
        return pin,exe

    def test_resume_pending_dev_skips_epoch_training_then_selects_earliest(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pin,a=self.init(root)
            one=j.Journal(root,pin,a.gold).recover()
            a.abort=True
            with self.assertRaisesRegex(RuntimeError,"interrupt"):
                list(runner.train_loop(one,1,a))
            self.assertEqual(a.trained,[0])
            self.assertFalse(one.receipt(0).exists())
            b=ExecutorFixture()
            two=j.Journal(root,pin,b.gold).recover()
            completed=list(runner.train_loop(two,50,b,prune=True))
            self.assertEqual(b.trained,list(range(1,50)))
            self.assertEqual(b.loaded,[0])
            self.assertEqual(len(completed),50)
            self.assertEqual(two.best["epoch"],10)
            self.assertEqual([x.name for x in sorted(two.checkpoints.glob("*.pt"))],
                             ["epoch-010.pt","epoch-049.pt"])
            from unittest.mock import patch
            stub={"splits":{"validation":{"sha256":"1"*64},"test":{"sha256":"2"*64}}}
            with patch.object(selector,"verify_preflight_data",
                              return_value=(stub,{"validation":[{"id":key,"answer":val}
                                                               for key,val in b.gold.items()]})):
                result=selector.pick(root,root,pin)
            self.assertEqual(result["selected"]["epoch"],10)
            self.assertEqual(result["test_examples_opened"],0)
            empty=j.Journal(root,pin,b.gold).recover()
            self.assertEqual(empty.next_epoch,50)
            self.assertEqual(list(runner.train_loop(empty,50,b)),[])

    def test_lone_checkpoint_or_hash_tamper_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            pin,exe=self.init(root)
            trail=j.Journal(root,pin,exe.gold).recover()
            trail.ckpt(0).write_bytes(b"uncommitted")
            with self.assertRaisesRegex(ValueError,"uncommitted"):
                list(runner.train_loop(trail,1,exe))
            trail.ckpt(0).unlink()
            list(runner.train_loop(trail,1,exe))
            trail.ckpt(0).write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"digest changed"):
                j.Journal(root,pin,exe.gold).recover()

    def test_four_rank_batches_have_seed_zero_interleave_and_tail(self):
        ids=[str(i) for i in range(9000)]
        groups=runner.order_batches(ids)
        expected=torch.randperm(9000,generator=torch.Generator().manual_seed(0)).tolist()
        for r in range(4):
            self.assertEqual([int(item) for group in groups for item in group[r]],expected[r::4])
        self.assertEqual([len(block) for block in groups[-1]],[10]*4)

    @unittest.skipUnless(find_spec("datasets") and find_spec("numpy"), "pinned datasets stack absent")
    def test_numpy_restores_dataset_shuffle_between_epochs(self):
        import numpy as np
        ids=[str(i) for i in range(9000)]
        np.random.seed(0)
        first=runner.epoch_batches(ids)
        snapshot=np.random.get_state()
        second=runner.epoch_batches(ids)
        np.random.set_state(snapshot)
        self.assertEqual(second,runner.epoch_batches(ids))
        self.assertNotEqual(first,second)
