import importlib.util
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile
import hashlib
import numpy as np

from src.prepare_model import ROOT,manifest,verify_portable,TENSOR_SHAPES,read_source
from src.evaluate import summarize
from src.environment import validate_observation
from src.reference import tensor_arrays,reference_logits,probe_inputs
from src.data import NUM_EXAMPLES


class PortfolioTests(unittest.TestCase):
    def test_manifest(self):
        m=manifest()
        self.assertEqual(m["training_examples_total"],NUM_EXAMPLES)
        self.assertEqual(m["observation_shape"],[4,84,84])
        self.assertEqual(m["num_actions"],6)
        self.assertEqual(sum(math.prod(s) for s in TENSOR_SHAPES.values()),1687206)

    def test_checkpoint(self):
        m=manifest()
        self.assertTrue(verify_portable(ROOT/"models"/m["weights"],m))

    def test_integrity_rejection(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"bad.safetensors"
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                verify_portable(path,manifest())

    def test_archive(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"archive.zip"
            with ZipFile(path,"w") as z:
                z.writestr("checkpoint",b"abc")
            spec={"source_member":"checkpoint","source_bytes":3,"source_sha256":hashlib.sha256(b"abc").hexdigest()}
            self.assertEqual(read_source(path,spec),b"abc")
            spec["source_sha256"]="0"*64
            with self.assertRaises(ValueError):
                read_source(path,spec)

    def test_observation(self):
        self.assertEqual(validate_observation(np.zeros((4,84,84),dtype=np.uint8)).shape,(4,84,84))
        with self.assertRaises(ValueError):
            validate_observation(np.zeros((84,84,4),dtype=np.uint8))

    def test_metrics(self):
        rows=[{"reward":-1,"steps":5,"terminated":False,"truncated":True},
              {"reward":3,"steps":10,"terminated":True,"truncated":False}]
        self.assertEqual(summarize(rows)["mean_reward"],1)
        self.assertEqual(summarize(rows)["truncated_episodes"],1)
        self.assertEqual(summarize(rows)["positive_return_episodes"],1)

    def test_reference_probe(self):
        weights=tensor_arrays(ROOT/"models"/manifest()["weights"])
        self.assertTrue(all(np.isfinite(a).all() for a in weights.values()))
        actual=reference_logits(probe_inputs(),weights)
        expected=json.loads((ROOT/"models/probe_logits.json").read_text())
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-4)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),"PyTorch/SafeTensors required for runtime check")
    def test_pytorch_matches_reference(self):
        import torch
        from src.model import load_policy
        model=load_policy(torch.device("cpu"))
        with torch.inference_mode():
            actual=model(torch.from_numpy(probe_inputs())).numpy()
        expected=json.loads((ROOT/"models/probe_logits.json").read_text())
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-4)

if __name__=="__main__":
    unittest.main()
