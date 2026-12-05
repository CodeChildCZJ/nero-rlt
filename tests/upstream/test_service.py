from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nero_rlt.server import ResidentNeroRLT, parse_args
from nero_rlt.wire import encode_request


def make_service(root, evaluation=False):
    argv = [
        "rlt-serve",
        "--backend",
        "mock",
        "--run-root",
        str(root),
        "--prompt",
        "Move the object to the fixture.",
        "--learner-device",
        "cpu",
        "--token-device",
        "cpu",
        "--replay-capacity",
        "512",
    ]
    if evaluation:
        argv += ["--evaluation-only", "--evaluation-label", "test"]
    with patch("sys.argv", argv):
        return ResidentNeroRLT(parse_args())


class ServiceTest(unittest.TestCase):
    def test_jpeg_shadow_and_no_uninitialized_online(self):
        with tempfile.TemporaryDirectory() as root:
            service = make_service(root)
            try:
                request = dict(
                    command="infer",
                    phase="grasp",
                    collection_mode="held-shadow",
                    sequence_id=2,
                    state=np.zeros(8, np.float32),
                    velocity=np.zeros(8, np.float32),
                    fixed=np.zeros((480, 640, 3), np.uint8),
                    wrist=np.full((480, 640, 3), 120, np.uint8),
                )
                wire, _ = encode_request(request, 85, 9)
                result = service.dispatch(wire)
                self.assertEqual(result["selected_actions"].shape, (10, 8))
                self.assertEqual(result["wire_timing"]["request_id"], 9)
                self.assertEqual(result["sequence_id"], 2)
                with self.assertRaisesRegex(RuntimeError, "Activate"):
                    service.dispatch(dict(request, collection_mode="online"))
            finally:
                service.close()

    def test_eval_can_load_training_contract_and_reject_mutations(self):
        with tempfile.TemporaryDirectory() as root:
            trained = make_service(root)
            trained.close()
            before = (Path(root) / "grasp/checkpoints/latest.pt").read_bytes()
            evaluation = make_service(root, evaluation=True)
            try:
                self.assertIsNone(evaluation.jobs.thread)
                for command in ("bootstrap", "activate", "commit_phase_episode", "replay_begin"):
                    with self.assertRaises(RuntimeError):
                        evaluation.dispatch(dict(command=command, phase="grasp"))
            finally:
                evaluation.close()
            self.assertEqual(before, (Path(root) / "grasp/checkpoints/latest.pt").read_bytes())


if __name__ == "__main__":
    unittest.main()
