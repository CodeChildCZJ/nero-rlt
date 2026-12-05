"""No hardware/GPU. Durable job, scheduling, uploader and replay parity tests."""

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

from nero_rlt.replay_jobs import ReplayJobs, PriorityGate, read_json, atomic_json
from nero_rlt.replay_spool import Uploader, SPOOL, PROGRESS, pending_local, wait_for_job
from nero_rlt.replay import build_stride2_batch

METADATA = {
    "checkpoint_id": "test-no-hardware",
    "checkpoint_contract_digest": "test-sha",
    "rl_chunk_size": 20,
    "robot_spec_digest": "test-spec",
}


def fixture(mode="warmup", n=24):
    header = {"mode": mode, **METADATA}
    files, records = [], []
    for i in list(range(0, n, 2)) + [n]:
        record = {"index": i, "timestamp": 1 + i / 30, "state": [i * 0.1, 0, 0, 0, 0, 0, 0, 10]}
        kind = "terminal" if i == n else f"step_{i:05d}"
        for camera in ("fixed", "wrist"):
            rgb = np.full((480, 640, 3), i, dtype=np.uint8)
            ok, encoded = cv2.imencode(".jpg", rgb)
            assert ok
            data = encoded.tobytes()
            item = {
                "name": f"grasp_{kind}_{camera}.jpg",
                "data": data,
                "sha256": hashlib.sha256(data).hexdigest(),
            }
            record[camera] = {k: item[k] for k in ("name", "sha256")}
            files.append(item)
        records.append(record)
    manifest = {
        "mode": mode,
        "hardware_released": True,
        "phases": {
            "grasp": {
                "actions": [[i * 0.1, 0, 0, 0, 0, 0, 0, 10] for i in range(n)],
                "sources": ["autonomous"] * n,
                "records": records,
                "success": True,
            }
        },
    }
    return header, files, manifest


def encode(**kw):
    return {
        "state_feature": np.r_[kw["state"], kw["velocity"]].astype(np.float32),
        "reference": np.zeros((20, 8), dtype=np.float32),
    }


class JobsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.commits = []
        self.jobs = self.make()

    def make(self):
        def commit(value):
            self.commits.append(value)
            return {"ok": True, "count": len(value["batch"]["state"])}

        return ReplayJobs(
            self.root / "remote", METADATA, PriorityGate(), encode, commit, min_free_gib=0, start=False
        )

    def tearDown(self):
        self.jobs.close()
        self.temp.cleanup()

    def stage(self, mode="warmup", job="test_episode"):
        header, files, manifest = fixture(mode)
        self.jobs.begin(job, header)
        for i in range(0, len(files), 4):
            self.jobs.upload(job, files[i : i + 4])
        self.jobs.dispatch({"command": "replay_release", "job_id": job, "hardware_released": True})
        self.jobs.seal(job, manifest)
        return manifest

    def test_parity_idempotence_and_no_commit_before_seal(self):
        header, files, manifest = fixture()
        self.jobs.begin("job", header)
        with self.assertRaises(ValueError):
            self.jobs.seal("job", manifest)
        self.assertEqual(self.commits, [])
        for i in range(0, len(files), 4):
            self.jobs.upload("job", files[i : i + 4])
            self.jobs.upload("job", files[i : i + 4])
        self.jobs.dispatch({"command": "replay_release", "job_id": "job", "hardware_released": True})
        self.jobs.seal("job", manifest)
        self.jobs.process("job")
        self.assertEqual(self.jobs.status("job")["state"], "done")
        self.jobs.seal("job", manifest)
        self.assertEqual(len(self.commits), 1)
        value = manifest["phases"]["grasp"]
        encoded, prev = {}, None
        for record in value["records"]:
            state = np.array(record["state"], np.float32)
            velocity = (
                np.zeros(8, np.float32)
                if prev is None
                else (state - np.array(prev["state"], np.float32)) / (record["timestamp"] - prev["timestamp"])
            )
            encoded[record["index"]] = encode(state=state, velocity=velocity)
            prev = record
        expected, audit = build_stride2_batch(
            actions_absolute=np.array(value["actions"], np.float32),
            sources=value["sources"],
            encoded=encoded,
            terminal_pose=state,
            success=True,
            chunk_size=20,
        )
        for key in expected:
            np.testing.assert_array_equal(expected[key], self.commits[0]["batch"][key])
        self.assertEqual(audit, self.commits[0]["stride_audit"])

    def test_abort_and_contract_checks(self):
        header, files, manifest = fixture()
        with self.assertRaises(ValueError):
            self.jobs.begin("../escape", header)
        with self.assertRaises(ValueError):
            self.jobs.begin("job", dict(header, checkpoint_id="wrong"))
        self.jobs.begin("job", header)
        bad = copy.deepcopy(files[:1])
        bad[0]["sha256"] = "bad"
        with self.assertRaises(ValueError):
            self.jobs.upload("job", bad)
        self.jobs.abort("job")
        with self.assertRaises(ValueError):
            self.jobs.seal("job", manifest)
        self.assertEqual(self.commits, [])

    def test_online_barrier_warmup_overlap_and_crash(self):
        self.stage("warmup", "warm")
        self.jobs.assert_begin()  # Next warmup may overlap encoding.
        with self.assertRaises(RuntimeError):
            self.jobs.assert_admin_idle()
        self.jobs.process("warm")
        self.stage("online", "online")
        with self.assertRaises(RuntimeError):
            self.jobs.assert_begin()
        self.jobs.update("online", state="committing")
        replacement = self.make()
        self.assertEqual(replacement.status("online")["state"], "failed")
        with self.assertRaises(RuntimeError):
            replacement.assert_begin()
        replacement.close()

    def test_encoding_restart_uses_durable_cache(self):
        self.stage()
        self.jobs.process("test_episode")
        before = len(list((self.root / "remote/test_episode").glob("*encoded*.npz")))
        self.jobs.update("test_episode", state="encoding")
        replacement = self.make()
        replacement.encode = lambda **kw: (_ for _ in ()).throw(AssertionError("Cache should be reused"))
        replacement.process("test_episode")
        self.assertEqual(replacement.status("test_episode")["state"], "done")
        self.assertGreater(before, 0)
        self.assertEqual(len(self.commits), 1)
        replacement.close()

    def test_low_disk_rejects_begin(self):
        self.jobs.min_free = 10**18
        with self.assertRaises(RuntimeError):
            self.jobs.begin("job", fixture()[0])

    def test_online_snapshot_precedes_commit_and_retention_follows(self):
        order = []
        old_commit = self.jobs.commit

        def before(job):
            self.assertEqual(self.commits, [])
            order.append("snapshot")
            return {"job_id": job, "path": "fake"}

        def commit(request):
            order.append("commit")
            return old_commit(request)

        self.jobs.before_online_commit = before
        self.jobs.commit = commit
        self.jobs.after_online_commit = lambda: order.append("prune") or {"retained": 1}
        self.stage("online", "round1")
        self.jobs.process("round1")
        self.assertEqual(order, ["snapshot", "commit", "prune"])
        self.assertEqual(self.jobs.status("round1")["pre_update_checkpoint"]["job_id"], "round1")

    def test_snapshot_failure_prevents_training(self):
        def fail(job):
            raise OSError("disk snapshot failed")

        self.jobs.before_online_commit = fail
        self.stage("online", "round1")
        self.jobs.process("round1")
        self.assertEqual(self.jobs.status("round1")["state"], "failed")
        self.assertEqual(self.commits, [])

    def test_retention_failure_does_not_fail_committed_episode(self):
        def fail():
            raise OSError("pruning blocked")

        self.jobs.after_online_commit = fail
        self.stage("online", "round1")
        self.jobs.process("round1")
        self.assertEqual(self.jobs.status("round1")["state"], "done")
        self.assertIn("pruning blocked", self.jobs.status("round1")["checkpoint_retention_warning"])
        self.assertEqual(len(self.commits), 1)

    def test_audit_job_never_enters_replay(self):
        header, files, manifest = fixture()
        self.jobs.begin("audit_test", dict(header, audit_only=True))
        for i in range(0, len(files), 4):
            self.jobs.upload("audit_test", files[i : i + 4])
        self.jobs.dispatch({"command": "replay_release", "job_id": "audit_test", "hardware_released": True})
        self.jobs.seal("audit_test", manifest)
        self.jobs.process("audit_test")
        self.assertEqual(self.jobs.status("audit_test")["state"], "done")
        self.assertEqual(self.commits, [])

    def test_uploader_stream_seal_and_resume(self):
        directory = self.root / "local" / "job"
        images = directory / "stride2_images"
        images.mkdir(parents=True)
        header, files, manifest = fixture()
        for item in files:
            (images / item["name"]).write_bytes(item["data"])
        (images / "grasp_step_00000_fixed.writing.jpg").write_bytes(b"not-ready")
        spool = {"job_id": "job", "endpoint": "ws://127.0.0.1:18515", "header": header, "state": "collecting"}
        atomic_json(directory / SPOOL, spool)
        uploader = Uploader(directory.parent, spool["endpoint"], self.jobs.dispatch)
        progress = {}
        for _ in range(3):
            uploader.step(directory, spool, progress)
            progress = read_json(directory / PROGRESS)
        self.assertEqual(self.commits, [])
        spool.update(state="sealed", manifest=manifest)
        atomic_json(directory / SPOOL, spool)
        for _ in range(10):
            uploader.step(directory, spool, progress)
            progress = read_json(directory / PROGRESS)
            if progress["state"] == "queued":
                break
        self.assertEqual(progress["state"], "queued")
        self.jobs.process("job")
        # Restart uploader after lost acknowledgement.
        uploader = Uploader(directory.parent, spool["endpoint"], self.jobs.dispatch)
        uploader.step(directory, spool, {})
        self.assertEqual(wait_for_job(directory, timeout=1)["state"], "done")
        self.assertEqual(pending_local(directory.parent, spool["endpoint"]), [])

    def test_foreground_prioritized(self):
        gate, order = PriorityGate(), []
        with gate.use(background=True):

            def work(name, background):
                with gate.use(background=background):
                    order.append(name)

            bg = threading.Thread(target=work, args=("background", True))
            bg.start()
            fg = threading.Thread(target=work, args=("foreground", False))
            fg.start()
            time.sleep(0.03)
        fg.join()
        bg.join()
        self.assertEqual(order, ["foreground", "background"])

    def test_uploader_yields_to_live_infer_without_network_call(self):
        directory = self.root / "local"
        directory.mkdir()
        (directory / ".replay_live_infer").touch()
        calls = []
        uploader = Uploader(directory, "ws://127.0.0.1:18515", lambda value: calls.append(value))
        uploader.step(directory, {"job_id": "job"}, {})
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main()
