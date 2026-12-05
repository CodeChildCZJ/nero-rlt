from __future__ import annotations

import unittest

import numpy as np

from nero_rlt.replay import build_stride2_batch
from nero_rlt.spec import NERO_SOCKET

normalize_positions = NERO_SOCKET.normalize_positions


def encoded_for(total: int) -> dict[int, dict[str, np.ndarray]]:
    result: dict[int, dict[str, np.ndarray]] = {}
    for index in sorted(set(range(0, total, 2)) | {total}):
        result[index] = {
            "state_feature": np.full((32 + 16,), index, dtype=np.float32),
            "reference": np.full((20, 8), index / 100.0, dtype=np.float32),
        }
    return result


def moving_actions(total: int) -> np.ndarray:
    base = np.asarray([0.0, -95.0, 95.0, 70.0, 0.0, 20.0, 10.0, 40.0], dtype=np.float32)
    drift = np.arange(total, dtype=np.float32)[:, None] * np.asarray(
        [0.1, 0.05, -0.02, 0.03, 0.01, 0.02, 0.01, 0.2], dtype=np.float32
    )
    return base + drift


class Stride2BuilderTest(unittest.TestCase):
    def test_all_autonomous_success_has_terminal_suffix(self) -> None:
        actions = moving_actions(40)
        batch, audit = build_stride2_batch(
            actions_absolute=actions,
            sources=["autonomous"] * 40,
            encoded=encoded_for(40),
            terminal_pose=actions[-1],
            success=True,
            chunk_size=20,
        )
        self.assertEqual(audit["candidate_windows"], 20)
        self.assertEqual(audit["kept_windows"], 20)
        self.assertEqual(audit["terminal_windows"], 1)
        np.testing.assert_array_equal(batch["done"], [0] * 19 + [1])
        np.testing.assert_array_equal(batch["reward"], batch["done"])
        self.assertEqual(batch["action"].shape, (20, 20, 8))

    def test_mixed_source_windows_are_dropped_and_human_reference_is_executed(self) -> None:
        actions = moving_actions(40)
        batch, audit = build_stride2_batch(
            actions_absolute=actions,
            sources=["autonomous"] * 20 + ["human"] * 20,
            encoded=encoded_for(40),
            terminal_pose=actions[-1],
            success=False,
            chunk_size=20,
        )
        self.assertEqual(audit["dropped_mixed_source_starts"], list(range(2, 20, 2)))
        self.assertEqual(audit["kept_start_indices"], [0] + list(range(20, 40, 2)))
        self.assertEqual(audit["kept_windows"], 11)
        self.assertTrue(np.all(batch["intervention"][1:] == 1))
        np.testing.assert_allclose(batch["reference"][1:], batch["action"][1:])
        self.assertTrue(np.all(batch["reward"] == 0))

    def test_static_nonterminal_human_window_is_filtered(self) -> None:
        prefix = moving_actions(20)
        static = np.repeat(prefix[-1:], 20, axis=0)
        suffix = moving_actions(20) + 5.0
        actions = np.concatenate((prefix, static, suffix), axis=0)
        batch, audit = build_stride2_batch(
            actions_absolute=actions,
            sources=["autonomous"] * 20 + ["human"] * 20 + ["autonomous"] * 20,
            encoded=encoded_for(60),
            terminal_pose=actions[-1],
            success=True,
            chunk_size=20,
        )
        self.assertEqual(audit["dropped_static_starts"], [20])
        self.assertNotIn(20, audit["kept_start_indices"])
        self.assertEqual(audit["terminal_windows"], 1)

    def test_static_terminal_tail_is_dropped_and_previous_motion_gets_credit(self) -> None:
        moving = moving_actions(20)
        actions = np.concatenate((moving, np.repeat(moving[-1:], 20, axis=0)), axis=0)
        batch, audit = build_stride2_batch(
            actions_absolute=actions,
            sources=["human"] * 40,
            encoded=encoded_for(40),
            terminal_pose=actions[-1],
            success=True,
            chunk_size=20,
        )
        self.assertEqual(audit["dropped_static_starts"], list(range(20, 40, 2)))
        self.assertEqual(audit["terminal_anchor_start"], 18)
        self.assertEqual(audit["terminal_windows"], 1)
        np.testing.assert_array_equal(batch["done"], [0] * (len(batch["done"]) - 1) + [1])
        np.testing.assert_array_equal(batch["reward"], batch["done"])
        np.testing.assert_allclose(batch["next_state"][-1], encoded_for(40)[40]["state_feature"])

    def test_terminal_padding_repeats_real_terminal_pose(self) -> None:
        actions = moving_actions(7)
        terminal = actions[-1] + np.asarray([1, 1, 1, 1, 1, 1, 1, 1], dtype=np.float32)
        batch, audit = build_stride2_batch(
            actions_absolute=actions,
            sources=["autonomous"] * 7,
            encoded=encoded_for(7),
            terminal_pose=terminal,
            success=True,
            chunk_size=20,
        )
        expected = normalize_positions(terminal)
        np.testing.assert_allclose(batch["action"][0, 7:], np.repeat(expected[None, :], 13, axis=0))
        self.assertEqual(audit["terminal_windows"], 1)

    def test_missing_real_stride_observation_is_rejected(self) -> None:
        encoded = encoded_for(20)
        del encoded[8]
        with self.assertRaisesRegex(ValueError, "Missing real encoded observations"):
            build_stride2_batch(
                actions_absolute=moving_actions(20),
                sources=["autonomous"] * 20,
                encoded=encoded,
                terminal_pose=moving_actions(20)[-1],
                success=False,
                chunk_size=20,
            )

    def test_pi05_c10_contract(self) -> None:
        actions = moving_actions(25)
        encoded = encoded_for(25)
        for value in encoded.values():
            value["reference"] = value["reference"][:10]
        batch, audit = build_stride2_batch(
            actions_absolute=actions,
            sources=["autonomous"] * len(actions),
            encoded=encoded,
            terminal_pose=actions[-1],
            success=True,
            chunk_size=10,
        )
        self.assertEqual(batch["action"].shape[1:], (10, 8))
        self.assertEqual(batch["reference"].shape[1:], (10, 8))
        self.assertEqual(audit["chunk_size"], 10)


if __name__ == "__main__":
    unittest.main()
