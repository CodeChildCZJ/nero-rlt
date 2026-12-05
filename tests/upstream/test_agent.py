import unittest

import numpy as np
import torch

from nero_rlt.agent import OnlineRLTAgent, OnlineRLTConfig
from nero_rlt.spec import NERO_SOCKET
from nero_rlt.phase_learner import logged_training_metrics


class AgentTest(unittest.TestCase):
    def test_zero_residual_learning_and_checkpoint(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(7)
        config = OnlineRLTConfig(token_dim=32, hidden_dim=32, batch_size=8, replay_capacity=32)
        agent = OnlineRLTAgent(config, device="cpu")
        states = rng.normal(size=(16, config.state_dim)).astype(np.float32)
        refs = rng.uniform(-0.7, 0.7, (16, 10, 8)).astype(np.float32)
        action, mean = agent.act(states[0], refs[0], explore=False)
        np.testing.assert_allclose(action, refs[0], atol=1e-7)
        np.testing.assert_array_equal(action, mean)
        batch = dict(
            state=states,
            next_state=states.copy(),
            action=refs.copy(),
            reference=refs,
            next_reference=refs.copy(),
            reward=np.ones(16),
            done=np.ones(16),
            intervention=np.zeros(16),
        )
        agent.replay.add_batch(batch)
        first = logged_training_metrics(agent.train_step(), 2)
        second = logged_training_metrics(agent.train_step(), 2)
        self.assertIsNone(first["actor_loss"])
        self.assertTrue(np.isfinite(second["actor_loss"]))
        restored = OnlineRLTAgent(config, device="cpu", seed=9)
        restored.load_checkpoint(agent.checkpoint())
        for key, value in agent.actor.state_dict().items():
            self.assertTrue(torch.equal(value, restored.actor.state_dict()[key]))

    def test_normalization_and_real_nonfinite_metric_rejection(self):
        value = np.array([[-100, -20, 0, 40, 100, 0, 10, 0], [50, 25, -75, 0, 80, 50, -90, 100]], np.float32)
        spec = NERO_SOCKET
        np.testing.assert_allclose(spec.denormalize_positions(spec.normalize_positions(value)), value, atol=1e-4)
        metrics = dict(
            update_step=1.0,
            critic_loss=float("nan"),
            q1_mean=0.0,
            q2_mean=0.0,
            target_q_mean=0.0,
            actor_loss=float("nan"),
            actor_q_mean=float("nan"),
            bc_loss=float("nan"),
        )
        with self.assertRaises(FloatingPointError):
            logged_training_metrics(metrics, 2)


class DirectActorTest(unittest.TestCase):
    def test_direct_mode_outputs_bounded_chunk_and_trains(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(3)
        config = OnlineRLTConfig(token_dim=32, hidden_dim=32, batch_size=8, replay_capacity=32, actor_mode="direct")
        agent = OnlineRLTAgent(config, device="cpu")
        states = rng.normal(size=(16, config.state_dim)).astype(np.float32)
        refs = rng.uniform(-0.7, 0.7, (16, 10, 8)).astype(np.float32)
        action, mean = agent.act(states[0], refs[0], explore=False)
        np.testing.assert_allclose(action, 0.0, atol=1e-7)  # zero-init output layer, tanh(0)
        agent.replay.add_batch(dict(state=states, next_state=states, action=refs, reference=refs,
                                    next_reference=refs, reward=np.ones(16), done=np.ones(16),
                                    intervention=np.zeros(16)))
        for _ in range(4):
            logged_training_metrics(agent.train_step(), 2)
        action, _ = agent.act(states[0], refs[0], explore=False)
        self.assertTrue(np.all(np.abs(action) <= 1.0) and np.abs(action).sum() > 0)
        with self.assertRaises(ValueError):
            OnlineRLTConfig(actor_mode="bogus")


if __name__ == "__main__":
    unittest.main()
