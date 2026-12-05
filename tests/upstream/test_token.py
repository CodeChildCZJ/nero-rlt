from __future__ import annotations

import unittest

import torch


from nero_rlt.token_model import Pi05RLTokenConfig, Pi05RLTokenModel


class Pi05RLTokenTest(unittest.TestCase):
    def test_reconstruction_and_encoder_shapes(self) -> None:
        config = Pi05RLTokenConfig(
            input_dim=32,
            token_dim=32,
            max_tokens=12,
            encoder_layers=1,
            decoder_layers=1,
            heads=4,
            feedforward_dim=64,
        )
        model = Pi05RLTokenModel(config)
        embeddings = torch.randn(2, 12, 32)
        valid = torch.ones(2, 12, dtype=torch.bool)
        valid[1, 9:] = False
        loss, metrics = model.reconstruction_loss(embeddings, valid)
        self.assertEqual(model.encode(embeddings, valid).shape, (2, 32))
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(metrics["valid_tokens"], 21.0)
        loss.backward()
        self.assertTrue(any(parameter.grad is not None for parameter in model.parameters()))

    def test_rejects_action_shaped_or_nonfinite_inputs(self) -> None:
        config = Pi05RLTokenConfig(
            input_dim=16,
            token_dim=16,
            max_tokens=8,
            heads=4,
            feedforward_dim=32,
        )
        model = Pi05RLTokenModel(config)
        with self.assertRaisesRegex(ValueError, "embeddings must"):
            model.encode(torch.zeros(1, 10, 6), torch.ones(1, 10, dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
