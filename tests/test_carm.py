"""Unit tests for the CARM reference implementation.

Run with:  python -m unittest discover -s tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from carm import CARM, CARMConfig, NeuralPredictor, standard_games  # noqa: E402
from carm.opponents import make_episodes  # noqa: E402


def small_predictor(actions, seed=1234):
    model = NeuralPredictor(actions, seed=seed)
    model.train(seed + 1, steps=40, examples=1500)
    return model


class TestGame(unittest.TestCase):
    def test_standard_games_are_symmetric(self):
        for game in standard_games().values():
            self.assertEqual(game.matrix.shape[0], game.matrix.shape[1])
            self.assertAlmostEqual(game.value, 0.0)
            np.testing.assert_allclose(game.equilibrium.sum(), 1.0)

    def test_centered_matrix_has_zero_value(self):
        game = standard_games()["RPS"]
        np.testing.assert_allclose(game.centered.sum(0), game.matrix.sum(0))


class TestCARM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = standard_games()["RPS"]
        cls.predictor = small_predictor(cls.game.observations)
        cls.config = CARMConfig(horizon=64)

    def test_prefix_floor(self):
        for condition in ("stationary", "switch", "fast4", "cycle"):
            batch = make_episodes(self.game.observations, condition, 4, seed=7)
            result = CARM(self.config, self.predictor).run(self.game, batch.actions)
            self.assertGreaterEqual(result.prefix.min(), -self.config.epsilon - 1e-9,
                                    msg=f"prefix floor violated under {condition}")

    def test_determinism(self):
        batch = make_episodes(self.game.observations, "switch", 3, seed=11)
        first = CARM(self.config, self.predictor).run(self.game, batch.actions)
        second = CARM(self.config, self.predictor).run(self.game, batch.actions)
        np.testing.assert_array_equal(first.reward, second.reward)
        np.testing.assert_array_equal(first.weights, second.weights)

    def test_gate_limits_a_risky_proposal(self):
        from carm.agent import cumulative_exposure

        game = standard_games()["MatchingPennies"]
        candidate = np.array([[1.0, 0.0]])          # pure action, worst case -1
        played, fraction, risk = cumulative_exposure(
            candidate, game, np.zeros(1), t=0, epsilon=0.05
        )
        self.assertAlmostEqual(risk[0], 1.0)
        self.assertAlmostEqual(fraction[0], 0.05)
        self.assertTrue(np.all(np.isfinite(played)))

    def test_exposures_are_bounded(self):
        batch = make_episodes(self.game.observations, "stationary", 3, seed=13)
        result = CARM(self.config, self.predictor).run(self.game, batch.actions)
        self.assertTrue(np.all(result.exposures <= 1.0 + 1e-12))
        self.assertTrue(np.all(result.exposures >= 0.0))

    def test_weights_are_distributions(self):
        batch = make_episodes(self.game.observations, "switch", 2, seed=17)
        result = CARM(self.config, self.predictor).run(self.game, batch.actions)
        np.testing.assert_allclose(result.weights.sum(-1), 1.0, rtol=0, atol=1e-12)
        self.assertTrue(np.all(result.weights >= 0))

    def test_horizon_mismatch_is_rejected(self):
        batch = make_episodes(self.game.observations, "stationary", 1, seed=19)
        with self.assertRaises(ValueError):
            CARM(CARMConfig(horizon=256), self.predictor).run(self.game, batch.actions)


class TestConfig(unittest.TestCase):
    def test_json_roundtrip(self):
        import tempfile

        config = CARMConfig(beta=0.05, epsilon=0.1)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            config.to_json(path)
            loaded = CARMConfig.from_json(path)
        self.assertEqual(loaded.as_dict(), config.as_dict())

    def test_invalid_share(self):
        with self.assertRaises(ValueError):
            CARMConfig(share=1.5)


if __name__ == "__main__":
    unittest.main()
