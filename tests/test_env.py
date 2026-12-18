"""Lightweight tests for the Snake environment; run: python -m unittest discover -s tests."""
import unittest

from src.env import KEEP, SnakeEnv


class SnakeEnvTests(unittest.TestCase):
    def test_manhattan_distance(self):
        self.assertEqual(SnakeEnv._manhattan((1, 2), (4, 6)), 7)

    def test_observation_shapes(self):
        self.assertEqual(SnakeEnv(seed=1, feature_set="basic").reset().shape, (11,))
        self.assertEqual(SnakeEnv(seed=1, feature_set="rich").reset().shape, (15,))

    def test_step_returns_valid_result(self):
        env = SnakeEnv(seed=3)
        result = env.step(KEEP)
        self.assertEqual(result.obs.shape, (11,))
        self.assertIsInstance(result.reward, float)
        self.assertFalse(result.done)


if __name__ == "__main__":
    unittest.main()
