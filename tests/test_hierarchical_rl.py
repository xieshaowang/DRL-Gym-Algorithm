import unittest

from hierarchical_rl import HierarchicalQLearning, KeyDoorEnv


class KeyDoorEnvTests(unittest.TestCase):
    def test_reset_and_invalid_action(self):
        env = KeyDoorEnv(size=5)
        state, info = env.reset(seed=1)
        self.assertEqual(state, (0, 4, 0))
        self.assertFalse(info["has_key"])
        with self.assertRaises(ValueError):
            env.step(4)

    def test_seeded_agent_learns_task(self):
        env = KeyDoorEnv(size=5, max_steps=80, seed=3)
        agent = HierarchicalQLearning(env, option_horizon=25, seed=3)
        agent.train(1200)
        result = agent.evaluate(30)
        self.assertGreaterEqual(result.success_rate, 0.9)


if __name__ == "__main__":
    unittest.main()
