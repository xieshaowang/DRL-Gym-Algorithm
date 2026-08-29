import subprocess
import sys
import unittest

from cug_rl.marl_catalog import ALGORITHMS, get_algorithm, list_algorithms


class CatalogTests(unittest.TestCase):
    def test_keys_and_embedded_keys_agree(self):
        self.assertGreaterEqual(len(ALGORITHMS), 20)
        self.assertEqual(set(ALGORITHMS), {item.key for item in ALGORITHMS.values()})

    def test_lookup_is_case_insensitive(self):
        self.assertEqual(get_algorithm(" QMIX ").key, "qmix")

    def test_combined_filters(self):
        results = list_algorithms(training="ctde", action_space="continuous", on_policy=True)
        self.assertIn("mappo", {item.key for item in results})
        self.assertTrue(all(item.on_policy for item in results))

    def test_unknown_key_has_helpful_error(self):
        with self.assertRaisesRegex(KeyError, "Unknown algorithm"):
            get_algorithm("not-real")

    def test_cli(self):
        result = subprocess.run(
            [sys.executable, "-m", "cug_rl.marl_catalog", "show", "vdn"],
            check=True, capture_output=True, text=True,
        )
        self.assertIn("Value-Decomposition Networks", result.stdout)


if __name__ == "__main__":
    unittest.main()
