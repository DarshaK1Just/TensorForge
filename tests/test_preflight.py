import unittest
from tools.preflight import kv_bytes


class KVEstimateTests(unittest.TestCase):
    def test_readme_example(self):
        self.assertEqual(kv_bytes(32, 8, 128, 4096, 2), 512 * 2**20)

    def test_block_rounding(self):
        self.assertEqual(kv_bytes(1, 1, 4, 17, 2, 16), 512)

    def test_empty_context(self):
        self.assertEqual(kv_bytes(1, 1, 4, 0, 2, 16), 0)

    def test_invalid_inputs(self):
        for args in [(0, 1, 4, 1, 2), (1, 0, 4, 1, 2), (1, 1, 0, 1, 2),
                     (1, 1, 4, -1, 2), (1, 1, 4, 1, 0), (1, 1, 4, 1, 2, 0)]:
            with self.subTest(args=args):
                with self.assertRaises(ValueError):
                    kv_bytes(*args)


if __name__ == '__main__':
    unittest.main()
