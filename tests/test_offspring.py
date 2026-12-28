import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class TestOffspring(unittest.TestCase):
    def test_frozen_repeatable_and_rotating(self):
        from gpu import cp, Network
        from tools.offspring import FAMILIES, variant
        parents = [Network(64, i, 4).frozen() for i in range(3)]
        base, history = parents[0], parents[1:]
        originals = [x.copy() for w in parents for x in w]
        for family in FAMILIES:
            with self.subTest(family=family):
                a = variant(base, history, family, 5)
                b = variant(base, history, family, 5)
                c = variant(base, history, family, 5, generation=1)
                self.assertTrue(all(cp.array_equal(u, v) for u, v in zip(a, b)))
                self.assertTrue(all(x.dtype == cp.float16 and cp.isfinite(x).all() for x in a))
                self.assertTrue(any(not cp.array_equal(u, v) for u, v in zip(a, base)))
                self.assertTrue(any(not cp.array_equal(u, v) for u, v in zip(a, c)))
        for x, y in zip(originals, [x for w in parents for x in w]):
            self.assertTrue(cp.array_equal(x, y))

    def test_constant_blocks_and_width_mismatch(self):
        from gpu import cp, Network
        from tools.offspring import quantized, variant
        x = cp.full((32, 16), -.5, 'e')
        for bits in (1, 2):
            self.assertTrue(cp.array_equal(x, quantized(x, bits)))
        with self.assertRaises(ValueError):
            variant(Network(64, 1, 4).frozen(), [Network(128, 1, 4).frozen()], 'blend', 0)

    def test_screen_balances_sides_on_identical_policies(self):
        from gpu import Network
        from tools.offspring import screen
        model = Network(64, 19, 4).frozen()
        [(name, score)] = screen(model, [('base', model)], 89, 16)
        self.assertEqual(name, 'base')
        self.assertEqual(score.shape, (2, 16))
        self.assertTrue((score == 50).all())
