"""Run after installing the optional example distributions."""
import math
from types import SimpleNamespace
import unittest
from importlib.metadata import entry_points
from pytrazers import EARTH_KM as R, Batch, Launch
from pytrazers.worker import load


class Chapman:
    top_km = 900.

    @staticmethod
    def ne_batch(points):
        def ne(p):
            z = (math.hypot(*p)-R-280)/55.
            return 1.4e12*math.exp(0.5*(1-z-math.exp(-z)))*(1+0.0001*p[2])
        return [ne(p) for p in points]


class Examples(unittest.TestCase):
    def test_examples(self):
        checked = 0
        for name in ("snell", "hamiltonian"):
            if not entry_points(group="pytrazers.raytracers", name=name):
                continue
            solver, _ = load("entry:"+name, None)
            with self.subTest(name=name):
                solver.prepare(SimpleNamespace(medium=Chapman(), geometry="section"))
                launch = Launch((R, 0, 0), (.6, .8, 0), "scalar", 1)
                def trace(frequency):
                    return list(solver.trace(Batch([launch], frequency, 5, 1e-6, True)))[0]
                low, high = trace(8.), trace(40.)
                self.assertEqual(low.stop, "ground")
                self.assertAlmostEqual(math.hypot(*low.end), R, places=5)
                self.assertLess(abs(low.end[2]), 1e-5)
                self.assertGreater(low.group_km, low.phase_km)
                self.assertEqual(high.stop, "escape")
                if name == "hamiltonian":
                    solver.prepare(SimpleNamespace(medium=Chapman(), geometry="volume"))
                    spatial = trace(8.)
                    self.assertEqual(spatial.stop, "ground")
                    self.assertGreater(abs(spatial.end[2]), .1)
                checked += 1
        if not checked:
            self.skipTest("Optional examples are not installed")
