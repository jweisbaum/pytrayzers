"""Run after installing the optional example distributions."""
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from importlib.metadata import entry_points
from pytrazers import EARTH_KM as R, Batch, Launch
from pytrazers.worker import LEG, XYZ, load, write_legs


class Chapman:
    top_km = 900.

    @staticmethod
    def ne_batch(points):
        def ne(p):
            z = (math.hypot(*p)-R-280)/55.
            return 1.4e12*math.exp(0.5*(1-z-math.exp(-z)))*(1+0.0001*p[2])
        return [ne(p) for p in points]


class Examples(unittest.TestCase):
    def test_benchmark_geometries(self):
        # Both map benchmarks require volume. Fan, homing and homing ranges
        # can request either section or volume. 2.5D maps use sweep.
        root = Path(__file__).resolve().parents[1] / "examples"
        packages = {"pytrazers-" + p.parent.name for p in root.glob("*/pyproject.toml")}
        examples = [p for p in entry_points(group="pytrazers.raytracers")
                    if p.dist.name in packages]
        if not examples:
            self.skipTest("Optional examples are not installed")
        for entry in examples:
            with self.subTest(name=entry.name):
                solver, _ = load("entry:"+entry.name, None)
                self.assertEqual(set(solver.spec.geometries), {"section", "sweep", "volume"})
                if entry.dist.name == "pytrazers-pharlap-matlab":
                    from pytrazers_pharlap_matlab.native import library_path
                    try:
                        linked = library_path().is_file()
                    except RuntimeError:
                        linked = False
                    if not linked:
                        continue
                # A short vacuum path exercises the actual equations and worker
                # encoding, including compact map batches and frequency reuse.
                medium = SimpleNamespace(top_km=30., ne_batch=lambda p: [0. for _ in p],
                                         field_batch=lambda p: [(0., 0., 0.) for _ in p])
                shots = [Launch((R, 0., 0.), (.6, .8, 0.), m, 1) for m in solver.spec.modes]
                buf = bytearray(len(shots)*(LEG.size+1024*XYZ.size))
                for geometry in solver.spec.geometries:
                    solver.prepare(SimpleNamespace(medium=medium, geometry=geometry))
                    for mhz, paths in ((10., False), (11., True)):
                        legs = list(solver.trace(Batch(shots, mhz, 10., 1e-6, paths)))
                        write_legs(buf, legs, len(shots))
                        for ray in legs:
                            self.assertEqual(ray.stop, "escape", geometry)
                            self.assertAlmostEqual(math.hypot(*ray.end), R+medium.top_km, places=5)
                            self.assertEqual(bool(ray.path), paths)
                            self.assertGreater(ray.length_km, 0.)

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
                solver.prepare(SimpleNamespace(medium=Chapman(), geometry="volume"))
                spatial = trace(8.)
                self.assertEqual(spatial.stop, "ground")
                self.assertGreater(abs(spatial.end[2]), .1)
                compact, = solver.trace(Batch([launch], 40., 5., 1e-6, False))
                self.assertEqual(compact.stop, "escape")
                self.assertFalse(compact.path)
                long_ray, = solver.trace(Batch([launch], 8., .5, 1e-6, True))
                write_legs(bytearray(LEG.size+1024*XYZ.size), [long_ray], 1)
                self.assertTrue(any(list(long_ray.apex) == list(p) for p in long_ray.path))
                checked += 1
        if not checked:
            self.skipTest("Optional examples are not installed")
