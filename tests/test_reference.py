"""Exercise the toy as a local file and each installed reference example."""
import math
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from types import SimpleNamespace
import unittest

from examples.fan import Chapman
from pytrazers import EARTH_KM as R, Batch, Launch
from pytrazers.worker import LEG, XYZ, load, write_legs


def launch(mode="scalar", elevation=20):
    el = math.radians(elevation)
    return Launch((R, 0., 0.), (math.sin(el), math.cos(el), 0.), mode, 1)


def run(solver, medium, geometry, shots, paths=True, mhz=10.):
    solver.prepare(SimpleNamespace(medium=medium, geometry=geometry))
    return list(solver.trace(Batch(shots, mhz, 10., 1e-7, paths)))


class ToyTests(unittest.TestCase):
    def test_spherical_reflection(self):
        path = Path(__file__).resolve().parents[1]/"examples/toy/pytrazers_toy.py"
        solver, _ = load(str(path), "Solver")
        shots = [launch(), launch(elevation=90)]
        for paths in (True, False):
            ray, vertical = run(solver, Chapman(), "section", shots, paths)
            self.assertEqual(ray.stop, "ground")
            self.assertAlmostEqual(math.hypot(*ray.apex), R+250)
            self.assertAlmostEqual(math.hypot(*ray.end), R)
            self.assertAlmostEqual(math.hypot(*ray.direction), 1.)
            self.assertEqual(ray.path, [ray.apex] if paths else [])
            self.assertAlmostEqual(ray.length_km, math.dist(shots[0].start, ray.apex)
                                   + math.dist(ray.apex, ray.end))
            self.assertAlmostEqual(vertical.length_km, 500.)
            self.assertAlmostEqual(vertical.direction[0], -1.)
        low = SimpleNamespace(top_km=90.)
        ray, = run(solver, low, "volume", shots[1:])
        self.assertEqual(ray.stop, "escape")
        self.assertAlmostEqual(ray.length_km, 90.)


# Generated with trayzerses_raytracers fd5260a, Engine::survey on the Chapman
# medium in examples/fan.py. Geo(0, 0), bearing 90°, elevation 20°, 10 MHz,
# one hop, step 2 km, tolerance 1e-9. Section K, volume for all O/X pairs.
# Columns: surface range, apex altitude, length, group, phase and ECEF end z (km).
REFERENCE = {
    "pharlap-like": [
        (1180.006075, 225.530510, 1287.591357, 1302.708355, 1273.495548, 0.),
    ],
    "pharlap-like-3d": [
        (1182.093755, 225.925557, 1289.931849, 1304.988996, 1275.707593, -2.055893),
        (1176.510194, 224.939973, 1283.724567, 1299.100878, 1269.827095, .134838),
    ],
    "pyrayhf": [
        (1185.378466, 226.316983, 1293.424499, 1308.351960, 1279.075127, -.857617),
        (1173.413818, 224.564551, 1280.430215, 1295.931606, 1266.653376, -1.025707),
    ],
    "au-ray": [
        (1182.093815, 225.925557, 1289.931905, 1304.989039, 1275.707639, -2.055898),
        (1176.510259, 224.939973, 1283.724628, 1299.100925, 1269.827145, .134832),
    ],
    "ionort": [
        (1182.041292, 225.917649, 1289.874632, 1304.928932, 1275.653038, -2.055468),
        (1176.459375, 224.932274, 1283.669140, 1299.042631, 1269.774197, .134860),
    ],
    "ionotrace": [
        (1182.041292, 225.917649, 1289.874632, 1304.928934, 1275.653041, -2.055468),
        (1176.459375, 224.932274, 1283.669140, 1299.042634, 1269.774199, .134860),
    ],
}


def installed_examples():
    for name in REFERENCE:
        try:
            yield name, distribution("pytrazers-" + name.removesuffix("-3d"))
        except PackageNotFoundError:
            continue


INSTALLED = dict(installed_examples())


@unittest.skipUnless(INSTALLED, "install a reference example")
class ReferenceTests(unittest.TestCase):
    def test_entry_points(self):
        for name, package in INSTALLED.items():
            with self.subTest(name=name):
                entries = package.entry_points.select(group="pytrazers.raytracers")
                self.assertIn(name, entries.names)
                solver, _ = load("entry:"+name, None)
                self.assertEqual(solver.spec.id, "org.pytrazers." + name)

    @unittest.skipUnless("pharlap-like" in INSTALLED, "install examples/pharlap-like")
    def test_pharlap_like_other_geometries(self):
        scalar, _ = load("entry:pharlap-like", None)
        ray, = run(scalar, Chapman(), "volume", [launch()])
        self.assertEqual(ray.stop, "ground")
        self.assertLess(ray.end[2], -.5)
        magnetic, _ = load("entry:pharlap-like-3d", None)
        for geometry in ("section", "sweep"):
            a, b = run(magnetic, Chapman(), geometry, [launch("O"), launch("X")])
            self.assertGreater(a.range_km, b.range_km)
            for ray in (a, b):
                self.assertEqual(ray.stop, "ground")
                self.assertAlmostEqual(ray.end[2], 0.)
                self.assertAlmostEqual(ray.direction[2], 0.)

    def test_rust_fixtures(self):
        for name in INSTALLED:
            with self.subTest(name=name):
                solver, _ = load("entry:"+name, None)
                modes = ("scalar",) if name == "pharlap-like" else ("O", "X")
                self.assertEqual(solver.spec.modes, modes)
                geometry = "section" if name == "pharlap-like" else "volume"
                self.assertIn(geometry, solver.spec.geometries)
                shots = [launch(mode) for mode in modes]
                legs = run(solver, Chapman(), geometry, shots)
                buf = bytearray(len(shots) * (LEG.size + XYZ.size*1024))
                write_legs(buf, legs, len(shots))
                for ray, values in zip(legs, REFERENCE[name], strict=True):
                    self.assertEqual(ray.stop, "ground")
                    self.assertAlmostEqual(math.hypot(*ray.end), R)
                    self.assertAlmostEqual(math.hypot(*ray.direction), 1.)
                    self.assertLess(sum(a*b for a, b in zip(ray.end, ray.direction)), 0.)
                    self.assertIn(list(ray.apex), ray.path)
                    self.assertIsNone(ray.absorption_db)
                    actual = (ray.range_km, math.hypot(*ray.apex)-R, ray.length_km,
                              ray.group_km, ray.phase_km, ray.end[2])
                    for value, target in zip(actual, values):
                        self.assertAlmostEqual(value, target, delta=.001, msg=name)

    def test_mixed_batch(self):
        class Layer(Chapman):
            top_km = 40.

            def ne_batch(self, points):
                # The first ray encounters a gap after launch.
                return [math.nan if p[1] > 5 else 1e14 if p[0] < 0 else 0.
                        for p in points]

        for name in INSTALLED:
            with self.subTest(name=name):
                solver, _ = load("entry:"+name, None)
                mode = solver.spec.modes[0]
                shots = [launch(mode), launch(mode, 90), Launch((-R, 0, 0), (-1, 0, 0), mode, 1)]
                geometry = solver.spec.geometries[-1]
                legs = run(solver, Layer(), geometry, shots, False)
                self.assertEqual([ray.stop for ray in legs], ["missing", "escape", "unsupported"])
                self.assertFalse(any(ray.path for ray in legs))
                self.assertAlmostEqual(math.hypot(*legs[1].apex), R+40)
                self.assertAlmostEqual(legs[1].group_km, 40.)
                self.assertEqual(list(solver.trace(Batch([], 10., 2., 1e-6, False))), [])

    def test_uniform_plasma_without_magnetic_field(self):
        class Uniform:
            top_km = 35.

            def ne_batch(self, points):
                return [4.464e11]*len(points)

            def field_batch(self, points):
                return [(0., 0., 0.)]*len(points)

        for name in INSTALLED:
            with self.subTest(name=name):
                solver, _ = load("entry:"+name, None)
                shots = [Launch((R+1, 0., 0.), (1., 0., 0.), mode, 1)
                         for mode in solver.spec.modes]
                legs = run(solver, Uniform(), solver.spec.geometries[0], shots, False)
                for ray in legs:
                    self.assertEqual(ray.stop, "escape")
                    self.assertAlmostEqual(ray.length_km, 34.)
                    # n ≈ .8. In this limit the group index is exactly 1/n.
                    self.assertAlmostEqual(ray.phase_km, 34*.8, delta=.01)
                    self.assertAlmostEqual(ray.group_km * ray.phase_km, 34**2, places=6)
                    self.assertEqual(ray.group_km, legs[0].group_km)

    @unittest.skipUnless("pharlap-like" in INSTALLED, "install examples/pharlap-like")
    def test_unequal_planes_in_one_sweep(self):
        # Rotate the launch plane so that its normal lies on the x axis.
        class Radial(Chapman):
            def ne_batch(self, points):
                return super().ne_batch((math.hypot(*p), 0, 0) for p in points)

        solver, _ = load("entry:pharlap-like", None)
        shot = launch()
        rotated = Launch((0., R, 0.), (0., *shot.direction[:2]), "scalar", 2)
        a, b, vertical = run(solver, Radial(), "sweep",
                             [shot, rotated, launch(elevation=90)], False, 6.)
        self.assertEqual([a.stop, b.stop, vertical.stop], ["ground"]*3)
        self.assertAlmostEqual(a.range_km, b.range_km, places=5)
        self.assertAlmostEqual(b.end[0], 0.)
        self.assertAlmostEqual(vertical.range_km, 0.)
        self.assertAlmostEqual(vertical.length_km, 2*(math.hypot(*vertical.apex)-R))
