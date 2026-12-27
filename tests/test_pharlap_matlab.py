"""Check the adapter everywhere, and the native routine when locally linked."""
from importlib.util import find_spec
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from examples.fan import Chapman
from pytrazers import EARTH_KM as R, Batch, Launch
from pytrazers.worker import LEG, XYZ, load, write_legs


def launch(deg, north=False, mode="scalar"):
    v, h = math.sin(math.radians(deg)), math.cos(math.radians(deg))
    return Launch((R, 0., 0.), (v, 0., h) if north else (v, h, 0.), mode, 1)


@unittest.skipUnless(find_spec("pytrazers_pharlap_matlab"), "install examples/pharlap-matlab")
class PharlapTests(unittest.TestCase):
    def setUp(self):
        self.solver, _ = load("entry:pharlap-matlab", None)

    def test_missing_library(self):
        with patch("pytrazers_pharlap_matlab.native.library_path",
                   return_value=Path(__file__).with_suffix(".missing")):
            with self.assertRaisesRegex(RuntimeError, "pytrazers_pharlap_matlab.build"):
                self.solver.prepare(SimpleNamespace(medium=Chapman(), geometry="section"))

    @patch("pytrazers_pharlap_matlab.Native")
    def test_fans_and_legs(self, native):
        import numpy as np

        self.solver.prepare(SimpleNamespace(medium=Chapman(), geometry="section"))
        ground = np.array([[0., 0., 0., 0., 0.], [550., 225., 640., 650., 630.],
                           [1100., 0., 1280., 1300., 1260.]])
        escape = np.array([[0., 0., 0., 0., 0.], [550., 995., 1180., 1300., 1080.],
                           [554., 1005., 1192., 1314., 1090.]])
        call = native.return_value.trace
        call.side_effect = [
            [((1, 20.), ground), ((-2, math.nan), escape)],
            [((1, 35.), ground)],
            [((1, 35.), ground)],
        ]
        shots = [launch(20), launch(35, north=True), launch(60)]
        east, north, high = self.solver.trace(Batch(shots, 10., 10., 1e-7, True))
        (grid, dh, dr), elevs, bearing, mhz, tol, step = call.call_args_list[0].args
        np.testing.assert_allclose(elevs, [20., 60.])
        self.assertEqual((bearing, mhz, tol, step, dh, dr), (90., 10., 1e-7, 10., 4., 50.))
        self.assertEqual(grid.shape, (201, 251))
        self.assertAlmostEqual(grid[0, 75], 7.936e5)
        north_grid = call.call_args_list[1].args[0]
        self.assertGreater(north_grid[0][1, 75], grid[1, 75])
        self.assertEqual([east.stop, north.stop, high.stop], ["ground", "ground", "escape"])
        self.assertEqual((east.length_km, east.group_km, east.phase_km), (1280., 1300., 1260.))
        self.assertAlmostEqual(math.hypot(*east.end), R)
        self.assertAlmostEqual(math.hypot(*east.direction), 1.)
        self.assertLess(sum(x*y for x, y in zip(east.direction, east.end)), 0.)
        self.assertAlmostEqual(east.end[2], 0.)
        self.assertAlmostEqual(north.end[1], 0.)
        self.assertIn(list(east.apex), east.path)
        self.assertAlmostEqual(math.hypot(*high.end), R+1000)
        self.assertEqual(high.group_km, 1307.)

        compact, = self.solver.trace(Batch([shots[1]], 12., 10., 1e-7, False))
        self.assertIs(call.call_args.args[0], north_grid)
        self.assertFalse(compact.path)
        self.assertEqual(compact.apex, north.apex)

    @patch("pytrazers_pharlap_matlab.Native")
    def test_missing_density(self, native):
        medium = SimpleNamespace(top_km=100., ne_batch=lambda points: [math.nan]*len(points))
        self.solver.prepare(SimpleNamespace(medium=medium, geometry="section"))
        ray, = self.solver.trace(Batch([launch(20)], 10., 10., 1e-7, False))
        self.assertEqual(ray.stop, "missing")
        native.return_value.trace.assert_not_called()

    def require_library(self):
        from pytrazers_pharlap_matlab.native import library_path

        try:
            path = library_path()
        except RuntimeError as exc:
            self.skipTest(str(exc))
        if not path.is_file():
            self.skipTest("Link PHaRLAP 4.7.4 to run the native test")

    def test_native_volume(self):
        self.require_library()
        self.solver.prepare(SimpleNamespace(medium=Chapman(), geometry="volume"))
        ray, = self.solver.trace(Batch([launch(20)], 10., 10., 1e-7, False))
        self.assertEqual(ray.stop, "ground")
        self.assertAlmostEqual(ray.end[2], -.95, delta=.1)
        self.assertFalse(ray.path)
        self.assertAlmostEqual(math.hypot(*ray.apex)-R, 225.53, delta=.1)

        solver, _ = load("entry:pharlap-matlab-3d", None)
        self.assertEqual(solver.spec.modes, ("O", "X"))
        solver.prepare(SimpleNamespace(medium=Chapman(), geometry="volume"))
        shots = [launch(20, mode="X"), launch(60, mode="O"), launch(20, mode="O")]
        x, high, o = solver.trace(Batch(shots, 10., 10., 1e-7, True))
        self.assertAlmostEqual(x.range_km, 1176.56, delta=.2)
        self.assertAlmostEqual(o.range_km, 1182.08, delta=.2)
        self.assertGreater(x.end[2], 0.)
        self.assertLess(o.end[2], -1.)
        for ray in (o, x):
            self.assertEqual(ray.stop, "ground")
            self.assertAlmostEqual(math.hypot(*ray.end), R)
            self.assertLess(sum(a*b for a, b in zip(ray.direction, ray.end)), 0.)
            self.assertLess(ray.phase_km, ray.length_km)
            self.assertGreater(ray.group_km, ray.length_km)
            self.assertIn(list(ray.apex), ray.path)
        self.assertEqual(high.stop, "escape")
        self.assertAlmostEqual(math.hypot(*high.end), R+1000)
        with patch.object(solver.medium, "ne_batch", side_effect=AssertionError("resampled")):
            other = Launch(o.end, tuple(p/R for p in o.end), "O", 2)
            legs = solver.trace(Batch([other, shots[0]], 30., 10., 1e-7, False))
            self.assertEqual([leg.stop for leg in legs], ["escape", "escape"])

    def test_longitude_wrap(self):
        self.require_library()
        import numpy as np

        class Periodic(Chapman):
            # East-west gradients repeat every 180 degrees. Two identical
            # launches cross Greenwich and the antimeridian respectively.
            def ne_batch(self, points):
                z = (np.linalg.norm(points, axis=1)-R-300)/45
                lon = np.arctan2(points[:, 1], points[:, 0])
                return 7.936e11*np.exp(.5*(1-z-np.exp(-z))) * (1+.2*np.cos(2*lon))

        self.solver.prepare(SimpleNamespace(medium=Periodic(), geometry="volume"))
        shots = []
        for lon in (-5., 175.):
            a = math.radians(lon)
            b = a + math.radians(70.)
            shots.append(Launch((R*math.cos(a), R*math.sin(a), 0.),
                                (math.cos(b), math.sin(b), 0.), "scalar", 1))
        west, east = self.solver.trace(Batch(shots, 10., 10., 1e-7, False))
        self.assertEqual((west.stop, east.stop), ("ground", "ground"))
        self.assertGreater(west.range_km, 1000.)
        self.assertAlmostEqual(west.range_km, east.range_km, delta=.01)
        self.assertAlmostEqual(west.group_km, east.group_km, delta=.01)

    def test_volume_gaps(self):
        import numpy as np
        from pytrazers_pharlap_matlab.volume import crosses_gap, sample

        # The missing corner lies west of Greenwich, across the wrap.
        def density(p):
            lon = np.rad2deg(np.arctan2(p[:, 1], p[:, 0]))
            return np.where(np.isclose(lon, -5.), np.nan, 1e11)
        ne, _, gaps = sample(SimpleNamespace(top_km=12., ne_batch=density), False)
        self.assertTrue(np.isfinite(ne).all())
        for lon, missing in [(-1., True), (1., False)]:
            a = math.radians(lon)
            point = np.array([[math.cos(a), math.sin(a), 0.]])*(R+6)
            self.assertEqual(crosses_gap(point, np.array([R+6]), 12., gaps), missing)

    @patch("pytrazers_pharlap_matlab.Native")
    def test_magnetic_sweep(self, native):
        import numpy as np

        solver, _ = load("entry:pharlap-matlab-3d", None)
        layer = SimpleNamespace(top_km=40.,
                                ne_batch=lambda p: np.full(len(p), 5e11),
                                field_batch=lambda p: np.tile([0., 0., 3e-5], (len(p), 1)))
        solver.prepare(SimpleNamespace(medium=layer, geometry="sweep"))
        r = R*1000.
        state = np.array([[r, 0., 0., 1., 0., 0., 0., 0., 0.],
                          [r+41000., 100., 10., 1., .2, .1, 42000., 41000., 40000.]])
        backend = native.return_value
        backend.trace_volume.side_effect = [[(-2, state.copy())], [(-2, state.copy())]]
        shots = [launch(45, mode="O"), launch(45, north=True, mode="X")]
        east, north = solver.trace(Batch(shots, 10., 10., 1e-7, False))
        ne, field, top = backend.load_volume.call_args.args
        self.assertEqual(ne[0, 0, 0], 5e5)
        self.assertEqual(field[0, 0, 0, 2], 3e-5)
        self.assertEqual(top, 40.)
        self.assertEqual([call.args[2] for call in backend.trace_volume.call_args_list], [1, -1])
        self.assertAlmostEqual(east.end[2], 0.)
        self.assertAlmostEqual(north.end[1], 0.)
        self.assertAlmostEqual(east.direction[2], 0.)
        self.assertAlmostEqual(north.direction[1], 0.)

    def test_native_fan(self):
        self.require_library()
        self.solver.prepare(SimpleNamespace(medium=Chapman(), geometry="section"))
        # Cross the 64-ray chunk boundary and check the Fortran field strides.
        shots = [launch(20), launch(60)] * 33
        rays = self.solver.trace(Batch(shots, 10., 10., 1e-7, True))
        self.assertEqual([ray.stop for ray in rays], ["ground", "escape"] * 33)
        write_legs(bytearray(len(shots)*(LEG.size + 1024*XYZ.size)), rays, len(shots))
        for ray in rays[::2]:
            self.assertAlmostEqual(ray.range_km, 1179.98, delta=.1)
            self.assertAlmostEqual(ray.length_km, 1287.56, delta=.1)
            self.assertAlmostEqual(ray.group_km, 1302.68, delta=.1)
            self.assertAlmostEqual(ray.phase_km, 1273.47, delta=.1)
            self.assertAlmostEqual(math.hypot(*ray.apex) - R, 225.51, delta=.1)
            self.assertIn(list(ray.apex), ray.path)
        self.assertAlmostEqual(math.hypot(*rays[-1].end), R+1000)
