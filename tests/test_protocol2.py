"""Real worker, interpolation and optional compiled solver regression checks."""
from dataclasses import replace
from importlib.util import find_spec
import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from examples.fan import Chapman, map_result
from examples.toy.pytrazers_toy import Solver as Mirror
from pytrazers import Batch, EARTH_KM as R, Leg, read_trz, reflected, trace_hops, write_trz
from pytrazers.check import launch, synthetic_grid, worker
from pytrazers.grids import Grid
from pytrazers.worker import Medium, _paths, load


class Paths(unittest.TestCase):
    def setUp(self):
        self.batch = Batch([launch(20, 30, "O"), launch(20, 30, "X")],
                           10., 5., 1e-6, True, max_hops=3)

    def test_survivors_keep_mode_order_and_absolute_hop(self):
        mirror = Mirror()
        mirror.prepare(SimpleNamespace(medium=Chapman()))
        calls = []

        def trace(batch):
            calls.append([(s.mode, s.hop) for s in batch.launches])
            for shot, leg in zip(batch.launches, mirror.trace(batch)):
                yield replace(leg, stop="escape") if shot.mode == "O" else leg

        first, second = trace_hops(trace, self.batch)
        self.assertEqual([len(first), len(second)], [1, 3])
        self.assertEqual(calls, [[("O", 1), ("X", 1)], [("X", 2)], [("X", 3)]])
        self.assertAlmostEqual(second[0].length_km, second[-1].length_km, places=7)
        bounce = reflected(self.batch.launches[1], second[0])
        self.assertGreater(sum(x*y for x, y in zip(bounce.start, bounce.direction)), 0)
        self.assertEqual(len(trace_hops(trace, replace(self.batch, launches=[bounce]))[0]), 2)

    def test_malformed_trajectories(self):
        shot = self.batch.launches[0]
        end = Leg("escape", shot.start, shot.direction)
        for path in ([], [end, end], [replace(end, stop="ground")]*4):
            with self.assertRaisesRegex(ValueError, "trace_paths"):
                _paths(SimpleNamespace(trace_paths=lambda b: [path, path]), self.batch, False)

    def test_snell_batches_later_launch_profiles(self):
        from examples.snell.pytrazers_snell import Solver

        class Counter(Chapman):
            requests = 0

            def ne_batch(self, points):
                self.requests += 1
                return super().ne_batch(points)

        medium = Counter()
        solver = Solver()
        solver.prepare(SimpleNamespace(medium=medium, geometry="sweep"))
        shots = [launch(az, 20, "scalar") for az in range(0, 360, 15)]
        groups = solver.trace_paths(replace(self.batch, launches=shots, paths=False))
        self.assertTrue(all(len(group) == 3 for group in groups))
        self.assertEqual(medium.requests, 3)

    def test_protocol_fallback_and_real_multi_records(self):
        source = str(Path(__file__).resolve().parents[1]/"examples/toy/pytrazers_toy.py")
        for version, hops in [(1, 1), (2, 3)]:
            args = SimpleNamespace(source=source, protocol=version, hops=hops,
                                   factory="Solver", timeout=30., verbose=False)
            with worker(args) as host:
                host.register()
                host.prepare("volume")
                for paths in (False, True):
                    host.trace([launch(0, 35, "scalar")], 10., paths)
                    self.assertEqual(len(host.paths[0]), hops)
                    self.assertTrue(all(bool(leg.path) == paths for leg in host.paths[0]))
                self.assertEqual(host.calls, 2)

    def test_map_preserves_each_bounce(self):
        solver = Mirror()
        medium = Chapman()
        solver.prepare(SimpleNamespace(medium=medium))
        result = map_result(solver, "sweep", 10., medium, 3)
        with tempfile.TemporaryDirectory() as directory:
            saved = read_trz(write_trz(Path(directory)/"fan.trz", result))
        legs = saved["Map"][0]["paths"][0]["legs"]
        self.assertEqual(len(legs), 72*3)
        for i, leg in enumerate(legs):
            self.assertEqual(leg["parent"], i-1 if i % 3 else None)
            self.assertEqual(leg["metrics"]["hop"], 1+i % 3)
            self.assertEqual(leg["count"], len(leg["ionosphere"]["ne_m3"]))


class SharedFields(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)

    def medium(self, geometry):
        meta = {name: synthetic_grid(self.directory, name, geometry) for name in ("ne", "field")}
        with patch("pytrazers.grids.open", lambda name, mode: (self.directory/name).open(mode)):
            return Medium(bytearray(1024), 600., meta)

    def test_nodes_boundaries_field_units_and_readonly(self):
        for geometry in ("section", "volume"):
            m = self.medium(geometry)
            for grid in m.grids.values():
                with self.assertRaises(TypeError):
                    grid.buffers[0][0] = 1.
            positions = [(R+300, 0., 0.), (-R-300, 0., 0.), (0., R+300, 0.)]
            if geometry == "volume":
                positions.append((0., 0., R+300))
            for p in positions:
                self.assertAlmostEqual(m.ne(p)/Chapman().ne_batch([p])[0], 1., places=10)
                self.assertLess(math.dist(m.field(p), Chapman().field_batch([p])[0]), 1e-14)
            self.assertEqual(m.ne((R+625, 0., 0.)), m.ne((R+600, 0., 0.)))
            self.assertEqual(m.stats["requests"], 0)
            self.assertEqual(m.stats["local_points"], 2*len(positions)+2)
            with self.assertRaises(ValueError):
                m.ne((float("nan"), 0., 0.))

    def test_reject_invalid_snapshot(self):
        meta = synthetic_grid(self.directory, "ne", "volume")
        (self.directory/"ne.bin").write_bytes(b"truncated")
        with patch("pytrazers.grids.open", lambda name, mode: (self.directory/name).open(mode)):
            with self.assertRaisesRegex(ValueError, "size"):
                Grid("ne", meta)

    @unittest.skipUnless(find_spec("pytrazers_numba"), "install examples/numba")
    def test_compiled_ox_derivatives_and_trajectories(self):
        import numpy as np
        from pytrazers_ionotrace.model import OT7576
        from pytrazers_numba.ionotrace import CompiledOT
        for geometry in ("sweep", "volume"):
            context = SimpleNamespace(medium=self.medium(geometry), geometry=geometry, threads=1)
            fast, _ = load("entry:ionotrace-numba", None)
            baseline, _ = load("entry:ionotrace", None)
            fast.prepare(context)
            baseline.prepare(context)
            batch = Batch([launch(53, 20, mode) for mode in ("O", "X")], 10., 10., 1e-6, True)
            reference = OT7576(context, batch)
            compiled = CompiledOT(context, batch)
            state, _ = reference.initial()
            state[:, 0] += 210.
            ids = np.arange(2)
            np.testing.assert_allclose(compiled.flow(ids, state).rate, reference.flow(ids, state).rate,
                                       rtol=1e-8, atol=1e-10)
            for a, b in zip(baseline.trace(batch), fast.trace(batch), strict=True):
                self.assertEqual(a.stop, b.stop)
                self.assertLess(math.dist(a.end, b.end), .001)
                self.assertLess(abs(a.group_km-b.group_km), .001)

    @unittest.skipUnless(find_spec("pytrazers_numba"), "install examples/numba")
    def test_compiled_midpoint_matches_numpy_on_same_grid(self):
        for geometry in ("section", "sweep", "volume"):
            m = self.medium(geometry)
            context = SimpleNamespace(medium=m, geometry=geometry, threads=2)
            ref, _ = load("entry:hamiltonian", None)
            fast, _ = load("entry:hamiltonian-numba", None)
            ref.prepare(context)
            fast.prepare(context)
            batch = Batch([launch(90, el, "scalar") for el in (20, 60)], 10., 5., 1e-6, True)
            baseline = ref.trace(batch)
            for paths in (True, False):
                for original, compiled in zip(baseline, fast.trace(replace(batch, paths=paths)), strict=True):
                    self.assertEqual(compiled.stop, original.stop)
                    self.assertLess(math.dist(original.end, compiled.end), .001)
                    self.assertLess(math.dist(original.apex, compiled.apex), .001)
                    self.assertLess(abs(original.group_km - compiled.group_km), .001)
                    self.assertEqual(bool(compiled.path), paths)


if __name__ == "__main__":
    unittest.main()
