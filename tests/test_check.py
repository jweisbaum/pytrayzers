"""Contract checks use the real worker with local, dependency-free solvers."""
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest

from pytrazers import Batch, EARTH_KM as R, Launch, Leg
from pytrazers._contract import check_spec, checked_results, decode
from pytrazers.worker import LEG, write_legs


class CheckCLI(unittest.TestCase):
    def run_solver(self, code, *args, status=0):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "local solver.py"
            source.write_text("from pytrazers import SolverSpec, Leg\n" + textwrap.dedent(code))
            result = subprocess.run([sys.executable, "-m", "pytrazers.check", str(source), *args],
                                    capture_output=True, text=True, timeout=30)
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, status, output)
        return output

    def test_four_cases_paired_modes_and_lifecycle(self):
        output = self.run_solver("""
            class Custom:
                spec = SolverSpec("test", "Test", "1", ("section", "volume"), ("X", "O"))

                def prepare(self, run):
                    self.calls = []
                    self.geometry = run.geometry
                    self.m = run.medium
                    assert run.protocol == 1 and run.backend == "auto" and run.max_hops == 1
                    assert run.top_km == self.m.top_km and run.buffer_bytes > 0
                    assert self.m.ground_at(0, -30).conductivity_s_m == 5

                def trace(self, batch):
                    shots = batch.launches
                    self.calls.append((batch.mhz, batch.paths, len(shots)))
                    assert all(s.hop == 1 for s in shots)
                    assert len(self.m.ne_batch(s.start for s in shots)) == len(shots)
                    assert len(self.m.field(shots[0].start)) == 3
                    if len(self.calls) == 1:
                        assert [s.mode for s in shots[:2]] == ["O", "X"]
                    if self.geometry == "volume":
                        assert len({s.direction for s in shots}) == 8
                    for s in shots:
                        yield Leg("escape", s.start, s.direction)

                def close(self):
                    print(self.geometry, self.calls)
        """, "--factory", "Custom", "-v")
        self.assertIn("4 passed, 0 failed, 0 skipped", output)
        self.assertIn("section [(10.0, True, 2)]", output)
        self.assertIn("volume [(10.0, True, 16), (10.0, True, 16)]", output)
        self.assertIn("section [(10.0, False, 6), (10.0, True, 1)]", output)
        self.assertIn("section " + str([(f, p, 1 if p else 6)
                                        for f in (8., 10., 12.) for p in (False, True)]), output)
        self.assertIn("launch[0]", output)
        self.assertIn("leg[0] escape", output)

    def test_optional_hooks_capabilities_and_nonreturns(self):
        output = self.run_solver("""
            class Solver:
                spec = SolverSpec("test", "Test", "1")
                def trace(self, batch):
                    return [Leg("numerical", s.start, s.direction) for s in batch.launches]
        """)
        self.assertIn("SKIP 3d", output)
        self.assertIn("3 passed, 0 failed, 1 skipped", output)

    def test_failure_is_local_to_case_and_identifies_bad_output(self):
        output = self.run_solver("""
            class Solver:
                spec = SolverSpec("test", "Test", "1", ("section", "volume"))
                def trace(self, batch):
                    for i, shot in enumerate(batch.launches):
                        if batch.mhz == 12 and i == 2:
                            print("solver diagnostic")
                            yield Leg("escape", shot.start, shot.direction, path=[(1, 2)])
                        else:
                            yield Leg("missing", shot.start, shot.direction)
        """, status=1)
        self.assertIn("FAIL range (batch 5, 12 MHz, paths=False", output)
        self.assertIn("leg[2].path[0]", output)
        self.assertIn("solver diagnostic", output)
        self.assertIn("Traceback", output)
        self.assertIn("3 passed, 1 failed", output)

    def test_detects_reordered_records(self):
        output = self.run_solver("""
            class Solver:
                spec = SolverSpec("test", "Test", "1", ("volume",))
                def trace(self, batch):
                    for s in reversed(batch.launches):
                        yield Leg("escape", s.start, s.direction)
        """, "--case", "3d", status=1)
        self.assertIn("out of launch order", output)

    def test_changed_results_do_not_fail_and_volume_can_home(self):
        output = self.run_solver("""
            class Solver:
                spec = SolverSpec("test", "Test", "1", ("volume",))
                calls = 0
                def trace(self, batch):
                    self.calls += 1
                    for s in batch.launches:
                        yield Leg("limit", s.start, s.direction, range_km=self.calls)
        """)
        self.assertIn("Order inconclusive", output)
        self.assertIn("PASS homing (volume)", output)
        self.assertIn("3 passed, 0 failed, 1 skipped", output)

    def test_backend_and_worker_exceptions(self):
        for code, error in [("raise RuntimeError('probe failed')", "RuntimeError: probe failed"),
                            ("return [Leg('missing', s.start, s.direction) for s in batch.launches]",
                             "Set used_backend")]:
            with self.subTest(code=code):
                output = self.run_solver(f"""
                    class Solver:
                        spec = SolverSpec("test", "Test", "1", backends=("cpu", "gpu"))
                        def trace(self, batch):
                            {code}
                """, "--case", "2d", status=1)
                self.assertIn(error, output)


class Contract(unittest.TestCase):
    def setUp(self):
        self.launches = [Launch((R, 0., 0.), (1., 0., 0.), "scalar", 1)]

    def round_trip(self, results, paths=True):
        batch = Batch(self.launches, 10., 10., 1e-6, paths)
        buf = bytearray(1024)
        size = write_legs(buf, checked_results(results, batch), len(self.launches))
        return list(decode(buf, size, self.launches, paths))

    def test_spec(self):
        spec = dict(id="test", name="Test", version="1", geometries=["section"],
                    modes=["scalar"], backends=["cpu"])
        for key, bad in dict(id=" ", name="", version=1, geometries=["bad"],
                             modes=["O"], backends=[]).items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, f"spec.{key}"):
                check_spec({**spec, key: bad})

    def test_bad_type_count_and_layout(self):
        shot, = self.launches
        leg = Leg("limit", shot.start, shot.direction)
        for value, reason in [(None, "iterable"), (leg, "iterable"), ([{}], "expected Leg"),
                              ([], "expected 1 leg"), ([leg, leg], "expected 1 leg"),
                              ([Leg("bad", shot.start, shot.direction)], "stop"),
                              ([Leg("escape", (R, 0), (0, 1, 0, 0))], "end")]:
            with self.subTest(value=value), self.assertRaisesRegex((ValueError, TypeError), reason):
                self.round_trip(value)

    def test_ground_validation_and_iterator_paths(self):
        def ground(**changes):
            args = dict(stop="ground", end=(R, 0, 0), direction=(-1, 0, 0), length_km=1,
                        group_km=2, phase_km=3, path=iter([(R+1, 0, 0)]))
            return Leg(**{**args, **changes})
        result, = self.round_trip(iter([ground()]))
        self.assertEqual(result.apex, (R+1, 0, 0))
        self.assertEqual(result.path, ((R+1, 0, 0),))
        self.round_trip([ground(path=[])], paths=False)
        for name, bad in [("end", (R+1, 0, 0)), ("direction", (1, 0, 0)),
                          ("direction", (-2, 0, 0)), ("apex", (0, 0, 0)),
                          ("path", []), ("path", [(float("inf"), 0, 0)]),
                          ("range_km", -1), ("group_km", 0), ("phase_km", float("nan")),
                          ("length_km", "5"), ("absorption_db", -2), ("spreading_km", 0)]:
            with self.subTest(field=name, value=bad), self.assertRaisesRegex((TypeError, ValueError), name):
                self.round_trip([ground(**{"apex": (R, 0, 0), name: bad})])

    def test_binary_boundaries(self):
        buf = bytearray(LEG.size + 1)
        size = write_legs(buf, [Leg("escape", (R, 0, 0), (1, 0, 0))], 1)
        for length in (size - 1, size + 1):
            with self.assertRaises(ValueError):
                list(decode(buf, length, self.launches, False))
