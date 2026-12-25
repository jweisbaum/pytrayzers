"""Local host simulator and dependency-free SDK tests."""
import json
import mmap
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from pytrazers import EARTH_KM as R, Leg
from pytrazers.worker import LEG, LAUNCH, XYZ, write_legs


class WorkerTests(unittest.TestCase):
    def test_bad_output(self):
        for legs in [[], [Leg("bad", (R, 0, 0), (0, 1, 0))]]:
            with self.assertRaises(ValueError):
                write_legs(bytearray(128), legs, 1)

    def test_local_solver(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example solver.py"
            path.write_text("""
from pytrazers import Leg, SolverSpec
print("stdout is safe")

class Solver:
    spec = SolverSpec("test", "Test", "0")
    def prepare(self, run):
        self.m = run.medium
        assert self.m.ground_at(0, -30).conductivity_s_m == 5.0
    def trace(self, batch):
        assert self.m.ne(batch.launches[0].start) == 2e11
        return [Leg("escape", (6500, 0, 0), (1, 0, 0)) for s in batch.launches]
""")
            self.exercise(str(path), directory)

    def exercise(self, source, directory):
        for name in ("legs.bin", "queries.bin"):
            with open(Path(directory)/name, "wb") as fp:
                fp.truncate(2**20)
        with subprocess.Popen([sys.executable, "-u", "-m", "pytrazers.worker", source],
                              cwd=directory, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as child:
            def send(**msg):
                child.stdin.write(json.dumps(msg)+"\n")
                child.stdin.flush()

            def read():
                line = child.stdout.readline()
                if not line:
                    self.fail(child.stderr.read())
                msg = json.loads(line)
                self.assertNotEqual(msg["op"], "error", msg)
                return msg

            try:
                self.assertEqual(read()["op"], "hello")
                with open(Path(directory)/"legs.bin", "r+b") as f, open(Path(directory)/"queries.bin", "r+b") as g:
                    with mmap.mmap(f.fileno(), 0) as buf, mmap.mmap(g.fileno(), 0) as scratch:
                        send(op="prepare", protocol=1, top_km=1000, geometry="volume")
                        for frequency in (7, 14):
                            msg = read()
                            if msg["op"] == "sample":
                                self.assertEqual(msg["kind"], "ground")
                                XYZ.pack_into(scratch, 0, 80, 5, 1)
                                send(op="sampled", count=1)
                                msg = read()
                            self.assertEqual(msg["op"], "ready" if frequency == 7 else "done")
                            LAUNCH.pack_into(buf, 0, R, 0, 0, 1, 0, 0, 0, 1)
                            send(op="trace", mhz=frequency, step_km=5, tolerance=1e-6,
                                 count=1, paths=True)
                            self.assertEqual(read()["kind"], "ne")
                            XYZ.pack_into(scratch, 0, 2e11, 0, 0)
                            send(op="sampled", count=1)
                        self.assertEqual(read()["size"], LEG.size)
                        self.assertEqual(LEG.unpack_from(buf)[0], 1)
                send(op="close")
                self.assertEqual(child.wait(timeout=5), 0)
                self.assertIn("stdout is safe", child.stderr.read())
            finally:
                if child.poll() is None:
                    child.kill()


if __name__ == "__main__":
    unittest.main()
