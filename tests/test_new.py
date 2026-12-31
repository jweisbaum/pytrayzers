"""Exercise the guided setup and run the generated solvers through the worker."""
import os
from pathlib import Path
from runpy import run_path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from pytrazers import Batch, EARTH_KM, Launch


class NewExample(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def run_new(self, *args, answers="", status=0):
        env = os.environ.copy()
        env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        result = subprocess.run([sys.executable, "-m", "pytrazers.new", *args],
                                cwd=self.root, input=answers, env=env, text=True,
                                capture_output=True, timeout=30)
        output = result.stdout + result.stderr
        self.assertEqual(result.returncode, status, output)
        return output

    def test_guided_defaults(self):
        output = self.run_new(answers="Sky Path\n\n\n\n\n")
        self.assertIn("4 passed, 0 failed", output)
        project = self.root / "examples" / "sky-path"
        self.assertEqual({p.name for p in project.iterdir()},
                         {"pytrazers_sky_path.py", "pyproject.toml", "README.md"})
        metadata = (project / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('name = "pytrazers-sky-path"', metadata)
        self.assertIn('sky-path = "pytrazers_sky_path:Solver"', metadata)
        self.assertIn("entry:sky-path", (project / "README.md").read_text(encoding="utf-8"))
        solver = run_path(str(project / "pytrazers_sky_path.py"))["Solver"]()
        self.assertEqual(solver.spec.name, "Sky Path")
        self.assertEqual(solver.spec.modes, ("scalar",))
        self.assertEqual(solver.spec.geometries, ("section", "sweep", "volume"))
        # The SDK checker covers section and volume. Also exercise the 2.5D geometry.
        solver.prepare(SimpleNamespace(geometry="sweep", medium=SimpleNamespace(top_km=30.)))
        shot = Launch((EARTH_KM, 0., 0.), (.6, .8, 0.), "scalar", 1)
        leg, = solver.trace(Batch([shot], 10., 10., 1e-6, paths=False))
        self.assertEqual(leg.stop, "escape")
        self.assertFalse(leg.path)

    def test_noninteractive_paired_modes_and_quoted_name(self):
        name = """Jon's "Test" $ray"""
        output = self.run_new("test-ray", "--name", name, "--modes", "ox",
                              "--output", "my examples")
        self.assertIn("4 passed, 0 failed", output)
        self.assertIn("entry:test-ray", output)
        project = self.root / "my examples/test-ray"
        solver = run_path(str(project / "pytrazers_test_ray.py"))["Solver"]()
        self.assertEqual(solver.spec.name, name)
        self.assertEqual(solver.spec.modes, ("O", "X"))
        self.assertEqual(solver.spec.id, "org.pytrazers.test-ray")

    def test_multi_hop_and_local_fields(self):
        output = self.run_new("fast-ray", "--multi-hop", "--shared-fields", "ne,field",
                              "--modes", "ox")
        self.assertIn("Protocol 2", output)
        self.assertIn("PASS sweep", output)
        self.assertIn("Library → Python Raytracers", output)
        project = self.root / "examples/fast-ray"
        solver = run_path(str(project/"pytrazers_fast_ray.py"))["Solver"]()
        self.assertEqual(solver.spec.shared_fields, ("ne", "field"))
        self.assertTrue(callable(solver.trace_paths))
        self.assertIn("--hops 3", (project/"README.md").read_text(encoding="utf-8"))

    def test_invalid_answers_retry_and_cancel_before_writing(self):
        output = self.run_new(answers="\nSky Path\n../bad\nsky\nunknown\nO/X\n\nn\n")
        self.assertIn("Enter a display name", output)
        self.assertIn("Use lowercase letters", output)
        self.assertIn("Choose scalar or ox", output)
        self.assertIn("Cancelled", output)
        self.assertFalse(list(self.root.iterdir()))

    def test_invalid_argument_and_existing_project(self):
        self.run_new("../escape", status=2)
        self.assertFalse(list(self.root.iterdir()))
        project = self.root / "examples/sky"
        project.mkdir(parents=True)
        existing = project / "pytrazers_sky.py"
        existing.write_text("developer's edits", encoding="utf-8")
        self.assertIn("already exists", self.run_new("sky", status=2))
        self.assertEqual(list(project.iterdir()), [existing])
        self.assertEqual(existing.read_text(encoding="utf-8"), "developer's edits")
