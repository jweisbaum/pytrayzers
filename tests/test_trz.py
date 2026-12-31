"""Exchange with Trayzers v1, including fixtures written by ResultData::write.

slice.trz is the first layer of run::tests::solve_run(Fan) with one ray.
map.trz is map::State::test_ensemble at the transfer tests' station A.
"""
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from pytrazers import read_trz, write_trz


DATA = Path(__file__).parent / "data"
MAGIC = b"TRAYRAY\x01"


class TrzTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.path = self.folder / "result.trz"

    def test_rust_slice_and_external_method(self):
        result = read_trz(DATA / "slice.trz")
        run = result["Slice"]
        self.assertEqual(run["section"]["center"], ["0", "175"])
        layer, = run["layers"]
        ray, = layer["rays"]
        self.assertEqual((layer["id"], ray["mode"], len(ray["points"])),
                         ({"method": "A"}, "Scalar", 16))
        layer["name"] = "Écho · 14 MHz"
        layer["enabled"] = False
        layer["id"]["method"] = run["options"]["method"] = {"External": [2**64-1, True]}
        ray["mode"] = "X"
        ray["metrics"].update(arrival_hop=1, launch_az_deg=90.)
        self.assertEqual(write_trz(str(self.path), result), self.path)
        raw = self.path.read_bytes()
        self.assertEqual(raw[:8], MAGIC)
        self.assertEqual(json.loads(gzip.decompress(raw[8:])), result)
        self.assertEqual(read_trz(self.path), result)

    def test_raster_only_map_rejected(self):
        original = DATA / "map.trz"
        with self.assertRaisesRegex(ValueError, "Raster-only"):
            read_trz(original)
        result = json.loads(gzip.decompress(original.read_bytes()[8:]))
        with self.assertRaisesRegex(ValueError, "no ray legs"):
            write_trz(self.path, result)
        self.assertFalse(self.path.exists())

    def test_ranges_require_successful_best_link(self):
        result = read_trz(DATA / "slice.trz")
        run = result["Slice"]
        run["options"]["mode"] = "Ranges"
        samples = [{"mhz": 14., "link": {"Ok": {"snr_db": 5., "reliability": .9, "min_w": None}}},
                   {"mhz": 50., "link": {"Err": "No path"}}]
        report = run["layers"][0]["report"] = {"samples": samples, "best_index": 0}
        self.assertEqual(read_trz(write_trz(self.path, result)), result)
        for bad in (-1, 1, 2):
            report["best_index"] = bad
            with self.assertRaises(ValueError):
                write_trz(self.path, result)

    def test_invalid_slices_rejected_in_both_directions(self):
        cases = [
            lambda s: s["section"].update(center=[0., 175.]),
            lambda s: s.update(from_b=True),
            lambda s: s["layers"].extend(s["layers"]),
            lambda s: s["options"].pop("step_km"),
            lambda s: s["layers"][0]["rays"].clear(),
            lambda s: s["layers"][0]["rays"][0]["points"][0].update(cross_km=None),
            lambda s: s["layers"][0]["rays"][0].update(ionosphere={"ne_m3": [1.]}),
        ]
        for change in cases:
            with self.subTest(change=change):
                result = read_trz(DATA / "slice.trz")
                change(result["Slice"])
                with self.assertRaises(ValueError):
                    write_trz(self.path, result)
                self.path.write_bytes(MAGIC + gzip.compress(json.dumps(result).encode()))
                with self.assertRaises(ValueError):
                    read_trz(self.path)
                self.path.unlink()
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_bad_envelopes(self):
        raw = (DATA / "slice.trz").read_bytes()
        for data in (b"", raw[:7] + b"\x03" + raw[8:], MAGIC + b"bad", raw[:-1],
                     raw[:-8] + b"\0"*8, raw + b"\0", raw + gzip.compress(b" "),
                     MAGIC + gzip.compress(b"{}"), MAGIC + gzip.compress(b"{")):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                read_trz(self.path)
        for token in (b"NaN", b"Infinity", b"1e999", b"true", b'"1"'):
            payload = gzip.decompress(raw[8:]).replace(b'"az_deg":90.0', b'"az_deg":' + token, 1)
            self.path.write_bytes(MAGIC + gzip.compress(payload))
            with self.assertRaises(ValueError):
                read_trz(self.path)

    def test_byte_limit_and_no_partial_files(self):
        result = read_trz(DATA / "slice.trz")
        result["Slice"]["layers"][0]["details"] = "é" * 50000
        path = write_trz(self.path, result)
        size = len(gzip.decompress(path.read_bytes()[8:]))
        with patch("pytrazers._trz._MAX_BYTES", size):
            self.assertEqual(read_trz(path), result)
            self.assertEqual(write_trz(path, result).name, "result-2.trz")
        with patch("pytrazers._trz._MAX_BYTES", size - 1):
            with self.assertRaisesRegex(ValueError, "512 MiB"):
                read_trz(path)
            with self.assertRaisesRegex(ValueError, "512 MiB"):
                write_trz(path, result)
        self.assertEqual(len(list(self.folder.iterdir())), 2)
        self.assertEqual(write_trz(path, result).name, "result-3.trz")
        self.assertEqual(read_trz(path), result)

    def test_json_commands(self):
        def run(*args):
            return subprocess.run([sys.executable, "-m", "pytrazers.trz", *args],
                                  check=True, capture_output=True, text=True).stdout.strip()

        original = DATA / "volume.trz"
        self.path.write_bytes(original.read_bytes())
        doc = Path(run("import", self.path))
        result = json.loads(doc.read_text(encoding="utf-8"))
        self.assertNotIn("methods", result["Map"][0])
        result["Map"][0]["caption"] = "Updated"
        doc.write_text(json.dumps(result), encoding="utf-8")
        saved = Path(run("export", doc))
        self.assertEqual(saved.name, "result-2.trz")
        self.assertEqual(read_trz(saved), result)
        self.assertEqual(self.path.read_bytes(), original.read_bytes())

    def test_fan_export_from_sdk_legs(self):
        from examples import fan
        from examples.toy.pytrazers_toy import Solver

        with patch.object(fan, "load", return_value=(Solver(), "test")), \
                patch.object(sys, "argv", ["fan.py", "--trz", str(self.path)]), \
                patch("builtins.print"):
            fan.main()
        run = read_trz(self.path)["Slice"]
        layer, = run["layers"]
        self.assertAlmostEqual(layer["peak_km"], 250.)
        self.assertEqual(layer["peak_cross_km"], 0.)
        self.assertEqual(len(layer["rays"]), 4)
        for ray in layer["rays"]:
            start, apex, end = ray["points"]
            samples = ray["ionosphere"]
            self.assertEqual(len(samples["ne_m3"]), 3)
            self.assertGreater(samples["ne_m3"][1], samples["ne_m3"][0])
            self.assertEqual(samples["field_t"][0], [15e-6, 10e-6, 30e-6])
            self.assertEqual(start["distance_km"], 0.)
            self.assertAlmostEqual(apex["height_km"], 250.)
            self.assertAlmostEqual(end["distance_km"], ray["metrics"]["surface_km"])


if __name__ == "__main__":
    unittest.main()
