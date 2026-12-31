"""Trayzers v2 geographic rays.

The two small fixtures are Trayzers re-exports of test_map_paths runs.
Each keeps one two-hop return at 7 MHz and one escape at 14 MHz.
"""
import gzip
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zlib

from pytrazers import read_trz, sample_ionosphere, write_trz


DATA = Path(__file__).parent / "data"
SWEEP = DATA / "sweep.trz"
VOLUME = DATA / "volume.trz"


def split(path):
    raw = path.read_bytes()
    assert raw[:8] == b"TRAYRAY\x02"
    decoder = zlib.decompressobj(31)
    payload = decoder.decompress(raw[8:])
    assert "paths" not in json.loads(payload)["Map"][0]
    return raw[:-len(decoder.unused_data)], decoder.unused_data


class MapPaths(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "result.trz"

    def test_all_rust_trajectories_and_checksums(self):
        for path, geometry in [(SWEEP, "Sweep"), (VOLUME, "Volume")]:
            result = read_trz(path)
            run, _ = result["Map"]
            self.assertEqual(run["settings"]["geometry"], geometry)
            self.assertNotIn("methods", run)
            self.assertNotIn("columns", run["settings"])
            low, high = run["paths"]
            self.assertEqual([(s["method"], s["mhz"]) for s in run["paths"]], [("C", 7), ("C", 14)])
            first, second = low["legs"]
            self.assertNotIn("ionosphere", first)
            self.assertEqual((first["launch"], second["launch"], second["parent"]), (8, 8, 0))
            self.assertEqual(second["metrics"]["hop"], 2)
            self.assertEqual(first["points"][first["peak"]],
                             [1296.1318359375, -4837.23046875, 4302.81689453125])
            exit_leg, = high["legs"]
            self.assertTrue(exit_leg["metrics"]["unreported_mode"])
            self.assertEqual((exit_leg["stop"], len(exit_leg["points"])), ("Escape", 125))
            for data in (result, read_trz(path, lazy=True)):
                points = data["Map"][0]["paths"][1]["legs"][0]["points"]
                self.assertEqual(list(points[-1]), exit_leg["points"][-1])
                self.assertEqual([list(p) for p in points[1:5]], exit_leg["points"][1:5])
                saved = write_trz(self.path, data)
                self.assertEqual(split(saved)[1], split(path)[1])
                self.assertEqual(read_trz(saved), result)

    def test_no_rasters_on_disk_even_with_legacy_input(self):
        prefix, streams = split(VOLUME)
        raw = json.loads(zlib.decompress(prefix[8:], 31))
        old = raw["Map"][0]
        # Only the method slot is relevant, even for an unknown raster type.
        old["methods"][0][1] = [{"metric": "NewRaster", "values": [123456]}]
        self.path.write_bytes(prefix[:8] + gzip.compress(json.dumps(raw).encode()) + streams)
        data = read_trz(self.path)
        run = data["Map"][0]
        self.assertNotIn("methods", run)
        run["methods"] = old["methods"]
        run["settings"].update(columns=10, ranges=8, auto_grid=True)
        data["Map"][1] = "2026-10-31T12:34:56.123456789Z"
        saved = write_trz(self.path, data)
        meta = json.loads(zlib.decompress(split(saved)[0][8:], 31))["Map"][0]
        self.assertEqual(meta["method_ids"], ["C"])
        self.assertNotIn("methods", meta)
        self.assertNotIn("NewRaster", json.dumps(meta))
        self.assertNotIn("columns", meta["settings"])
        self.assertIn("methods", run)  # No mutation of caller data.
        self.assertEqual(read_trz(saved)["Map"][1], data["Map"][1])

    def test_samples_follow_the_correct_leg_and_vertex(self):
        data = read_trz(SWEEP)
        low, high = data["Map"][0]["paths"]
        leg = low["legs"][1]
        medium = SimpleNamespace(ne_batch=lambda points: [float("nan")] + [p[0] for p in points[1:]],
                                 field_batch=lambda points: [[x*1e-9, y*1e-9, z*1e-9] for x, y, z in points])
        leg["ionosphere"] = sample_ionosphere(medium, leg["points"])
        self.assertIsNone(leg["ionosphere"]["ne_m3"][0])
        self.assertEqual(leg["ionosphere"]["field_t"][3][2], leg["points"][3][2]*1e-9)
        high["legs"][0]["ionosphere"] = {"ne_m3": [1e11]*125}
        saved = write_trz(self.path, data)
        self.assertEqual(read_trz(saved), data)
        self.assertEqual(split(saved)[1], split(SWEEP)[1])
        with self.assertRaisesRegex(ValueError, "ne_m3"):
            sample_ionosphere(SimpleNamespace(ne_batch=lambda p: [1.]), leg["points"])
        for bad in ({"ne_m3": [1.]}, {"ne_m3": [-1.]*60}, {"field_t": [[1., 2.]]*60},
                    {"field_t": [[1., 2., float("inf")]]*60}):
            leg["ionosphere"] = bad
            with self.assertRaises(ValueError):
                write_trz(self.path, data)

    def test_json_round_trip_and_edit(self):
        doc = self.path.with_suffix(".json")
        command = [sys.executable, "-m", "pytrazers.trz"]
        subprocess.run([*command, "import", VOLUME, doc], check=True, capture_output=True)
        result = json.loads(doc.read_text(encoding="utf-8"))
        self.assertEqual(result, read_trz(VOLUME))
        leg = result["Map"][0]["paths"][1]["legs"][0]
        leg["points"][2][1] = -3.123456789012345
        leg["metrics"]["launch_az_deg"] = 45.
        leg["ionosphere"] = {"field_t": [[1e-5, -2e-5, 3e-5]] * leg["count"]}
        doc.write_text(json.dumps(result), encoding="utf-8")
        subprocess.run([*command, "export", doc, self.path], check=True, capture_output=True)
        self.assertEqual(read_trz(self.path), result)

    def test_json_size_limit_excludes_trajectory_streams(self):
        result = read_trz(SWEEP)
        prefix, data = split(write_trz(self.path, result))
        size = len(zlib.decompress(prefix[8:], 31))
        self.assertGreater(len(data), 0)
        with patch("pytrazers._trz._MAX_BYTES", size):
            self.assertEqual(read_trz(write_trz(self.path, result)), result)
        with patch("pytrazers._trz._MAX_BYTES", size-1):
            with self.assertRaisesRegex(ValueError, "512 MiB"):
                read_trz(self.path)

    def test_multiple_methods_carriers_and_endpoint_sources(self):
        result = read_trz(SWEEP)
        run = result["Map"][0]
        settings = run["settings"]
        settings["best_frequency"] = False
        options = settings["options"]
        options.update(ensemble=True, mhz=10.)
        options["ranges"].update(start_mhz=7., step_mhz=5., stop_mhz=14.)
        legs = run["paths"][0]["legs"]
        run["paths"] = []
        for method in ("J", "C"):
            for mhz in (14., 7., 10., 12.):
                rows = [dict(leg, source="Home") for leg in legs]
                if method == "J":
                    rows = [dict(legs[0], source="Lower", mode="O"),
                            dict(legs[0], source="Upper", mode="X", launch=9)]
                run["paths"].append(dict(method=method, mhz=mhz, legs=rows))
        saved = write_trz(self.path, result)
        self.assertEqual(read_trz(saved), result)
        self.assertEqual(struct.unpack_from("<QI", split(saved)[1]), (8, 0))

    def test_hf_bands_rounded_fixed_carrier_and_empty_streams(self):
        result = read_trz(VOLUME)
        run = result["Map"][0]
        settings = run["settings"]
        settings.update(sweep="HfBands", best_frequency=False)
        settings["options"]["mhz"] = 7.1000001
        bands = [1.9, 3.7, 5.35, 7.1000001, 10.125, 14.1, 18.1, 21.2, 24.94, 28.5]
        first = run["paths"][0]["legs"]
        run["paths"] = [dict(method="C", mhz=f, legs=[]) for f in bands]
        run["paths"][0]["legs"] = first
        self.assertEqual(read_trz(write_trz(self.path, result)), result)
        run["paths"].clear()
        with self.assertRaisesRegex(ValueError, "no ray legs"):
            write_trz(self.path, result)

    def test_bad_stream_boundaries_and_crc(self):
        prefix, data = split(VOLUME)
        for suffix in (b"", data[:9], data[:-1], data + b"\0",
                       data[:-1] + bytes([data[-1] ^ 1]),
                       struct.pack("<Q", 0) + data[8:],
                       data[:8] + struct.pack("<I", 9) + data[12:],
                       data[:12] + struct.pack("<d", 14.) + data[20:],
                       data[:20] + struct.pack("<Q", 2**64-1) + data[28:]):
            self.path.write_bytes(prefix + suffix)
            with self.assertRaises(ValueError):
                read_trz(self.path)
        raw = (DATA / "slice.trz").read_bytes()
        self.path.write_bytes(raw[:7] + b"\x02" + raw[8:] + data)
        with self.assertRaisesRegex(ValueError, "Only maps"):
            read_trz(self.path)

    def test_record_validation_even_with_correct_checksum(self):
        prefix, data = split(SWEEP)
        _, slot, mhz, length, _ = struct.unpack_from("<QIdQI", data)
        first = data[32:32+length]
        after = data[32+length:]
        size, = struct.unpack_from("<I", first)
        header = json.loads(first[4:4+size])
        rest = first[4+size:]

        def replace(stream):
            new = struct.pack("<QIdQI", 2, slot, mhz, len(stream), zlib.crc32(stream))
            self.path.write_bytes(prefix + new + stream + after)

        def record(changes, points=rest):
            raw = json.dumps({**header, **changes}).encode()
            return struct.pack("<I", len(raw)) + raw + points

        for bad in (b"\x01", struct.pack("<I", 4097), record({"count": 2**64-1}),
                    record({"parent": 0}), record({"peak": 60}), record({"stop": "Escape"}),
                    record({"launch": 0}), record({"mode": "Z"}), record({"source": "Slice"}),
                    record({"metrics": dict(header["metrics"], launch_az_deg=None)}),
                    record({}, struct.pack("<d", float("nan")) + rest[8:])):
            replace(bad)
            with self.assertRaises(ValueError):
                read_trz(self.path, lazy=True)
        # Whitespace in an unmodified leg header contributes to the graph ID.
        replace(record({}))
        result = read_trz(self.path)
        self.assertEqual(split(write_trz(self.path, result))[1], split(self.path)[1])

    def test_failed_writes_leave_no_partial_files(self):
        for change in (lambda p: p.pop(), lambda p: p[1].update(mhz=7.),
                       lambda p: p[0].update(method="J"),
                       lambda p: p[0]["legs"][1].update(launch=5),
                       lambda p: p[0]["legs"][1]["metrics"].update(hop=1),
                       lambda p: p[0]["legs"][1]["points"].pop(),
                       lambda p: p[0]["legs"][0].update(extra="x"*4096),
                       lambda p: p[0]["legs"][0]["points"][0].append(0.)):
            result = read_trz(VOLUME)
            change(result["Map"][0]["paths"])
            with self.assertRaises(ValueError):
                write_trz(self.path, result)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_sdk_map_example(self):
        from examples import fan
        from examples.toy.pytrazers_toy import Solver

        for geometry in ("sweep", "volume"):
            path = self.path.with_name(geometry + ".trz")
            argv = ["fan.py", "--geometry", geometry, "--map-trz", str(path)]
            with patch.object(fan, "load", return_value=(Solver(), "test")), \
                    patch.object(sys, "argv", argv), patch("builtins.print"):
                fan.main()
            run = read_trz(path)["Map"][0]
            self.assertEqual(run["settings"]["geometry"], geometry.title())
            archive, = run["paths"]
            self.assertEqual(archive["method"], {"External": [0, False]})
            self.assertEqual(len(archive["legs"]), 72)
            for leg in archive["legs"]:
                self.assertEqual((leg["peak"], leg["count"]), (1, 3))
                self.assertEqual(leg["ionosphere"], sample_ionosphere(fan.Chapman(), leg["points"]))


if __name__ == "__main__":
    unittest.main()
