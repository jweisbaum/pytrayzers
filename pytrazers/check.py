"""Check a Python raytracer against the Trayzers worker interface, offline."""
import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import astuple, replace
from struct import pack
from time import perf_counter
import json
from math import cos, exp, hypot, isfinite, radians, sin
import mmap
import os
from pathlib import Path
from random import Random
import subprocess
import sys
import tempfile
from threading import Timer
import traceback

from . import EARTH_KM as R, Launch
from ._contract import check_spec, decode
from .worker import COUNT, LAUNCH, MODES, VERSIONS, XYZ

CASES = ("2d", "3d", "homing", "range")
CAPACITY = 8 * 2**20


def sample(kind, p):
    """Small, deterministic substitute for the app's frozen medium."""
    x, y, z = p
    if not all(map(isfinite, p)):
        raise ValueError(f"Non-finite {kind} sample coordinates {p}")
    if kind == "ground":
        if abs(x) > 90 or abs(y) > 360:
            raise ValueError(f"Invalid ground coordinates {p} (expected lat/lon degrees)")
        return (80., 5., 1.) if y < 0 and abs(x) < 20 else (15., .005, 0.)
    r = hypot(*p)
    if not 1 <= r <= 1e6:
        raise ValueError(f"Invalid {kind} sample coordinates {p} (expected ECEF km)")
    if kind == "ne":
        h = (r - R - 300)/45
        return 7.936e11 * exp(.5*(1 - h - exp(-h))) * (1 + .0001*z), 0., 0.
    if kind == "field":
        return tuple(b*(R/r)**3 for b in (15e-6, 10e-6, 30e-6))
    raise ValueError(f"Unknown sample type {kind!r}")


def synthetic_grid(directory, kind, geometry):
    """Small snapshot sampled from the same analytic medium as the query loop."""
    section = geometry == "section" and kind == "ne"
    ny, nx = (1, 36) if section else (9, 16)
    axis = [1., 0., 0., 0., 1., 0.] if section else [-90., 180./(ny-1), -180.]
    heights = range(0, 601, 5 if kind == "ne" else 50)
    with (Path(directory) / (kind+".bin")).open("wb") as f:
        f.write(pack(f"<{len(heights)}d", *heights))
        for i in range(ny):
            lat = radians(0 if section else -90+180*i/(ny-1))
            for j in range(nx):
                lon = radians((0 if section else -180)+360*j/nx)
                unit = (cos(lat)*cos(lon), cos(lat)*sin(lon), sin(lat))
                for h in heights:
                    v = sample(kind, tuple((R+h)*x for x in unit))
                    f.write(pack("<d", v[0]) if kind == "ne" else XYZ.pack(*v))
    return dict(shape=[ny, nx, len(heights)], axis=axis)


class Host:
    """One worker, one prepare and one or more batches, just like a Trayzers job."""
    def __init__(self, child, buf, scratch, args, directory):
        self.child, self.buf, self.scratch = child, buf, scratch
        self.verbose = args.verbose
        self.directory = directory
        self.protocol = getattr(args, "protocol", None)
        self.hops = getattr(args, "hops", 1)
        self.timings = Counter()
        self.stage = "load / registration"
        self.calls = 0
        self.stops = Counter()
        self.samples = Counter()

    def send(self, op, **fields):
        self.child.stdin.write(json.dumps(dict(op=op, **fields)).encode() + b"\n")
        self.child.stdin.flush()

    def receive(self, expected):
        while True:
            line = self.child.stdout.readline(65537)
            if not line:
                raise RuntimeError(f"Worker exited while waiting for {expected}")
            if len(line) > 65536:
                raise ValueError("Worker control message exceeds 65536 bytes")
            msg = json.loads(line)
            if msg["op"] == expected:
                return msg
            if msg["op"] == "error":
                raise RuntimeError(msg["message"])
            if msg["op"] != "sample" or expected not in ("ready", "done"):
                raise ValueError(f"Expected {expected}, got {msg!r}")
            kind, count = msg["kind"], msg["count"]
            if not 1 <= count <= len(self.scratch) // XYZ.size:
                raise ValueError(f"Invalid {kind} sample count {count}")
            self.samples[kind] += count
            for pos in range(0, count * XYZ.size, XYZ.size):
                point = XYZ.unpack_from(self.scratch, pos)
                XYZ.pack_into(self.scratch, pos, *sample(kind, point))
            self.send("sampled", count=count)

    def register(self):
        hello = self.receive("hello")
        self.multi = hello.get("multi", False)
        self.protocol = self.protocol or (2 if self.multi or hello["spec"].get("shared_fields") else 1)
        if self.protocol not in hello.get("protocols", [hello["protocol"]]):
            raise ValueError(f"Worker does not support protocol {self.protocol}")
        if self.hops > 1 and (self.protocol != 2 or not self.multi):
            raise ValueError("--hops requires protocol 2 and Solver.trace_paths(batch)")
        self.spec = hello["spec"]
        check_spec(self.spec)
        self.modes = ("scalar",) if self.spec["modes"] == ["scalar"] else ("O", "X")
        if self.verbose:
            print(f"  {self.spec['id']} {self.spec['version']} ({hello['revision']})"
                  f" · Python {hello['python']} · pytrazers {hello['sdk']} · protocol {self.protocol}")
            print(f"  {self.spec}")
        return self.spec

    def prepare(self, geometry):
        self.stage = f"prepare({geometry})"
        grids = {k: synthetic_grid(self.directory, k, geometry)
                 for k in self.spec.get("shared_fields", []) if self.protocol == 2}
        self.send("prepare", protocol=self.protocol, grids=grids, geometry=geometry, backend="auto",
                  epoch=1704067200, max_hops=self.hops, top_km=600., model="Synthetic Chapman",
                  threads=1, buffer_bytes=CAPACITY)
        self.receive("ready")

    def trace(self, launches, mhz, paths):
        start = perf_counter()
        self.calls += 1
        self.stage = (f"batch {self.calls}, {mhz:g} MHz, paths={paths}, "
                      f"launches={len(launches)}")
        if self.verbose:
            print(f"  {self.stage}")
        for i, shot in enumerate(launches):
            if self.verbose:
                print(f"    launch[{i}] {shot}")
            LAUNCH.pack_into(self.buf, i * LAUNCH.size, *shot.start, *shot.direction,
                             MODES.index(shot.mode), shot.hop)
        self.send("trace", count=len(launches), mhz=mhz, paths=paths,
                  step_km=10., tolerance=1e-6, max_hops=self.hops, multi=self.hops > 1)
        msg = self.receive("done")
        if msg["backend"] not in self.spec["backends"]:
            raise ValueError(f"Undeclared backend {msg['backend']!r}")
        size = msg["size"]
        if self.verbose:
            print(f"    {msg['backend']}, {size} bytes")
        self.timings["wall_s"] += perf_counter()-start
        for key in ("compute_s", "codec_s", "remote_s", "local_s", "remote_points", "local_points", "requests"):
            self.timings[key] += msg.get(key, 0)
        counts = [1]*len(launches)
        offset = 0
        if self.hops > 1:
            offset = COUNT.size*len(launches)
            counts = [v[0] for v in COUNT.iter_unpack(self.buf[:offset])]
            if any(n < 1 or n+shot.hop-1 > self.hops for n, shot in zip(counts, launches)):
                raise ValueError("Invalid trajectory length")
        shots = [replace(shot, hop=shot.hop+j) for shot, n in zip(launches, counts) for j in range(n)]
        results = []
        for i, leg in enumerate(decode(memoryview(self.buf)[offset:], size-offset, shots, paths)):
            if self.verbose:
                print(f"    leg[{i}] {leg.stop}, {len(leg.path)} vertices, end={leg.end}, "
                      f"direction={leg.direction}, apex={leg.apex}")
                print(f"      range_km={leg.range_km}, length_km={leg.length_km}, "
                      f"group_km={leg.group_km}, phase_km={leg.phase_km}, "
                      f"absorption_db={leg.absorption_db}, spreading_km={leg.spreading_km}")
            self.stops[leg.stop] += 1
            results.append(leg)
        self.paths = []
        pos = 0
        for n in counts:
            group = results[pos:pos+n]
            if any(leg.stop != "ground" for leg in group[:-1]):
                raise ValueError("Unexpected reflection after a non-ground stop")
            self.paths.append(group)
            pos += n
        return [group[0] for group in self.paths]

    def profile(self):
        t = self.timings
        print(f"  Protocol {self.protocol} · wall {t['wall_s']:.4f}s · worker {t['compute_s']:.4f}s"
              f" · codec {t['codec_s']:.4f}s · local {t['local_points']} samples ({t['local_s']:.4f}s)"
              f" · host {t['remote_points']} samples in {t['requests']} requests ({t['remote_s']:.4f}s)")


@contextmanager
def worker(args):
    # Start in a clean directory so paths/imports behave like the desktop app.
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        def mapping(name):
            f = stack.enter_context(open(Path(directory) / name, "w+b"))
            f.truncate(CAPACITY)
            return stack.enter_context(mmap.mmap(f.fileno(), 0))

        buf, scratch = mapping("legs.bin"), mapping("queries.bin")
        log = stack.enter_context(tempfile.TemporaryFile())
        # Make the same SDK available even when running from an uninstalled checkout.
        env = os.environ.copy()
        root = str(Path(__file__).resolve().parent.parent)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
        child = stack.enter_context(subprocess.Popen(
            [sys.executable, "-u", "-m", "pytrazers.worker", "--check", "--",
             args.source, args.factory], cwd=directory, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log))
        host = Host(child, buf, scratch, args, directory)
        timed_out = False

        def expire():
            nonlocal timed_out
            timed_out = True
            child.kill()

        timer = Timer(args.timeout, expire)
        timer.start()
        success = False
        try:
            yield host
            host.stage = "close()"
            host.send("close")
            if child.wait():
                raise RuntimeError(f"Worker exited with code {child.returncode}")
            success = True
        except Exception as exc:
            if timed_out:
                raise TimeoutError(f"Worker exceeded --timeout {args.timeout:g} seconds") from exc
            raise
        finally:
            timer.cancel()
            if child.poll() is None:
                try:
                    child.stdin.close()
                except BrokenPipeError:
                    pass
                try:
                    child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()
            if args.verbose or not success:
                log.seek(0)
                diagnostics = log.read().decode(errors="replace").rstrip()
                if diagnostics:
                    print(diagnostics, file=sys.stderr)


def launch(az, el, mode):
    # At 0 N, 0 E, local up, east and north are the ECEF x, y and z axes.
    a, e = radians(az), radians(el)
    return Launch((R, 0., 0.), (sin(e), cos(e)*sin(a), cos(e)*cos(a)), mode, 1)


def homing(host, mhz):
    # Rust owns the search. Exercise the compact probes and a single-mode
    # plotted replay for one receiver, even if no ground return is available.
    shots = [launch(90, el, mode) for el in (20, 35, 50) for mode in host.modes]
    legs = host.trace(shots, mhz, paths=False)
    candidates = [i for i, leg in enumerate(legs) if leg.stop == "ground"]
    best = min(candidates, key=lambda i: abs(legs[i].range_km - 1000), default=0)
    host.trace([shots[best]], mhz, paths=True)


def volume(host):
    shots = [launch(az, el, mode) for az in (0, 90, 180, 270)
             for el in (25, 50) for mode in host.modes]
    host.trace(shots, 10., paths=True)
    first = host.paths
    # There is no launch ID on the wire. Treat records as opaque and check
    # ordering only when a permutation returns the exact same set of records.
    order = list(range(len(shots)))
    Random(0).shuffle(order)
    host.trace([shots[i] for i in order], 10., paths=True)
    replay = host.paths
    expected = [first[i] for i in order]
    if replay != expected:
        if Counter(tuple(map(astuple, path)) for path in replay) != Counter(tuple(map(astuple, path)) for path in expected):
            print("  Order inconclusive (records changed on replay)")
            return
        i = next(i for i, leg in enumerate(replay) if leg != expected[i])
        raise ValueError(f"leg[{i}]: results out of launch order on shuffled replay "
                         f"(expected original leg[{order[i]}], got leg[{first.index(replay[i])}])")


def check_plane(azimuth, leg):
    # check.launch starts at (lat, lon) = (0, 0). East is +y and north is +z.
    az = radians(azimuth)
    east, north = cos(az), -sin(az)

    def offset(vector):
        return abs(east * vector[1] + north * vector[2])

    # Diagnostic tolerances for this fixture, independent of protocol validation.
    distance = max(map(offset, (leg.end, leg.apex, *leg.path)))
    if distance > 0.01:
        raise ValueError(f"position {distance:g} km outside launch plane")
    if offset(leg.direction) > 1e-5:
        raise ValueError(f"arrival direction outside launch plane {leg.direction}")


def sweep(host):
    rays = [(az, launch(az, el, mode))
            for az, el in ((0, 20), (53, 35), (121, 50), (257, 25))
            for mode in host.modes]
    for paths, batch in ((False, rays), (True, rays[::-1])):
        host.trace([shot for _, shot in batch], 10., paths)
        for (az, _), group in zip(batch, host.paths, strict=True):
            for leg in group:
                check_plane(az, leg)


def exercise(host, case):
    if case == "2d":
        host.trace([launch(90, 35, mode) for mode in host.modes], 10., paths=True)
    elif case == "sweep":
        sweep(host)
    elif case == "3d":
        volume(host)
    elif case == "homing":
        homing(host, 10.)
    elif case == "range":
        for mhz in (8., 10., 12.):
            homing(host, mhz)


def main():
    parser = argparse.ArgumentParser(prog="python -m pytrazers.check", description=__doc__)
    parser.add_argument("source", help="solver file or entry:name")
    parser.add_argument("--factory", default="Solver", help="local factory name (default: Solver)")
    parser.add_argument("--case", choices=CASES+("sweep",), help="run only this case")
    parser.add_argument("-v", "--verbose", action="store_true", help="show launches, legs and solver logs")
    parser.add_argument("--timeout", type=float, default=120., help="seconds per case (default: 120)")
    parser.add_argument("--protocol", type=int, choices=VERSIONS, help="force worker protocol")
    parser.add_argument("--hops", type=int, default=1, help="request up to 1–16 hops per launch")
    parser.add_argument("--profile", action="store_true", help="show per-case timings and sampling traffic")
    args = parser.parse_args()
    if not 1 <= args.hops <= 16:
        parser.error("--hops must be between 1 and 16")
    if not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if not args.source.startswith("entry:"):
        args.source = str(Path(args.source).expanduser().resolve())
    passed = failed = skipped = 0
    for case in ([args.case] if args.case else CASES):
        host = None
        try:
            with worker(args) as host:
                spec = host.register()
                geometries = spec["geometries"]
                geometry = {"3d": "volume", "sweep": "sweep"}.get(case, "section")
                if case in ("homing", "range") and "section" not in geometries:
                    geometry = "volume"
                if geometry in geometries:
                    if args.verbose:
                        print(f"  {case} ({geometry})")
                    host.prepare(geometry)
                    exercise(host, case)
            if geometry not in geometries:
                print(f"SKIP {case}: unsupported geometry ({geometry})")
                skipped += 1
                continue
            stops = ", ".join(f"{n} {stop}" for stop, n in host.stops.items())
            unit = "batch" if host.calls == 1 else "batches"
            print(f"PASS {case} ({geometry})  {host.calls} {unit}, {stops}")
            if args.verbose:
                print(f"  Samples {dict(host.samples)}")
            if args.profile:
                host.profile()
            passed += 1
        except Exception as exc:
            stage = host.stage if host else "worker startup"
            print(f"FAIL {case} ({stage}): {exc}", file=sys.stderr)
            if args.verbose:
                traceback.print_exc()
            failed += 1
            if host is None or stage == "load / registration":
                break
    print(f"{passed} passed, {failed} failed, {skipped} skipped")
    return int(failed > 0 or not passed)


if __name__ == "__main__":
    sys.exit(main())
