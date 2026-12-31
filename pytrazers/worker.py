"""One worker per Trayzers run. All application communication is local."""
import argparse
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
from itertools import islice
import mmap
import os
from dataclasses import asdict
from pathlib import Path
import struct
import sys
import time
import traceback
from types import SimpleNamespace

from . import Batch, Launch, Soil, __version__
from .grids import Grid

# Keep hello readable by protocol 1 hosts. The host selects a version in prepare.
PROTOCOL = 2
VERSIONS = (1, 2)
COUNT = struct.Struct("<I")
LAUNCH = struct.Struct("<6dII")
LEG = struct.Struct("<II15d")
XYZ = struct.Struct("<3d")
STOPS = ("ground", "escape", "limit", "missing", "numerical", "unsupported")
MODES = ("scalar", "O", "X")
SOILS = ("Average land", "Sea water", "ECMWF moisture", "SoilGrids 250 m (nearby sample)", "Unknown")


def send(**msg):
    wire.write(json.dumps(msg, allow_nan=False).encode() + b"\n")
    wire.flush()


def read():
    line = sys.stdin.buffer.readline(65537)
    if not line:
        raise EOFError
    if len(line) > 65536:
        raise ValueError("Oversized control frame")
    return json.loads(line)


class Medium:
    """Vector lookups on the same frozen atmosphere used by native methods."""
    def __init__(self, buffer, top_km, grids=None):
        self._buf = buffer
        self.top_km = top_km
        self.grids = {k: Grid(k, v) for k, v in (grids or {}).items()}
        self.reset_stats()

    def reset_stats(self):
        self.stats = dict(local_s=0., remote_s=0., local_points=0, remote_points=0, requests=0)

    def record_local_samples(self, count):
        """Count point-channel evaluations made inside a fused solver kernel."""
        self.stats["local_points"] += int(count)

    def _sample(self, kind, positions):
        if kind not in self.grids:
            result = self._query(kind, positions)
            return [v[0] for v in result] if kind == "ne" else result
        start = time.perf_counter()
        result = self.grids[kind].sample(positions)
        self.stats["local_s"] += time.perf_counter() - start
        self.record_local_samples(len(result))
        return result

    def _query(self, kind, coords):
        # Both directions reuse the same mapping. Rust consumes the input
        # before returning any output. Never retain views across a request.
        limit = len(self._buf) // XYZ.size
        result = []
        n = 0

        def flush(count):
            start = time.perf_counter()
            send(op="sample", kind=kind, count=count)
            reply = read()
            self.stats["remote_s"] += time.perf_counter() - start
            self.stats["remote_points"] += count
            self.stats["requests"] += 1
            if reply.get("op") != "sampled" or reply.get("count") != count:
                raise ValueError("Unexpected sample response")
            result.extend(XYZ.iter_unpack(memoryview(self._buf)[:XYZ.size * count]))

        # NumPy's contiguous (N, 3) float64 arrays already have the wire
        # layout on little-endian hosts. Copy a whole chunk without importing
        # NumPy or boxing each coordinate. Other iterables use pack_into below.
        try:
            view = memoryview(coords)
        except TypeError:
            view = None
        if (view is not None and view.ndim == 2 and view.shape[1] == 3
                and view.c_contiguous and view.format == "d" and sys.byteorder == "little"
                and view.shape[0]):
            data = view.cast("B")
            for start in range(0, len(data), limit * XYZ.size):
                chunk = data[start:start + limit * XYZ.size]
                self._buf[:len(chunk)] = chunk
                flush(len(chunk) // XYZ.size)
            return result

        for coord in coords:
            XYZ.pack_into(self._buf, XYZ.size * n, *coord)
            n += 1
            if n == limit:
                flush(n)
                n = 0
        if n:
            flush(n)
        return result

    def ne_batch(self, positions):
        """Electron density in electrons/m³ at ECEF positions in km."""
        return self._sample("ne", positions)

    def ne(self, position):
        return self.ne_batch([position])[0]

    def field_batch(self, positions):
        """Earth-fixed magnetic field vectors, tesla."""
        return self._sample("field", positions)

    def field(self, position):
        return self.field_batch([position])[0]

    def ground_batch(self, latitudes, longitudes):
        """Geographic degrees, longitude positive east."""
        points = ((x, y, 0.) for x, y in zip(latitudes, longitudes, strict=True))
        return [Soil(eps, sigma, SOILS[int(i)])
                for eps, sigma, i in self._query("ground", points)]

    def ground_at(self, lat, lon):
        return self.ground_batch([lat], [lon])[0]


def load(source, factory):
    if source.startswith("entry:"):
        points = metadata.entry_points(group="pytrazers.raytracers", name=source[6:])
        if len(points) != 1:
            raise ValueError(f"Expected one installed entry point for {source}, got {len(points)}")
        entry = next(iter(points))
        cls = entry.load()
        version = f"{entry.dist.name} {entry.dist.version}"
    else:
        path = Path(source).resolve(strict=True)
        # Reading source directly avoids stale .pyc files during rapid edits.
        spec = importlib.util.spec_from_file_location("_pytrazers_solver", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        sys.path.insert(0, str(path.parent))
        data = path.read_bytes()
        exec(compile(data, str(path), "exec"), mod.__dict__)
        cls = getattr(mod, factory)
        version = hashlib.sha256(data).hexdigest()
    return cls(), version


def write_legs(buf, results, expected):
    pos = count = 0
    for leg in results:
        if count >= expected:
            raise ValueError("Too many legs")
        head = pos
        pos += LEG.size
        points = 0
        apex = leg.end
        for p in leg.path:
            if points >= 1024:
                raise ValueError("Too many path vertices (maximum 1024 per leg)")
            XYZ.pack_into(buf, pos, *p)
            pos += XYZ.size
            points += 1
            if leg.apex is None and sum(v*v for v in p) > sum(v*v for v in apex):
                apex = p
        LEG.pack_into(buf, head, STOPS.index(leg.stop), points, *leg.end,
                      *leg.direction, *(apex if leg.apex is None else leg.apex),
                      leg.range_km, leg.length_km, leg.group_km, leg.phase_km,
                      -1. if leg.absorption_db is None else leg.absorption_db,
                      -1. if leg.spreading_km is None else leg.spreading_km)
        count += 1
    if count != expected:
        raise ValueError(f"Expected {expected} legs, got {count}")
    return pos


def _paths(solver, batch, check):
    """Bound even generator outputs before packing the count table and flat legs."""
    n = len(batch.launches)
    groups = list(islice(solver.trace_paths(batch), n+1))
    if len(groups) != n:
        raise ValueError("trace_paths(): expected one sequence per launch")
    counts, flat = [], []
    for i, (shot, path) in enumerate(zip(batch.launches, groups)):
        limit = batch.max_hops - shot.hop + 1
        legs = list(islice(path, limit+1))
        if not 1 <= len(legs) <= limit:
            raise ValueError(f"trace_paths(): launch[{i}] needs 1 to {limit} legs")
        if any(not hasattr(leg, "stop") for leg in legs):
            raise TypeError(f"trace_paths(): launch[{i}] expected Leg objects")
        if any(leg.stop != "ground" for leg in legs[:-1]):
            raise ValueError(f"trace_paths(): launch[{i}] continued after a non-ground stop")
        if check:
            from ._contract import checked_results
            from dataclasses import replace
            probes = [replace(shot, hop=shot.hop+j) for j in range(len(legs))]
            legs = list(checked_results(legs, replace(batch, launches=probes)))
        counts.append(len(legs))
        flat.extend(legs)
    return counts, flat


def run(solver, config, buf, scratch, *, check=False):
    run = SimpleNamespace(**config)
    v2 = run.protocol == 2
    run.medium = Medium(scratch, run.top_km, config.get("grids") if v2 else None)
    if hasattr(solver, "prepare"):
        solver.prepare(run)
    send(op="ready")
    while True:
        request = read()
        if request["op"] == "close":
            return
        if request["op"] != "trace":
            raise ValueError("Expected trace")
        start = time.perf_counter()
        launches = []
        for i in range(request["count"]):
            values = LAUNCH.unpack_from(buf, i * LAUNCH.size)
            launches.append(Launch(values[:3], values[3:6], MODES[values[6]], values[7]))
        multi = v2 and request.get("multi", False)
        limit = request.get("max_hops", 1) if v2 else 1
        batch = Batch(launches, request["mhz"], request["step_km"],
                      request["tolerance"], request["paths"], limit)
        run.medium.reset_stats()
        before = time.perf_counter()
        if multi:
            if not 1 <= limit <= run.max_hops or any(not 1 <= s.hop <= limit for s in launches):
                raise ValueError("Invalid requested hop interval")
            counts, results = _paths(solver, batch, check)
        else:
            results = solver.trace(batch)
            if check:
                from ._contract import checked_results
                results = checked_results(results, batch)
            results = list(islice(results, len(launches)+1))
        after = time.perf_counter()
        offset = 0
        if multi:
            for n in counts:
                COUNT.pack_into(buf, offset, n)
                offset += COUNT.size
        size = offset + write_legs(memoryview(buf)[offset:], results,
                                   len(results) if multi else len(launches))
        stats = run.medium.stats
        stats["codec_s"] = (before - start) + (time.perf_counter() - after)
        backend = getattr(solver, "used_backend", None)
        if backend is None and tuple(solver.spec.backends) == ("cpu",):
            backend = "cpu"
        if backend not in solver.spec.backends:
            raise ValueError("Set used_backend to the device actually used")
        send(op="done", size=size, backend=backend, compute_s=after-before, **stats)


def main():
    global wire
    wire = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="check Python return types before encoding")
    parser.add_argument("source")
    parser.add_argument("factory", nargs="?", default="Solver")
    args = parser.parse_args()
    solver, revision = load(args.source, args.factory)
    send(op="hello", protocol=1, protocols=VERSIONS,
         multi=callable(getattr(solver, "trace_paths", None)), sdk=__version__, spec=asdict(solver.spec),
         revision=revision, python=sys.version.split()[0], executable=sys.executable)
    try:
        msg = read()
        if msg["op"] == "close":
            return
        if msg["op"] != "prepare" or msg["protocol"] not in VERSIONS:
            raise ValueError("Incompatible Trayzers protocol")
        with open("legs.bin", "r+b") as legs, open("queries.bin", "r+b") as queries:
            with mmap.mmap(legs.fileno(), 0) as buf, mmap.mmap(queries.fileno(), 0) as scratch:
                run(solver, msg, buf, scratch, check=args.check)
    finally:
        if hasattr(solver, "close"):
            solver.close()


if __name__ == "__main__":
    try:
        main()
    except EOFError:
        pass
    except Exception as exc:
        traceback.print_exc()
        send(op="error", message=f"{type(exc).__name__}: {str(exc)[:1000]}")
        sys.exit(1)
