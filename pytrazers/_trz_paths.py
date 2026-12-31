"""Trayzers v2 geographic trajectory streams (raytraces/map/paths.rs)."""
from collections.abc import Sequence
import json
from math import floor, isfinite
import mmap
from struct import Struct
from zlib import crc32

from ._trz_schema import _array, _fields, _method, _metrics, _number, _parse, _uint, check_samples

_COUNT = Struct("<Q")
_STREAM = Struct("<IdQI")  # method slot, MHz, byte length, CRC-32
_SIZE = Struct("<I")
_XYZ = Struct("<3d")
_MAX_HEADER = 4096
_HF = {1900000, 3700000, 5350000, 7100000, 10125000, 14100000, 18100000,
       21200000, 24940000, 28500000}
_STOPS = ("Ground", "Terrain", "Escape", "Limit", "Cancelled", "Missing",
          "Numerical", "Unsupported")


def _hz(mhz):
    # Rust's f64::round rounds a positive half Hz up, unlike Python's round.
    hz = mhz * 1e6
    whole = floor(hz)
    return whole + (hz - whole >= .5)


def _frequencies(settings):
    """Match Settings::frequencies without expanding a potentially huge sweep."""
    options = settings["options"]
    ranges = options["ranges"]
    if not 1e-6 <= options["power_w"] <= 1500 or not 1 <= ranges["target_pct"] <= 99:
        raise ValueError("Invalid map transmit power or target percentage")
    sweep = settings["sweep"]
    steps = range(0)
    extra = set()
    if sweep == "HfBands":
        extra.update(_HF)
    elif sweep == "Custom":
        start, stop, step = (ranges[k] for k in ("start_mhz", "stop_mhz", "step_mhz"))
        if not (.01 <= start < stop <= 70 and 1e-6 <= step <= 70 and _hz(start) < _hz(stop)):
            raise ValueError("Invalid trajectory frequency sweep")
        steps = range(_hz(start), _hz(stop), _hz(step))
        extra.add(_hz(stop))  # The stop is included even for a partial final step.
    if sweep == "Off" or not settings["best_frequency"]:
        mhz = options["mhz"]
        if not .01 <= mhz <= 70:
            raise ValueError("Invalid map operating frequency")
        if _hz(mhz) not in steps:
            extra.add(_hz(mhz))
    return steps, extra


class _Streams:
    """Every saved method must have one stream for every requested carrier."""

    def __init__(self, settings, methods, count):
        self.methods = methods
        self.steps, self.extra = _frequencies(settings)
        if count != len(self.methods) * (len(self.steps) + len(self.extra)):
            raise ValueError("Unexpected trajectory stream count")
        self.seen = set()

    def check(self, slot, mhz):
        if slot >= len(self.methods):
            raise ValueError("Invalid trajectory method slot")
        if not _number(mhz) or not 0 < mhz < 71:
            raise ValueError("Invalid trajectory frequency")
        hz = _hz(mhz)
        if (hz not in self.steps and hz not in self.extra) or (slot, hz) in self.seen:
            raise ValueError("Invalid or duplicate trajectory frequency")
        self.seen.add((slot, hz))


def _check_leg(leg, legs, index):
    _fields(leg, "leg", counts="launch count peak")
    if leg.get("source") not in ("Fan", "Home", "Lower", "Upper") or leg.get("stop") not in _STOPS:
        raise ValueError("Invalid trajectory source or stop")
    metrics = _metrics(leg)
    if (not leg["launch"] or not metrics["hop"] or metrics.get("launch_az_deg") is None
            or not 0 <= metrics["elevation_deg"] <= 90.00001
            or leg["peak"] >= max(1, leg["count"])
            or metrics.get("escaped", False) != (leg["stop"] == "Escape")):
        raise ValueError(f"Invalid trajectory record at leg {index}")
    parent = leg.get("parent")
    if parent is not None and (
            not _uint(parent) or parent >= index or legs[parent]["launch"] != leg["launch"]
            or legs[parent]["metrics"]["hop"] + 1 != metrics["hop"]):
        raise ValueError(f"Invalid trajectory parent at leg {index}")


class _Points(Sequence):
    """A leg's read-only ECEF triples, sharing one mapping across all legs."""
    __slots__ = ("data",)

    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data) // _XYZ.size

    def __iter__(self):
        return _XYZ.iter_unpack(self.data)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        return _XYZ.unpack_from(self.data, i * _XYZ.size)


def _encode(header):
    return json.dumps(header, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


class _Leg(dict):
    # Graph identities include the stream CRC. Preserve original number formatting
    # when the file's JSON differs from the SDK encoding and no fields changed.
    __slots__ = ("original",)


def _read_legs(stream, lazy):
    legs = []
    pos = 0
    while pos < len(stream):
        if len(stream) - pos < _SIZE.size:
            raise ValueError("Truncated trajectory header length")
        size, = _SIZE.unpack_from(stream, pos)
        pos += _SIZE.size
        if size > _MAX_HEADER or size > len(stream) - pos:
            raise ValueError("Invalid trajectory header size")
        raw = bytes(stream[pos:pos+size])
        pos += size
        leg = _parse(raw.decode("utf-8"))
        _check_leg(leg, legs, len(legs))
        if "points" in leg or leg["count"] > (len(stream) - pos) // _XYZ.size:
            raise ValueError("Invalid trajectory point data")
        if _encode(leg) != raw:
            leg = _Leg(leg)
            leg.original = raw
        end = pos + leg["count"] * _XYZ.size
        points = _Points(stream[pos:end])
        if any(not isfinite(x*x + y*y + z*z) for x, y, z in points):
            raise ValueError("Invalid trajectory coordinate")
        leg["points"] = points if lazy else [list(p) for p in points]
        legs.append(leg)
        pos = end
    return legs


def read_paths(file, settings, methods, lazy):
    # A mapping lets us bound every read to its declared stream and verify
    # checksums without copying the (potentially multi-GB) binary section.
    data = memoryview(mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ))[file.tell():]
    if len(data) < _COUNT.size:
        raise ValueError("Missing trajectory section")
    count, = _COUNT.unpack_from(data)
    streams = _Streams(settings, methods, count)
    paths = []
    pos = _COUNT.size
    for _ in range(count):
        if len(data) - pos < _STREAM.size:
            raise ValueError("Truncated trajectory stream header")
        slot, mhz, size, checksum = _STREAM.unpack_from(data, pos)
        streams.check(slot, mhz)
        pos += _STREAM.size
        if size > len(data) - pos:
            raise ValueError("Truncated trajectory stream")
        stream = data[pos:pos+size]
        if crc32(stream) != checksum:
            raise ValueError("Invalid trajectory stream checksum")
        paths.append(dict(method=streams.methods[slot], mhz=mhz, legs=_read_legs(stream, lazy)))
        pos += size
    if pos != len(data):
        raise ValueError("Unexpected data after raytrace")
    if not any(stream["legs"] for stream in paths):
        raise ValueError("Map has no ray legs")
    return paths


def _packed_points(points):
    if isinstance(points, _Points):
        yield points.data
        return
    block = bytearray()
    for point in points:
        if (not isinstance(point, (list, tuple)) or len(point) != 3
                or not all(_number(v) for v in point)):
            raise ValueError("Expected a finite ECEF trajectory triple")
        x, y, z = map(float, point)
        if not isfinite(x*x + y*y + z*z):
            raise ValueError("Invalid trajectory coordinate")
        block.extend(_XYZ.pack(x, y, z))
        if len(block) >= 1024 * _XYZ.size:
            yield block
            block.clear()
    if block:
        yield block


def _records(legs):
    for i, leg in enumerate(legs):
        _check_leg(leg, legs, i)
        header = leg.copy()
        points = header.pop("points", None)
        # Per-point values live in the gzip member, outside the 4 KiB leg
        # header, so adding samples does not change the trajectory checksum.
        header.pop("ionosphere", None)
        if not isinstance(points, (list, tuple, _Points)) or len(points) != leg["count"]:
            raise ValueError(f"Trajectory point count mismatch at leg {i}")
        if isinstance(leg, _Leg) and _parse(leg.original.decode("utf-8")) == header:
            raw = leg.original
        else:
            raw = _encode(header)
        if len(raw) > _MAX_HEADER:
            raise ValueError("Trajectory header exceeds 4096 bytes")
        yield _SIZE.pack(len(raw)) + raw
        yield from _packed_points(points)


def path_metadata(paths):
    """Derive slot IDs and optional per-leg sample arrays from the ray streams."""
    methods = []
    samples = []
    has_legs = has_samples = False
    for archive in paths:
        _fields(archive, "trajectory stream", numbers="mhz")
        method = archive.get("method")
        _method(method)
        if method not in methods:
            methods.append(method)
        row = []
        for leg in _array(archive.get("legs"), "legs"):
            _fields(leg, "leg", counts="count")
            has_legs = True
            if "ionosphere" in leg:
                check_samples(leg["ionosphere"], leg["count"])
                has_samples = True
            row.append(leg.get("ionosphere"))
        samples.append(row)
    if not has_legs:
        raise ValueError("Map has no ray legs")
    return methods, samples if has_samples else None


def attach_samples(paths, samples):
    """Restore the stream/leg/vertex correspondence without guessing missing data."""
    _array(samples, "path_samples", len(paths))
    for archive, row in zip(paths, samples):
        legs = archive["legs"]
        _array(row, "path_samples row", len(legs))
        for leg, values in zip(legs, row):
            if values is not None:
                check_samples(values, leg["count"])
                leg["ionosphere"] = values


def write_paths(file, settings, methods, paths):
    streams = _Streams(settings, methods, len(paths))
    file.write(_COUNT.pack(len(paths)))
    for archive in paths:
        slot = streams.methods.index(archive["method"])
        mhz = archive["mhz"]
        streams.check(slot, mhz)
        # Backfill length and checksum in the temporary export. Never buffer
        # all the rays for one carrier just to calculate its stream header.
        start = file.tell()
        file.write(bytes(_STREAM.size))
        checksum = 0
        for block in _records(archive["legs"]):
            checksum = crc32(block, checksum)
            file.write(block)
        end = file.tell()
        file.seek(start)
        file.write(_STREAM.pack(slot, mhz, end - start - _STREAM.size, checksum))
        file.seek(end)
