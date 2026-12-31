"""Development checks for protocols 1 and 2, matching Trayzers' python/worker.rs."""
from copy import copy
from itertools import islice
from math import hypot, isfinite
from struct import Struct, error as StructError

from . import EARTH_KM, Leg
from .worker import LEG, STOPS, XYZ


def check_spec(spec):
    for key in ("id", "name", "version"):
        value = spec.get(key)
        if not isinstance(value, str) or (key != "version" and not value.strip()):
            raise ValueError(f"spec.{key}: expected a string (nonblank ID and name), got {value!r}")
    for key, choices in (("geometries", ("section", "sweep", "volume")),
                         ("backends", ("cpu", "gpu"))):
        values = spec.get(key)
        if not isinstance(values, list) or not values or any(v not in choices for v in values):
            raise ValueError(f"spec.{key}: expected a nonempty list drawn from {choices}, got {values!r}")
    fields = spec.get("shared_fields", [])
    if (not isinstance(fields, list) or any(k not in ("ne", "field") for k in fields)
            or len(fields) != len(set(fields))):
        raise ValueError("spec.shared_fields: expected unique entries from ne and field")
    if spec.get("modes") not in (["scalar"], ["O", "X"], ["X", "O"]):
        raise ValueError(f"spec.modes: expected scalar or paired O and X, got {spec.get('modes')!r}")


# Check Python types before packing. The binary header loses the boundaries
# between vectors, so e.g. a two-component end and four-component direction
# could otherwise appear valid. Use the encoder's own numeric conversions.
_DOUBLE = Struct("<d")
_DISTANCES = ("range_km", "length_km", "group_km", "phase_km")
_OPTIONAL = ("absorption_db", "spreading_km")


def _packable(field, value, fmt):
    try:
        if fmt is XYZ:
            fmt.pack(*value)
        else:
            fmt.pack(value)
    except (TypeError, ValueError, OverflowError, StructError) as exc:
        expected = "three numbers" if fmt is XYZ else "a number"
        raise TypeError(f"{field}: expected {expected}, got {value!r}") from exc


def _path(points, field):
    try:
        iterator = iter(points)
    except TypeError as exc:
        raise TypeError(f"{field}: expected an iterable of ECEF triples, got {points!r}") from exc
    for j, point in enumerate(iterator):
        _packable(f"{field}[{j}]", point, XYZ)
        yield point


def checked_results(results, batch):
    """Check the SDK return type without consuming one-shot paths twice."""
    n = len(batch.launches)
    try:
        iterator = iter(results)
    except TypeError as exc:
        raise TypeError(f"trace(): expected an iterable of Leg objects, got {type(results).__name__}") from exc
    legs = list(islice(iterator, n + 1))
    if len(legs) != n:
        got = str(len(legs)) if len(legs) < n else f"at least {n + 1}"
        unit = "leg" if n == 1 else "legs"
        raise ValueError(f"trace(): expected {n} {unit} in launch order, got {got}")
    for i, leg in enumerate(legs):
        shot = batch.launches[i]
        label = f"launch[{i}] ({shot.mode}, hop {shot.hop}) leg[{i}]"
        if not isinstance(leg, Leg):
            raise TypeError(f"{label}: expected Leg, got {type(leg).__name__}")
        if not isinstance(leg.stop, str) or leg.stop not in STOPS:
            raise ValueError(f"{label}.stop: expected one of {STOPS}, got {leg.stop!r}")
        for name in ("end", "direction", "apex"):
            v = getattr(leg, name)
            if name != "apex" or v is not None:
                _packable(f"{label}.{name}", v, XYZ)
        for name in _DISTANCES + _OPTIONAL:
            v = getattr(leg, name)
            if v is not None or name not in _OPTIONAL:
                _packable(f"{label}.{name}", v, _DOUBLE)
        checked = copy(leg)
        checked.path = _path(leg.path, f"{label}.path")
        yield checked


def _finite(name, values):
    for i, value in enumerate(values):
        if not isfinite(value):
            raise ValueError(f"{name}[{i}]: expected a finite number, got {value}")


def _position(name, point):
    _finite(name, point)
    radius = hypot(*point)
    if not 1 <= radius < 1e6:
        raise ValueError(f"{name}: expected ECEF km with radius in [1, 1000000), got {radius:g}")
    return radius


def decode(buf, size, launches, paths):
    """Read the actual serialized records and apply the app's acceptance checks."""
    pos = 0
    if not 0 <= size <= len(buf):
        raise ValueError(f"Invalid result size {size} for {len(buf)} byte buffer")
    for i, shot in enumerate(launches):
        label = f"launch[{i}] ({shot.mode}, hop {shot.hop}) leg[{i}]"
        if pos + LEG.size > size:
            raise ValueError(f"{label}: truncated header at byte {pos}")
        code, count, *data = LEG.unpack_from(buf, pos)
        pos += LEG.size
        if code >= len(STOPS):
            raise ValueError(f"{label}.stop: unknown stop code {code}")
        if pos + count * XYZ.size > size:
            raise ValueError(f"{label}.path: truncated record, expected {count} vertices")
        stop = STOPS[code]
        end, direction, apex = data[:3], data[3:6], data[6:9]
        radius = _position(f"{label}.end", end)
        _finite(f"{label}.direction", direction)
        norm = hypot(*direction)
        if abs(norm - 1) > 1e-5:
            raise ValueError(f"{label}.direction: expected a unit vector, got norm {norm:g}")
        _position(f"{label}.apex", apex)
        fields = dict(zip(_DISTANCES + _OPTIONAL, data[9:], strict=True))
        for name, v in fields.items():
            if not isfinite(v):
                raise ValueError(f"{label}.{name}: expected a finite number, got {v}")
            if name in _OPTIONAL and v == -1:
                fields[name] = None
                continue  # None on the wire
            if name == "spreading_km" or (stop == "ground" and name in _DISTANCES[1:]):
                if v <= 0:
                    raise ValueError(f"{label}.{name}: expected a positive number, got {v}")
            elif name in ("range_km", "length_km", "absorption_db") and v < 0:
                raise ValueError(f"{label}.{name}: expected a nonnegative number, got {v}")
        if stop == "ground":
            if abs(radius - EARTH_KM) > .01:
                raise ValueError(f"{label}.end: expected ground radius {EARTH_KM} +/- 0.01 km, got {radius}")
            if sum(d*x for d, x in zip(direction, end)) > 1e-5:
                raise ValueError(f"{label}.direction: ground arrival must point along travel toward Earth")
            if paths and not count:
                raise ValueError(f"{label}.path: expected at least one vertex for ground with paths=True")
        vertices = tuple(XYZ.iter_unpack(buf[pos:pos + count * XYZ.size]))
        for j, vertex in enumerate(vertices):
            _position(f"{label}.path[{j}]", vertex)
        pos += count * XYZ.size
        yield Leg(stop, tuple(end), tuple(direction), apex=tuple(apex), path=vertices, **fields)
    if pos != size:
        raise ValueError(f"Unexpected trailing result data ({size - pos} bytes)")
