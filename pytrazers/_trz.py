"""Ray-only .trz exchange, including trajectories from Trayzers desktop maps."""
import gzip
import io
import json
from math import isnan
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import zlib

from ._trz_schema import _array, _method, _parse, check_samples, validate
from ._trz_paths import attach_samples, path_metadata, read_paths, write_paths

_MAGIC = b"TRAYRAY\x01"
_WITH_PATHS = b"TRAYRAY\x02"
_MAX_BYTES = 512 * 1024 * 1024
_LIMIT_ERROR = "Raytrace exceeds the 512 MiB uncompressed file limit"


def sample_ionosphere(medium, points) -> dict:
    """Sample the available medium channels at ECEF points in km, in order.

    Attach the returned dictionary to a ray or leg as 'ionosphere'. Electron
    density is in electrons/m³ and Earth-fixed magnetic vectors are in tesla.
    None and NaN samples become null without shifting the remaining samples.
    """
    points = list(points)
    samples = {}
    if hasattr(medium, "ne_batch"):
        samples["ne_m3"] = [None if v is None or isnan(v) else float(v)
                            for v in medium.ne_batch(points)]
    if hasattr(medium, "field_batch"):
        fields = []
        for vector in medium.field_batch(points):
            field = None if vector is None else list(map(float, vector))
            fields.append(None if field is None or any(map(isnan, field)) else field)
        samples["field_t"] = fields
    if samples:
        check_samples(samples, len(points))
    return samples


def _inflate(source):
    # gzip.GzipFile transparently joins members and accepts trailing padding.
    # Trayzers requires exactly one member including its checksum and trailer.
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS)
    payload = bytearray()
    while not decoder.eof:
        block = source.read(65536)
        if not block:
            raise ValueError("Truncated raytrace gzip data")
        try:
            payload.extend(decoder.decompress(block, _MAX_BYTES + 1 - len(payload)))
        except zlib.error as exc:
            raise ValueError(f"Invalid raytrace gzip data: {exc}") from exc
        if len(payload) > _MAX_BYTES:
            raise ValueError(_LIMIT_ERROR)
    # A read can extend past the gzip trailer into the v2 binary section.
    if decoder.unused_data:
        source.seek(-len(decoder.unused_data), os.SEEK_CUR)
    return payload.decode("utf-8")


def _context(run):
    # Retain launch settings and source references. Never copy desktop raster
    # rows, grid dimensions or their values into Python results or exports.
    context = {key: run[key] for key in ("center", "radius_deg", "caption", "warnings")}
    context["settings"] = {k: v for k, v in run["settings"].items()
                           if k not in ("columns", "ranges", "spacing_deg", "auto_grid")}
    return context


def _check_methods(methods, allowed):
    if not methods:
        raise ValueError("Missing trajectory methods")
    for method in methods:
        key = _method(method)
        if key not in allowed:
            raise ValueError("Unexpected or duplicate trajectory method")
        allowed.remove(key)


def read_trz(path, *, lazy=False) -> dict:
    """Read slice or geographic rays and their available ionosphere samples.

    Maps use {"Map": [run, utc]} with one run["paths"] entry per method and
    frequency. Ignore desktop rasters and reject files without rays. With
    lazy=True, ECEF points are read-only sequences backed by the input file.
    Keep the file unchanged while using these sequences.
    """
    with open(path, "rb") as source:
        magic = source.read(len(_MAGIC))
        if magic not in (_MAGIC, _WITH_PATHS):
            raise ValueError("Unknown raytrace format or version")
        result = _parse(_inflate(source))
        allowed = validate(result)
        if magic == _WITH_PATHS:
            if "Map" not in result:
                raise ValueError("Only maps can have a trajectory section")
            run, utc = result["Map"]
            if "paths" in run:
                raise ValueError("Unexpected paths inside compressed map data")
            if "method_ids" in run:
                methods = _array(run["method_ids"], "method_ids")
            else:
                # Trayzers indexes the binary streams by the method of each
                # raster row. Only its ID is needed to resolve that index.
                rows = _array(run.pop("methods", None), "methods")
                methods = [_array(row, "method row", 2)[0] for row in rows]
                del rows
            _check_methods(methods, allowed)
            context = _context(run)
            paths = read_paths(source, context["settings"], methods, lazy)
            if "path_samples" in run:
                attach_samples(paths, run["path_samples"])
            context["paths"] = paths
            return {"Map": [context, utc]}
        elif "Map" in result:
            raise ValueError("Raster-only maps contain no rays. Export a map with trajectories.")
        elif source.read(1):
            raise ValueError("Unexpected data after raytrace")
    return result


def _publish(path, write):
    # Finish the file in the destination directory before making it visible.
    # A hard link reserves a name atomically, even with concurrent exporters.
    temp = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temp:
            write(temp)
            temp.flush()
            os.fsync(temp.fileno())
        candidate = path
        n = 1
        while True:
            try:
                os.link(temp.name, candidate)
                return candidate
            except FileExistsError:
                n += 1
                candidate = path.with_name(f"{path.stem}-{n}{path.suffix}")
    finally:
        os.unlink(temp.name)


def write_trz(path, result: dict) -> Path:
    """Save ray paths, metrics and optional ionosphere samples without rasters.

    Ray-only maps can be reopened in Trayzers builds with Rays only support.
    Return the actual path, adding -2, -3, etc. to avoid overwrites.
    """
    allowed = validate(result)
    paths = []
    if "Map" in result:
        run, utc = result["Map"]
        paths = _array(run.get("paths", []), "paths")
        methods, samples = path_metadata(paths)
        _check_methods(methods, allowed)
        context = _context(run)
        context["method_ids"] = methods
        if samples is not None:
            context["path_samples"] = samples
        result = {"Map": [context, utc]}
    path = Path(path)
    if not path.suffix:
        path = path.with_suffix(".trz")

    def write(file):
        file.write(_WITH_PATHS if paths else _MAGIC)
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        remaining = _MAX_BYTES
        with gzip.GzipFile("", "wb", compresslevel=1, fileobj=file, mtime=0) as zipped:
            with io.BufferedWriter(zipped, 65536) as out:
                for chunk in encoder.iterencode(result):
                    data = chunk.encode("utf-8")
                    remaining -= len(data)
                    if remaining < 0:
                        raise ValueError(_LIMIT_ERROR)
                    out.write(data)
        if paths:
            write_paths(file, context["settings"], methods, paths)

    return _publish(path, write)
