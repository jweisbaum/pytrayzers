"""Validate slice rays, geographic trajectory context and ionosphere samples."""
from datetime import datetime
import json
from math import isfinite, radians, tau
import re
from sys import float_info

from . import EARTH_KM


_BUILTINS = tuple("ABCDEFGHIJKLMNOP")


def _object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field in raytrace")
    return obj


def _float(text):
    value = float(text)
    if not isfinite(value):
        raise ValueError("Non-finite number in raytrace JSON")
    return value


def _parse(text):
    try:
        return json.loads(text, object_pairs_hook=_object, parse_float=_float, parse_constant=_float)
    except RecursionError as exc:
        raise ValueError("Raytrace JSON nested too deeply") from exc


def _number(x):
    return type(x) in (float, int) and abs(x) <= float_info.max


def _uint(x):
    return type(x) is int and 0 <= x < 2**64


def _fields(obj, name, *, numbers="", counts="", flags="", strings="", optional=""):
    if not isinstance(obj, dict):
        raise ValueError(f"{name}: expected an object")
    for key in numbers.split():
        if not _number(obj.get(key)):
            raise ValueError(f"{name}.{key}: expected a finite number")
    for key in optional.split():
        if obj.get(key) is not None and not _number(obj[key]):
            raise ValueError(f"{name}.{key}: expected a finite number or null")
    for key in counts.split():
        if not _uint(obj.get(key)):
            raise ValueError(f"{name}.{key}: expected an unsigned integer")
    for key in flags.split():
        if type(obj.get(key)) is not bool:
            raise ValueError(f"{name}.{key}: expected a boolean")
    for key in strings.split():
        if not isinstance(obj.get(key), str):
            raise ValueError(f"{name}.{key}: expected a string")


def _array(value, name, length=None):
    if not isinstance(value, list):
        raise ValueError(f"{name}: expected an array")
    if length is not None and len(value) != length:
        raise ValueError(f"{name}: expected {length} items, got {len(value)}")
    return value


def _center(value):
    for s, limit in zip(_array(value, "center", 2), (90, 180)):
        if (not isinstance(s, str) or not re.fullmatch(r"[+\-0-9.eE]+", s)
                or not -limit <= float(s) <= limit):
            raise ValueError("Invalid center, expected latitude and longitude as decimal strings")


def _method(value):
    if value in _BUILTINS:
        return value
    if isinstance(value, dict) and value.keys() == {"External"}:
        key, split = _array(value["External"], "External", 2)
        if _uint(key) and type(split) is bool:
            return key, split
    raise ValueError("Expected a method A–P or an External [key, split] pair")


def _route(route):
    _fields(route, "off_gc", numbers="threshold_km initial_span_deg max_span_deg az_step_deg",
            counts="max_extra", flags="adaptive")
    if route.get("policy") not in ("Automatic", "OffGreatCircleOnly", "GreatCircleOnly"):
        raise ValueError("Invalid off_gc.policy")


def _options(o):
    _fields(o, "options", flags="ensemble terrain", counts="max_hops max_seeds max_legs",
            numbers="mhz power_w min_deg max_deg step_deg search_min_deg search_max_deg "
                    "search_step_deg step_km tolerance miss_km width_km bandwidth_hz branch_floor")
    if o.get("mode") not in ("Fan", "Homing", "Ranges"):
        raise ValueError("Invalid options.mode")
    if o.get("soil") not in ("Combined", "LandSea"):
        raise ValueError("Invalid options.soil")
    if o.get("source_id") is not None and not isinstance(o["source_id"], str):
        raise ValueError("Invalid options.source_id")
    _route(o.get("off_gc"))
    ranges = o.get("ranges")
    _fields(ranges, "options.ranges", numbers="start_mhz stop_mhz step_mhz max_w required_snr_db",
            counts="target_pct")
    if ranges["target_pct"] > 255:
        raise ValueError("Invalid options.ranges.target_pct")
    method = _method(o.get("method"))
    return _BUILTINS if o["ensemble"] else (method,)


def _report(report):
    _fields(report, "report", counts="best_index")
    samples = _array(report.get("samples"), "report.samples")
    best = report["best_index"]
    if best >= len(samples):
        raise ValueError("Invalid report.best_index")
    for i, sample in enumerate(samples):
        _fields(sample, "sample", numbers="mhz")
        link = sample.get("link")
        if isinstance(link, dict) and link.keys() == {"Ok"}:
            _fields(link["Ok"], "link.Ok", numbers="snr_db reliability", optional="min_w")
        elif (i == best or not isinstance(link, dict) or link.keys() != {"Err"}
              or not isinstance(link["Err"], str)):
            raise ValueError(f"Invalid homing range link at sample {i}")


def _metrics(ray):
    if ray.get("mode") not in ("Scalar", "O", "X"):
        raise ValueError("Invalid ray.mode")
    metrics = ray.get("metrics")
    _fields(metrics, "metrics", numbers="elevation_deg", counts="hop",
            optional="launch_az_deg surface_km signal_dbm loss_db absorption_db delay_ms")
    if metrics.get("arrival_hop") is not None and not _uint(metrics["arrival_hop"]):
        raise ValueError("Invalid metrics.arrival_hop")
    for flag in ("escaped", "unreported_mode"):
        if type(metrics.get(flag, False)) is not bool:
            raise ValueError(f"Invalid metrics.{flag}")
    return metrics


def check_samples(samples, count):
    if not isinstance(samples, dict) or not samples or samples.keys() - {"ne_m3", "field_t"}:
        raise ValueError("Expected ionosphere.ne_m3 or ionosphere.field_t arrays")
    if "ne_m3" in samples:
        for ne in _array(samples["ne_m3"], "ionosphere.ne_m3", count):
            if ne is not None and (not _number(ne) or ne < 0):
                raise ValueError("Expected nonnegative electron density or null")
    if "field_t" in samples:
        for vector in _array(samples["field_t"], "ionosphere.field_t", count):
            if vector is not None and (not isinstance(vector, (list, tuple))
                                       or len(vector) != 3 or not all(map(_number, vector))):
                raise ValueError("Expected a finite ECEF magnetic field triple or null")


def _ray(ray):
    _fields(ray, "ray", strings="label")
    _metrics(ray)
    for point in _array(ray.get("points"), "ray.points"):
        _fields(point, "point", numbers="distance_km height_km cross_km")
    if "ionosphere" in ray:
        check_samples(ray["ionosphere"], len(ray["points"]))


def _slice(run):
    _fields(run, "Slice", flags="from_b")
    if "paths" in run:
        raise ValueError("Only maps can have a trajectory section")
    section = run.get("section")
    _fields(section, "section", numbers="az_deg max_km")
    _center(section.get("center"))
    if not 0 <= section["az_deg"] <= 360 or not 0 < section["max_km"] <= tau * EARTH_KM:
        raise ValueError("Invalid slice azimuth or distance")
    methods = set(_options(run.get("options")))
    for failure in _array(run.get("failures"), "failures"):
        method, message = _array(failure, "failure", 2)
        _method(method)
        if not isinstance(message, str):
            raise ValueError("Invalid failure message")
    layers = _array(run.get("layers"), "layers")
    if not layers:
        raise ValueError("Missing raytrace layers")
    for layer in layers:
        _fields(layer, "layer", strings="name details", flags="enabled from_b",
                numbers="peak_km", optional="peak_cross_km")
        _fields(layer.get("id"), "layer.id")
        method = _method(layer["id"].get("method"))
        if method not in methods:
            raise ValueError("Unexpected or duplicate layer method")
        methods.remove(method)
        if (layer["from_b"] != run["from_b"] or layer["peak_km"] < 0
                or (layer.get("peak_cross_km") or 0) < 0):
            raise ValueError("Invalid layer direction or peak")
        utc = layer.get("utc")
        if utc is not None and (type(utc) is not int or not -2**63 <= utc < 2**63):
            raise ValueError("Invalid layer.utc")
        if not all(_uint(v) and v <= 255 for v in _array(layer.get("color"), "color", 4)):
            raise ValueError("Invalid layer color")
        report = layer.get("report")
        if (run["options"]["mode"] == "Ranges") != (report is not None):
            raise ValueError("Expected a report only for homing ranges")
        if report is not None:
            _report(report)
        for ray in _array(layer.get("rays"), "layer.rays"):
            _ray(ray)
    if not any(layer["rays"] for layer in layers):
        raise ValueError("Slice has no rays")


def _timestamp(utc):
    if not isinstance(utc, str) or not re.fullmatch(
            r"\d{4}-\d\d-\d\d[Tt ]\d\d:\d\d:\d\d(?:\.\d+)?(?:[Zz]|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
            utc, re.ASCII):
        raise ValueError("Expected a map timestamp with a UTC offset")
    # Chrono supports leap seconds and nanoseconds, even on Python 3.10.
    datetime.fromisoformat(utc[:17] + ("59" if utc[17:19] == "60" else utc[17:19]))


def _map(value):
    run, utc = _array(value, "Map", 2)
    _timestamp(utc)
    _fields(run, "Map", strings="caption", numbers="radius_deg")
    _center(run.get("center"))
    if not all(isinstance(w, str) for w in _array(run.get("warnings"), "warnings")):
        raise ValueError("Invalid map warnings")
    s = run.get("settings")
    _fields(s, "settings", counts="launch_bearings",
            flags="long_path adaptive_launches refine best_frequency", numbers="reverse_w")
    _route(s.get("off_gc"))
    options = s.get("options")
    methods = set(_options(options))
    if (s.get("geometry") not in ("Sweep", "Volume")
            or s.get("sweep") not in ("Off", "HfBands", "Custom")
            or (s["geometry"] == "Sweep" and s["off_gc"]["policy"] == "OffGreatCircleOnly")):
        raise ValueError("Invalid map geometry, sweep or route")
    if not 0 <= run["radius_deg"] <= 180 or radians(run["radius_deg"]) * EARTH_KM < 1:
        raise ValueError("Invalid map radius")
    if (options["ensemble"] or options["method"] not in ("F", "J")) and not (
            4 <= s["launch_bearings"] <= 720 and 0 <= options["min_deg"] < options["max_deg"] <= 90
            and 0.5 <= options["step_deg"] <= 90):
        raise ValueError("Invalid map bearings or elevations")
    return methods


def validate(result):
    if isinstance(result, dict) and result.keys() == {"Slice"}:
        _slice(result["Slice"])
    elif isinstance(result, dict) and result.keys() == {"Map"}:
        return _map(result["Map"])
    else:
        raise ValueError("Expected one Trayzers Slice or Map result")
