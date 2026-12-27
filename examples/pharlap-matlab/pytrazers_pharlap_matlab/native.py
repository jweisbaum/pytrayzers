"""Python interface to the locally linked PHaRLAP 4.7.4 spherical solver."""
import ctypes as ct
from pathlib import Path
import platform
import threading

import numpy as np

from pytrazers import EARTH_KM

from .volume import LON_MIN, LON_MAX


def platform_dir():
    host = platform.system(), platform.machine()
    tags = {("Darwin", "x86_64"): "maci", ("Darwin", "arm64"): "maca",
            ("Linux", "x86_64"): "linux"}
    if host not in tags:
        raise RuntimeError("PHaRLAP example requires macOS or x86-64 Linux (including WSL)")
    return tags[host]


def library_path():
    tag = platform_dir()
    suffix = "so" if tag == "linux" else "dylib"
    return Path.home() / ".local/lib/pytrazers" / f"pharlap-4.7.4-{tag}.{suffix}"


# PHaRLAP's header defines one shared section. The Fortran routine parallelizes
# the rays within a call, but concurrent calls would overwrite the section.
_lock = threading.Lock()


class Native:
    def __init__(self):
        path = library_path()
        try:
            lib = ct.CDLL(str(path))
            self._trace = lib.trace_section
            self._size = lib.volume_bytes
            self._load = lib.load_volume
            self._volume = lib.trace_volume
        except (OSError, AttributeError) as exc:
            raise RuntimeError(
                f"Could not load {path}. Run python -m pytrazers_pharlap_matlab.build "
                f"/path/to/pharlap_4.7.4 with this interpreter. {exc}") from exc
        ints = np.ctypeslib.ndpointer(np.intc, flags="C_CONTIGUOUS")
        doubles = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
        i, d = ct.c_int, ct.c_double
        self._trace.argtypes = [i, i, doubles, d, d, i, doubles, d, d, d, d, d,
                                ints, doubles, ints, doubles, doubles]
        self._trace.restype = i
        buffer = np.ctypeslib.ndpointer(np.uint8, flags="C_CONTIGUOUS")
        self._size.restype = ct.c_size_t
        self._load.argtypes = [buffer, i, i, i, i, d, d, d, doubles, doubles]
        self._volume.argtypes = [buffer, d, d, d, i, doubles, i, d, d, d, d,
                                 ints, ints, doubles, doubles]

    def trace(self, section, elevations, bearing, mhz, tolerance, step_km):
        density, dh, dr = section
        n = len(elevations)
        labels = np.zeros(n, dtype=np.intc)
        counts = np.zeros(n, dtype=np.intc)
        arrival = np.empty(n)
        # 4.7.4 reserves nine values per point, with ray index varying fastest.
        paths = np.empty((20_000, 9, n))
        with _lock:
            status = self._trace(
                *density.shape, density, dh, dr, n, np.asarray(elevations, dtype=float),
                bearing, mhz, tolerance, step_km, EARTH_KM,
                labels, arrival, counts, paths, np.empty_like(paths))
        if status or np.any((counts < 0) | (counts > len(paths))):
            raise RuntimeError("Invalid PHaRLAP section, fan size or path length")

        for k, count in enumerate(counts):
            # Range, height, geometric distance, group distance and phase path.
            yield (labels[k], arrival[k]), paths[:count, [0, 1, 4, 2, 3], k]

    def load_volume(self, density, field, top):
        nz, nx, ny = density.shape
        if field.shape[1:] != (nx, ny, 3):
            raise ValueError("Inconsistent PHaRLAP density and magnetic grids")
        self.data = np.zeros(self._size(), dtype=np.uint8)
        if self._load(self.data, nz, ny, nx, len(field), top, LON_MIN, LON_MAX, density, field):
            raise ValueError("Invalid PHaRLAP volume dimensions")

    def trace_volume(self, origin, angles, mode, mhz, tolerance, step_km):
        n = len(angles)
        angles = np.ascontiguousarray(np.transpose(angles), dtype=float)
        if angles.shape != (2, n):
            raise ValueError("Expected one elevation and bearing per ray")
        labels = np.zeros(n, dtype=np.intc)
        counts = np.zeros(n, dtype=np.intc)
        states = np.empty((20_000, 12, n))
        with _lock:
            status = self._volume(
                self.data, *origin, n, angles, mode, mhz, tolerance, step_km, EARTH_KM,
                labels, counts, np.empty((20_000, 19, n)), states)
        if status or np.any((counts < 0) | (counts > len(states))):
            raise RuntimeError("Invalid PHaRLAP volume fan or path length")
        for k, count in enumerate(counts):
            # Position (m), wave normal, group, geometric and phase lengths (m).
            yield labels[k], states[:count, :9, k].copy()
