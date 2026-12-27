"""One-hop scalar or magneto-ionic rays using native PHaRLAP."""
from math import atan2, ceil, cos, degrees, hypot, radians, sin

import numpy as np

from pytrazers import EARTH_KM as R, Leg, SolverSpec

from .native import Native
from .volume import finish_leg, origin, sample, volume_leg

GEOMETRIES = ("section", "sweep", "volume")


def launch_plane(shot):
    up = np.array(shot.start) / hypot(*shot.start)
    lon = atan2(up[1], up[0])
    east = np.array([-sin(lon), cos(lon), 0.])
    north = np.cross(up, east)
    x, y = east @ shot.direction, north @ shot.direction
    horizontal = hypot(x, y)
    elevation = degrees(atan2(up @ shot.direction, horizontal))
    # Suppress roundoff in the common bearing of an elevation fan.
    bearing = round(degrees(atan2(x, y)), 9) % 360 if horizontal > 1e-12 else 0.
    along = cos(radians(bearing))*north + sin(radians(bearing))*east
    return bearing, elevation, up, along


def section(medium, up, along):
    """Sample height profiles along the great circle, one row per range."""
    dr = 50.
    angles = np.arange(201) * dr/R
    columns = np.cos(angles[:, None])*up + np.sin(angles[:, None])*along
    intervals = min(2000, max(3, ceil(medium.top_km / 4)))
    heights = np.linspace(0., medium.top_km, intervals + 1)
    points = columns[:, None, :] * (R + heights[:, None])
    ne = np.asarray(medium.ne_batch(points.reshape(-1, 3))).reshape(points.shape[:2])
    # Never pass missing samples to PHaRLAP or extrapolate through a gap.
    invalid = np.flatnonzero(~np.isfinite(ne).all(axis=1))
    if invalid.size:
        ne = ne[:invalid[0]]
    return (np.ascontiguousarray(ne * 1e-6, dtype=float), heights[1], dr), bool(invalid.size)


def leg(shot, up, along, info, samples, top, paths, truncated):
    label, final_elev = info
    stop = {1: "ground", 0: "unsupported", -2: "escape",
            -3: "missing" if truncated else "limit", -5: "limit", -6: "limit"}
    if (label not in stop or len(samples) < 2 or not np.isfinite(samples).all()
            or (label == 1 and len(samples) < 3)):
        return Leg("numerical", shot.start, shot.direction)

    # Columns are ground range, height, geometric, group and phase distance.
    if label == -2 and samples[-2, 1] < top < samples[-1, 1]:
        a, b = samples[-2:]
        samples[-1] = a + (b-a) * ((top-a[1]) / (b[1]-a[1]))
    if label == 1:
        samples[-1, 1] = 0.
    distance, _, length, group, phase = samples[-1]
    theta = samples[:, :1] / R
    points = (R + samples[:, 1:2]) * (np.cos(theta)*up + np.sin(theta)*along)
    peak = samples[:, 1].argmax()
    end = points[-1]
    if label == 1 and np.isfinite(final_elev):
        # PHaRLAP measures arrival elevation looking back toward the source.
        angle = distance/R
        tangent = cos(angle)*along - sin(angle)*up
        el = radians(abs(final_elev))
        direction = cos(el)*tangent - sin(el)*end/R
    else:
        direction = end - points[-2]
    norm = hypot(*direction)
    if not norm or distance < 0 or min(length, group, phase) <= 0:
        return Leg("numerical", shot.start, shot.direction)

    return finish_leg(stop[label], points, direction, peak, length, group, phase,
                      distance, paths)


class Solver:
    spec = SolverSpec("org.pytrazers.pharlap-matlab", "PHaRLAP native scalar", "0.1.0",
                      GEOMETRIES)

    def prepare(self, run):
        self.medium = run.medium
        self.native = Native()
        self.resident = None
        self.planar = run.geometry != "volume"
        self.magnetic = "O" in self.spec.modes
        self.gaps = None

    def trace(self, batch):
        tolerance = min(.01, max(1e-12, batch.tolerance))
        step_km = min(100., max(1., batch.step_km))
        if self.planar and not self.magnetic:
            return self.sections(batch, tolerance, step_km)
        return self.volume(batch, tolerance, step_km)

    def sections(self, batch, tolerance, step_km):
        results = [None] * len(batch.launches)
        fans = {}
        for i, shot in enumerate(batch.launches):
            bearing, elev, up, along = launch_plane(shot)
            if shot.mode != "scalar" or abs(hypot(*shot.start)-R) > 1e-6 or elev < 0:
                results[i] = Leg("unsupported", shot.start, shot.direction)
                continue
            key = (shot.start, bearing)
            _, _, fan = fans.setdefault(key, (up, along, []))
            fan.append((i, elev))

        for key, (up, along, fan) in fans.items():
            _, bearing = key
            if self.resident != key:
                self.grid, self.truncated = section(self.medium, up, along)
                self.resident = key
            if self.grid[0].shape[0] < 4:
                for i, _ in fan:
                    shot = batch.launches[i]
                    results[i] = Leg("missing", shot.start, shot.direction)
                continue

            # Bound the two 20,000-point native work arrays per ray.
            for first in range(0, len(fan), 64):
                chunk = fan[first:first+64]
                elevs = [elev for _, elev in chunk]
                rays = self.native.trace(self.grid, elevs, bearing, batch.mhz, tolerance, step_km)
                for (i, _), (info, path) in zip(chunk, rays, strict=True):
                    results[i] = leg(batch.launches[i], up, along, info, path,
                                     self.medium.top_km, batch.paths, self.truncated)
        return results

    def volume(self, batch, tolerance, step_km):
        results = [None] * len(batch.launches)
        fans = {}
        for i, shot in enumerate(batch.launches):
            bearing, elev, up, along = launch_plane(shot)
            # Trayzers sends a single scalar launch when the field is zero.
            if (shot.mode != "scalar" and shot.mode not in self.spec.modes) or elev < -1e-9:
                results[i] = Leg("unsupported", shot.start, shot.direction)
                continue
            mode = {"scalar": 0, "O": 1, "X": -1}[shot.mode]
            plane = (up, along) if self.planar else None
            fans.setdefault((shot.start, mode), []).append((i, (max(elev, 0.), bearing), plane))

        if fans and self.gaps is None:
            density, field, gaps = sample(self.medium, self.magnetic)
            self.native.load_volume(density, field, self.medium.top_km)
            self.zero_field = not field.any()
            self.gaps = gaps

        for (start, mode), fan in fans.items():
            for first in range(0, len(fan), 64):
                chunk = fan[first:first+64]
                angles = [angle for _, angle, _ in chunk]
                rays = self.native.trace_volume(origin(start), angles, 0 if self.zero_field else mode,
                                                batch.mhz, tolerance, step_km)
                for (i, _, plane), (label, state) in zip(chunk, rays, strict=True):
                    results[i] = volume_leg(batch.launches[i], label, state, self.medium.top_km,
                                            self.gaps, plane, batch.paths)
        return results


class MagneticSolver(Solver):
    spec = SolverSpec("org.pytrazers.pharlap-matlab-3d", "PHaRLAP native O/X", "0.1.0",
                      GEOMETRIES, ("O", "X"))
