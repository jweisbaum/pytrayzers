"""Global spherical PHaRLAP grids and conversion of 3D ray states to ECEF km."""
from math import atan2, ceil, degrees, hypot

import numpy as np

from pytrazers import EARTH_KM as R, Leg

# PHaRLAP uses east longitudes in [0, 360) on a global grid. Give its
# interpolator two extra columns on each side of the Greenwich meridian.
LON_MIN, LON_MAX = -10., 370.


def origin(start):
    x, y, z = start
    return (degrees(atan2(z, hypot(x, y))), degrees(atan2(y, x)),
            max(0., hypot(*start)-R))


def sample(medium, magnetic):
    """Sample a single volume for all bearings, hops and frequencies of a run."""
    top = medium.top_km
    lat = np.deg2rad(np.linspace(-90, 90, 37))
    lon = np.deg2rad(np.linspace(LON_MIN, LON_MAX, 77))[:, None]
    up = np.stack((np.cos(lon)*np.cos(lat), np.sin(lon)*np.cos(lat),
                   np.broadcast_to(np.sin(lat), (len(lon), len(lat)))), axis=-1)

    def grid(count, query, components=()):
        values = np.empty((count, *up.shape[:2], *components))
        heights = np.linspace(0., top, count)
        # Limit scratch space for the worker and Python sequence conversions.
        for i in range(0, count, 16):
            out = values[i:i+16]
            radii = R + heights[i:i+16, None, None, None]
            data = query((radii * up).reshape(-1, 3))
            out[:] = np.asarray(data).reshape(out.shape)
        return values

    density = grid(min(401, max(4, ceil(top/4)+1)), medium.ne_batch)
    density *= 1e-6
    if magnetic:
        field = grid(min(201, max(4, ceil(top/20)+1)), medium.field_batch, (3,))
    else:
        field = np.zeros((4, *up.shape[:2], 3))
    # Leave complete regions usable on a partially covered map. Never pass
    # NaNs into the Fortran integrator. Check affected cells along each path.
    gaps = []
    for data in (density, field):
        bad = ~np.isfinite(data)
        if bad.any():
            data[bad] = 0.
            if bad.ndim == 4:
                bad = bad.any(axis=-1)
            # A cell is unusable if any of its eight corners is missing.
            for axis in range(3):
                a = np.moveaxis(bad, axis, 0)
                bad = np.moveaxis(a[:-1] | a[1:], 0, axis)
            gaps.append(bad)
    return density, field, gaps


def crosses_gap(points, radii, top, gaps):
    lon = np.rad2deg(np.arctan2(points[:, 1], points[:, 0])) % 360
    lat = np.arcsin(np.clip(points[:, 2]/radii, -1., 1.))
    cell = np.column_stack(((radii-R)/top, (lon-LON_MIN)/(LON_MAX-LON_MIN), .5+lat/np.pi))
    for mask in gaps:
        size = np.array(mask.shape)
        k, j, i = np.clip((cell*size).astype(int), 0, size-1).T
        if mask[k, j, i].any():
            return True
    return False


def volume_leg(shot, label, state, top, gaps, plane, paths):
    stop = {1: "ground", -2: "escape", -3: "limit", -4: "limit"}.get(label)
    if not stop or len(state) < 2 or not np.isfinite(state).all():
        return Leg("numerical", shot.start, shot.direction)

    state[:, :3] *= .001
    state[:, 6:] *= .001
    points = state[:, :3]
    radii = np.linalg.norm(points, axis=1)
    if stop == "escape" and radii[-2] < R + top < radii[-1]:
        t = (R + top - radii[-2]) / (radii[-1] - radii[-2])
        state[-1] = state[-2] + t*(state[-1] - state[-2])
        radii[-1] = R + top
    if stop == "ground":
        radii[-1] = R
    if gaps and crosses_gap(points, radii, top, gaps):
        return Leg("missing", shot.start, shot.direction)

    direction = state[-1, 3:6]
    if plane is not None:
        # For a magnetic section report the projection of each O/X track
        # onto the launch great circle, keeping the native heights and delays.
        normal = np.cross(*plane)
        points -= (points @ normal)[:, None] * normal
        direction -= (direction @ normal)*normal
    norms = np.linalg.norm(points, axis=1)
    if norms.min() <= 0 or hypot(*direction) == 0:
        return Leg("numerical", shot.start, shot.direction)
    unit = points/norms[:, None]
    points[:] = unit*radii[:, None]
    chords = np.linalg.norm(np.diff(unit, axis=0), axis=1)
    distance = 2*R*np.arcsin(np.minimum(1., chords/2)).sum()
    group, length, phase = state[-1, 6:]
    if min(length, group, phase) <= 0 or (stop == "ground" and
            (len(points) < 3 or direction @ points[-1] > 0)):
        return Leg("numerical", shot.start, shot.direction)
    return finish_leg(stop, points, direction, radii.argmax(), length, group, phase,
                      distance, paths)


def finish_leg(stop, points, direction, peak, length, group, phase, distance, paths):
    path = []
    if paths:
        # The worker budgets 1024 intermediate points per launch.
        keep = np.arange(1, len(points)-1)
        if len(keep) > 1024:
            keep = np.linspace(1, keep[-1], 1023, dtype=int)
            if 0 < peak < len(points)-1:
                keep = np.unique(np.append(keep, peak))
        path = points[keep].tolist()
    return Leg(stop, tuple(points[-1]), tuple(direction/hypot(*direction)), length,
               group, phase, distance, path, tuple(points[peak]))
