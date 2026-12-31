"""Compile the SDK interpolation rules together with the solver, in this package only."""
from math import atan2, sqrt

import numba as nb
from numba.extending import register_jitable
import numpy as np

from pytrazers import EARTH_KM as R, Leg, grids

# Register helpers without replacing the Python functions or importing Numba in the SDK.
for helper in grids.INTERPOLATION_FUNCTIONS:
    register_jitable(helper)
sample = grids.interpolate


def arrays(grid):
    data, heights, shape, axis = grid.buffers
    return np.frombuffer(data, "<f8"), np.frombuffer(heights, "<f8"), np.asarray(shape), np.asarray(axis)


def configure(run):
    nb.set_num_threads(max(1, min(getattr(run, "threads", 1), nb.config.NUMBA_NUM_THREADS)))


@nb.njit(cache=True)
def _samples(grid, positions, output):
    for i in range(len(positions)):
        x, y, z = positions[i]
        for c in range(output.shape[1]):
            output[i, c] = sample(grid, x, y, z, c)


def sampler(grid):
    buffers = arrays(grid)
    channels = grid.shape[-1]

    def evaluate(positions):
        points = np.asarray(positions if hasattr(positions, "shape") else list(positions),
                            dtype=float).reshape(-1, 3)
        out = np.empty((len(points), channels))
        _samples(buffers, points, out)
        return out[:, 0] if channels == 1 else out

    return evaluate


@nb.njit(cache=True)
def _dot(x, y):
    return x[0]*y[0] + x[1]*y[1] + x[2]*y[2]


@nb.njit(cache=True)
def _length(p):
    return sqrt(p[0]**2 + p[1]**2 + p[2]**2)


@nb.njit(cache=True)
def _unit(v):
    return v / max(_length(v), 1e-14)


@nb.njit(cache=True)
def _density(grid, p, ceiling):
    r = _length(p)
    scale = min(max(r, R), ceiling)/r
    return sample(grid, p[0]*scale, p[1]*scale, p[2]*scale)


@nb.njit(cache=True)
def _ray(grid, start, direction, ceiling, spatial, ds, critical, vertices, out):
    # Same midpoint Hamiltonian and 0.5 km central differences as the NumPy example.
    x = start.copy()
    p = direction.copy()
    n2 = 1 - sample(grid, x[0], x[1], x[2])/critical
    apex = x.copy()
    normal = np.cross(x, p)
    vertical = _length(normal) < 1e-8
    normal = _unit(normal)
    totals = np.zeros(4)
    stop, steps, count, stride = 2, 0, 0, 1
    grad = np.empty(3)
    if n2 > 0:
        p *= sqrt(n2)
    else:
        stop = 3
    for _ in range(int(40100/ds) if stop == 2 else 0):
        steps += 1
        mid = x + .5*ds*p
        for a in range(3):
            saved = mid[a]
            mid[a] = saved+.5
            plus = _density(grid, mid, ceiling)
            mid[a] = saved-.5
            minus = _density(grid, mid, ceiling)
            mid[a] = saved
            grad[a] = (minus-plus)/critical
        if not np.isfinite(grad).all():
            stop = 3
            break
        if not spatial:
            if vertical:
                up = _unit(mid)
                grad = _dot(grad, up)*up
            else:
                grad -= _dot(grad, normal)*normal
        velocity = p + .25*ds*grad
        end = x + ds*velocity
        r = _length(end)
        step = ds
        if r <= R or r >= ceiling:
            stop = 0 if r <= R else 1
            bound = R if stop == 0 else ceiling
            before = _length(x)
            step *= min(1., abs(bound-before)/max(abs(r-before), 1e-14))
            end = bound*_unit(x + step*velocity)
        p += .5*step*grad
        speed = _length(velocity)
        totals[0] += step*speed
        totals[1] += step
        totals[2] += step*speed**2
        totals[3] += R*atan2(_length(np.cross(x, end)), _dot(x, end))
        x = end
        if _length(x) > _length(apex):
            apex = x.copy()
        if len(vertices) and steps % stride == 0:
            # Bound scratch space even at very small step sizes.
            if count == 1024:
                for j in range(512):
                    vertices[j] = vertices[2*j+1]
                stride *= 2
                count = 512
            if steps % stride == 0:
                vertices[count] = x
                count += 1
        if stop != 2:
            break
    if stop == 0 and totals[0] <= 0:
        stop = 4
    out[:3] = x
    out[3:6] = _unit(p)
    out[6:9] = apex
    out[9:13] = totals
    out[13], out[14], out[15] = stop, count, steps


@nb.njit(cache=True, parallel=True)
def _fan(grid, starts, directions, ceiling, spatial, ds, critical, paths, out):
    for i in nb.prange(len(starts)):
        _ray(grid, starts[i], directions[i], ceiling, spatial, ds, critical, paths[i], out[i])


def integrate(grid, medium, spatial, batch):
    starts = np.array([s.start for s in batch.launches], dtype=float)
    directions = np.array([s.direction for s in batch.launches], dtype=float)
    n = len(starts)
    paths = np.empty((n, 1024 if batch.paths else 0, 3))
    out = np.empty((n, 16))
    _fan(grid, starts, directions, R+medium.top_km, spatial, min(batch.step_km, 5.),
         1.24e10*batch.mhz**2, paths, out)
    # Fused queries are counted but their time is part of numerical integration.
    medium.record_local_samples(n + int(out[:, 15].sum())*6)
    legs = []
    for row, samples in zip(out, paths):
        status = ("ground", "escape", "limit", "missing", "numerical")[int(row[13])]
        vertices = samples[:int(row[14])]
        if len(vertices):
            peak = np.linalg.norm(vertices, axis=1).argmax()
            vertices[peak] = row[6:9]
        legs.append(Leg(status, tuple(row[:3]), tuple(row[3:6]), *row[9:13],
                        vertices.tolist(), tuple(row[6:9])))
    return legs
