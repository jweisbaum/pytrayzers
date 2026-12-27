"""Shared ECEF sampling and collisionless plasma quantities.

Arrays have one row per active launch. X = (fp/f)^2, Y = gyrofrequency
vector / f, p = ck/omega. The state is [r(3), p(3), length, group, phase,
surface range] in km, except that p is dimensionless.
"""
from typing import NamedTuple

import numpy as np

from pytrazers import EARTH_KM as R


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def norm(v):
    return np.sqrt(dot(v, v))


def unit(v):
    return v / np.maximum(norm(v), 1e-30)[..., None]


def difference(samples, dx):
    """Centre, +x, +y, +z, -x, -y, -z. Also works for a vector field."""
    return (samples[:, 1:4] - samples[:, 4:]) / (2*dx)


class Flow(NamedTuple):
    """State derivatives, constraint residual and branch to hold during a trial."""

    rate: np.ndarray
    residual: np.ndarray | float = 0.
    branch: np.ndarray | bool = False


class Plasma:
    dx = .02
    plasma = 1/1.24e10  # MHz² per electron/m³
    gyro = 27992.4909   # MHz/T
    max_step = 25.
    first_step = 25.
    residual_scale = None

    def __init__(self, run, batch):
        self.batch = batch
        self.medium = run.medium
        self.ceiling = R + self.medium.top_km
        self.start = np.array([s.start for s in batch.launches], float)
        self.direction = np.array([s.direction for s in batch.launches], float)
        self.sign = np.array([{"scalar": 0, "O": 1, "X": -1}[s.mode]
                              for s in batch.launches])
        self.missing = np.zeros(len(self.start), bool)
        self.singular = np.zeros(len(self.start), bool)
        self.offsets = np.vstack((np.zeros(3), np.eye(3), -np.eye(3))) * self.dx
        self.normal = None
        if run.geometry != "volume":
            plane = np.cross(self.start, self.direction)
            self.axial = norm(plane) < 1e-8
            # A vertical launch has no bearing. Use a local meridian plane.
            east = np.cross([0., 0., 1.], self.start)
            east[norm(east) < 1e-8] = [0., 1., 0.]
            plane[self.axial] = east[self.axial]
            self.normal = unit(plane)

    def step_limit(self, height, cap):
        # Sample thin E layers even when the surrounding air is smooth.
        return np.where((height >= 60) & (height <= 150), min(2., cap), cap)

    def samples(self, ids, points):
        """One host request per field across the entire batch and stencil."""
        radius = norm(points)
        # A singular trial must be retried locally. Never send NaN coordinates
        # to the host or let one failed row spoil its neighbours.
        invalid = (~np.isfinite(radius) | (radius <= 0)).any(axis=1)
        if invalid.any():
            self.singular[ids[invalid]] = True
            points = points.copy()
            points[invalid] = self.start[ids[invalid], None, :]
            radius[invalid] = norm(points[invalid])
        bounded = np.clip(radius, R + 1e-9, self.ceiling - 1e-9)
        points = points * (bounded / radius)[..., None]
        flat = points.reshape(-1, 3)
        ne = np.asarray(self.medium.ne_batch(flat), float).reshape(radius.shape)
        x = ne * (self.plasma / self.batch.mhz**2)
        bad = ~np.isfinite(x) | (x < 0)
        x[bad] = 0.
        y = np.zeros_like(points)
        magnetic = (self.sign[ids] != 0) & (x.max(axis=1) > 0)
        if magnetic.any():
            probes = points[magnetic].reshape(-1, 3)
            field = np.asarray(self.medium.field_batch(probes), float)
            y[magnetic] = field.reshape(-1, points.shape[1], 3) * (self.gyro/self.batch.mhz)
            bad |= ~np.isfinite(y).all(axis=2)
            y[bad] = 0.
        self.missing[ids] |= bad.any(axis=1)
        return x, y

    def initial_index2(self, x, y):
        """Appleton–Hartree index for a launch along the given wave normal."""
        longitudinal = dot(self.direction, y)**2
        transverse = np.maximum(dot(y, y) - longitudinal, 0.)
        t = transverse / (2*(1-x))
        root = np.sqrt(t*t + longitudinal)
        return 1 - x/(1 - t + self.sign*root)

    def initial(self):
        ids = np.arange(len(self.start))
        x, y = self.samples(ids, self.start[:, None, :])
        n2 = self.initial_index2(x[:, 0], y[:, 0])
        valid = np.isfinite(n2) & (n2 > 0) & (x[:, 0] < 1)
        p = self.direction * np.sqrt(np.where(valid, n2, 1.))[:, None]
        return np.column_stack((self.start, p, np.zeros((len(ids), 4)))), valid

    def fields(self, ids, r):
        x, y = self.samples(ids, r[:, None, :] + self.offsets)
        return x[:, 0], y[:, 0], difference(x, self.dx), difference(y, self.dx)

    def motion(self, ids, r, p, v, a, *, group=1., phase=None, residual=0., branch=False):
        if self.normal is not None:
            normal = self.normal[ids]
            v = v - normal * dot(v, normal)[:, None]
            a = a - normal * dot(a, normal)[:, None]
        rate = np.empty((len(ids), 10))
        rate[:, :3], rate[:, 3:6] = v, a
        rate[:, 6] = norm(v)
        rate[:, 7] = group
        rate[:, 8] = dot(p, v) if phase is None else phase
        rate[:, 9] = R * norm(np.cross(r, v)) / dot(r, r)
        return Flow(rate, residual, branch)
