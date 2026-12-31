"""OT 75-76 flow for local grids. See the reference model and LICENSE-IONOTRACE.

Only the derivative evaluation changes here. Adams history, rejection, events
and final path construction remain in pytrazers.numerics.
"""
import math

import numba as nb
import numpy as np

from pytrazers import EARTH_KM as R
from pytrazers.numerics.plasma import Flow
from pytrazers_ionotrace.model import OT7576
from .kernels import _dot, _length, arrays, sample


@nb.njit(cache=True, error_model="numpy")
def _rate(p, sign, probes, dx, normal, project, row, out):
    # probes holds the centre and +/- xyz stencil of plasma X and gyro vector Y.
    x = probes[0, 0]
    y = probes[0, 1:]
    b, t, w = _dot(y, y), _dot(p, p), _dot(p, y)
    q = 1-x
    n2, fx = q, -.5
    cy, cp, angle = 0., 0., 0.
    longitudinal = w*w/t
    if b >= 1e-20:
        transverse = max(b-longitudinal, 0.)
        rad = sign*math.sqrt(transverse**2 + 4*longitudinal*q*q)
        d = 2*q - transverse + rad
        n2 = 1 - 2*x*q/d
        fx = -(2*q*q - transverse*(1-2*x)
               + (transverse**2*(1-2*x) + 4*longitudinal*q**3)/rad)/d**2
        fy = 2*x*q*(-transverse + (transverse**2 + 2*longitudinal*q*q)/rad)/(d*d*b)
        angle = 2*x*q*(-1 + (transverse - 2*q*q)/rad)/(d*d)
        cy = fy + angle*longitudinal/b
        cp = angle*w/t
    # Derivatives of the dispersion relation in gyro and momentum coordinates.
    partial = y*cy - p*cp
    den = n2 - 2*x*fx - _dot(y, partial)
    if not den > 1e-12:
        den = np.nan
    for k in range(3):
        out[k] = (p[k] - (p[k]*longitudinal-y[k]*w)*(angle/t))/den
        plus, minus = probes[k+1], probes[k+4]
        force = fx*((plus[0]-minus[0])/(2*dx))
        for c in range(3):
            force += partial[c]*((plus[c+1]-minus[c+1])/(2*dx))
        out[3+k] = force/den
    if project:
        for j in (0, 3):
            component = _dot(out[j:j+3], normal)
            for k in range(3):
                out[j+k] -= component*normal[k]
    out[6], out[7], out[8] = _length(out), 1., n2/den
    out[9] = R*_length(np.cross(row[:3], out[:3]))/_dot(row, row)
    return t-n2


@nb.njit(cache=True)
def _flow(ne, field, ids, states, signs, normals, offsets, dx, ceiling, scale_x, scale_y,
          missing, singular):
    rates = np.empty_like(states)
    residuals = np.empty(len(ids))
    probes = np.empty((7, 4))
    count = 0
    for i in range(len(ids)):
        idx = ids[i]
        row = states[i]
        if not math.isfinite(_length(row)) or _length(row) <= dx:
            singular[idx] = True
            rates[i] = np.nan
            residuals[i] = np.nan
            continue
        for j in range(7):
            a, b, c = row[0]+offsets[j, 0], row[1]+offsets[j, 1], row[2]+offsets[j, 2]
            r = math.sqrt(a*a+b*b+c*c)
            f = min(max(r, R+1e-9), ceiling-1e-9)/r
            a, b, c = a*f, b*f, c*f
            probes[j, 0] = sample(ne, a, b, c)*scale_x
            if signs[idx] != 0:
                for k in range(3):
                    probes[j, k+1] = sample(field, a, b, c, k)*scale_y
            else:
                probes[j, 1:] = 0.
        count += 7 if signs[idx] == 0 else 14
        if not np.isfinite(probes).all() or probes[:, 0].min() < 0:
            missing[idx] = True
        project = len(normals) > 0
        normal = normals[idx] if project else offsets[0]
        residuals[i] = _rate(row[3:6], signs[idx], probes, dx, normal, project, row, rates[i])
    return rates, residuals, count


class CompiledOT(OT7576):
    def __init__(self, run, batch):
        super().__init__(run, batch)
        self.ne_grid = arrays(self.medium.grids["ne"])
        self.field_grid = arrays(self.medium.grids["field"])
        self.normals = self.normal if self.normal is not None else np.empty((0, 3))

    def flow(self, ids, state, branch=None):
        rates, residuals, count = _flow(
            self.ne_grid, self.field_grid, ids, state, self.sign, self.normals,
            self.offsets, self.dx, self.ceiling, self.plasma/self.batch.mhz**2,
            self.gyro/self.batch.mhz, self.missing, self.singular)
        self.medium.record_local_samples(count)
        return Flow(rates, residuals)
