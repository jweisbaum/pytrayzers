"""N · IonoTrace OT 75-76, zero-collision AHWFWC (see LICENSE-IONOTRACE)."""
import numpy as np

from pytrazers.numerics.plasma import Plasma, dot
from pytrazers.numerics.steps import Adams, gap


class OT7576(Plasma):
    stepper = Adams
    error = staticmethod(gap)
    max_step = 20.
    residual_scale = 8.

    def flow(self, ids, state, branch=None):
        r, p = state[:, :3], state[:, 3:6]
        x, y, dx, dy = self.fields(ids, r)
        b, t, w = dot(y, y), dot(p, p), dot(p, y)
        magnetic = b >= 1e-20
        q = 1-x
        longitudinal = w*w/t
        transverse = np.maximum(b - longitudinal, 0.)
        rad = self.sign[ids]*np.sqrt(transverse**2 + 4*longitudinal*q*q)
        d = 2*q - transverse + rad
        n2 = np.where(magnetic, 1 - 2*x*q/d, q)
        # Partial derivatives of F = Re(n²)/2 including rotation of the field.
        fx = -(2*q*q - transverse*(1-2*x)
               + (transverse**2*(1-2*x) + 4*longitudinal*q**3)/rad)/d**2
        fy = 2*x*q*(-transverse + (transverse**2 + 2*longitudinal*q*q)/rad)/(d*d*b)
        angle = 2*x*q*(-1 + (transverse - 2*q*q)/rad)/(d*d)
        y_partial = y*(fy + angle*longitudinal/b)[:, None] - p*(angle*w/t)[:, None]
        p_partial = (p*longitudinal[:, None] - y*w[:, None])*(angle/t)[:, None]
        fx = np.where(magnetic, fx, -.5)
        y_partial[~magnetic] = p_partial[~magnetic] = 0.
        den = n2 - 2*x*fx - dot(y, y_partial)
        den = np.where(den > 1e-12, den, np.nan)
        v = (p - p_partial)/den[:, None]
        a = (dx*fx[:, None] + dot(dy, y_partial[:, None, :]))/den[:, None]
        return self.motion(ids, r, p, v, a, phase=n2/den, residual=t-n2)
