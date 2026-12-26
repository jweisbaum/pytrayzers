"""K · Coleman sections and Haselgrove volumes (src/pharlap in the reference)."""
import numpy as np

from pytrazers import EARTH_KM as R

from .plasma import Flow, Plasma, dot, norm, unit
from .steps import BogackiShampine


class PharlapLike(Plasma):
    stepper = BogackiShampine
    plasma = 8.06163849431291e-11
    gyro = 27992.492071667


class Coleman(PharlapLike):
    def initial(self):
        state, valid = super().initial()
        state[:, 3] = dot(state[:, 3:6], unit(self.start))
        state[:, 4:6] = 0.
        return state, valid

    def flow(self, ids, state, booker=None):
        # Write the radial and angular velocities in the moving ECEF basis.
        r, q = state[:, :3], state[:, 3]
        radius = norm(r)
        up = unit(r)
        along = np.cross(self.normal[ids], up)
        heights = np.clip(radius, R, self.ceiling)[:, None] + np.array(
            [0., self.dx, -self.dx])
        heights = np.clip(heights, R, self.ceiling)
        x, _ = self.samples(ids, heights[..., None] * up[:, None, :])
        dx = (x[:, 1] - x[:, 2]) / (heights[:, 1] - heights[:, 2])
        mu2 = np.maximum(1 - x[:, 0], 0.)
        b = np.sqrt(abs(mu2 - q*q))
        b[self.axial[ids]] = 0.
        v = up*q[:, None] + along*b[:, None]
        # Q is a scalar. Only the ECEF position needs a plane basis here.
        rate = np.zeros_like(state)
        rate[:, :3] = v
        rate[:, 3] = b*b/radius - .5*dx
        rate[:, 6] = np.sqrt(mu2)
        rate[:, 7] = 1.
        rate[:, 8] = mu2
        rate[:, 9] = R*b/radius
        return Flow(rate)


class Haselgrove(PharlapLike):
    residual_scale = 100.

    def flow(self, ids, state, booker=None):
        r, p = state[:, :3], state[:, 3:6]
        x, y, dx, dy = self.fields(ids, r)
        b = dot(y, y)
        magnetic = b >= 1e-20
        mag = np.sqrt(b)
        w = dot(p, y)
        ratio = w*w/b
        u = abs(1-x)
        diff = u - b
        root = np.sqrt(.25*b*(1-ratio)**2 + ratio*u)
        total = (1+ratio)*mag/2 + root
        sign = self.sign[ids]
        t = np.where(sign > 0, ratio/total, -total/diff)
        # Haselgrove coefficients and contraction with the field Jacobian.
        c = 2*x*(mag*t - 1)
        e1 = -w/mag*c
        e2 = mag*((1-b)*t*t - 1) - 2*diff*t
        e3 = 4*sign*root
        e4 = t*c
        velocity = p*e3[:, None] - y*e1[:, None]
        m = p*e1[:, None] + y*e4[:, None]
        force = dx*e2[:, None] + dot(dy, m[:, None, :])
        group = dot(p, velocity) - 2*x*e2 - dot(y, m)
        v = np.where(magnetic[:, None], velocity/group[:, None], p)
        a = np.where(magnetic[:, None], force/group[:, None], -.5*dx)
        residual = dot(p, p) - 1 + x*np.where(magnetic, 1-mag*t, 1.)
        return self.motion(ids, r, p, v, a, residual=residual)
