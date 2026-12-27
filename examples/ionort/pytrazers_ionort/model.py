"""M · IONORT using the implicit cold-plasma Hamiltonian in numerical/plasma.rs."""
import numpy as np

from pytrazers.numerics.plasma import Plasma, dot
from pytrazers.numerics.steps import Adams, gap


class ColdPlasma(Plasma):
    stepper = Adams
    residual_scale = 15.

    @staticmethod
    def error(diff):
        return np.maximum(gap(diff), abs(diff[:, 6:]).max(axis=1)/200)

    def flow(self, ids, state, branch=None):
        r, p = state[:, :3], state[:, 3:6]
        x, y, dx, dy = self.fields(ids, r)
        b, w = dot(y, y), dot(p, y)
        q = 1-x
        magnetic = b >= 1e-20
        # Solve (q-b)u² + (b+w²)u - w² = 0. No angle division at p=0.
        root = np.sqrt((b-w*w)**2 + 4*q*w*w)
        total = b + w*w + root
        sign = self.sign[ids]
        u = np.where(sign > 0, 2*w*w/total, -.5*total/(q-b))
        u = np.where(magnetic, u, 0.)
        du = np.where(magnetic, sign*root, 1.)
        ux, ub, uw = u*u/du, (u*u-u)/du, 2*w*(1-u)/du
        # H = p² - q - X u. The denominator changes time to group distance.
        hp = 2*p - y*(x*uw)[:, None]
        hx = 1 - u - x*ux
        hy = -x[:, None]*(y*(2*ub)[:, None] + p*uw[:, None])
        den = dot(p, hp) + 2*x*hx + dot(y, hy)
        den = np.where(magnetic, den, 2.)
        den = np.where(den > 1e-12, den, np.nan)
        v = hp/den[:, None]
        a = -(dx*hx[:, None] + dot(dy, hy[:, None, :]))/den[:, None]
        return self.motion(ids, r, p, v, a, residual=dot(p, p) - q - x*u)
