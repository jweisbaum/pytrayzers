"""P · PyRayHF spherical phase-index gradient (see LICENSE-PYRAYHF)."""
import numpy as np

from pytrazers.numerics.plasma import Plasma, difference, dot, norm, unit
from pytrazers.numerics.steps import RungeKutta, combine, gap


class DormandPrince(RungeKutta):
    """PyRayHF's RK45 pair, with group path integrated as a state variable."""
    stages = (
        (1/5,),
        (3/40, 9/40),
        (44/45, -56/15, 32/9),
        (19372/6561, -25360/2187, 64448/6561, -212/729),
        (9017/3168, -355/33, 46732/5247, 49/176, -5103/18656),
    )
    weights = (35/384, 0, 500/1113, 125/192, -2187/6784, 11/84)

    def error(self, y, end, h, stages, last):
        diff = h * combine((71/57600, 0, -71/16695, 71/1920, -17253/339200,
                            22/525, -1/40), [*stages, last])
        return np.maximum(gap(diff), abs(diff[:, 7])/100)


def indices(x, y, up, sign):
    """Return mu² and mu times the group index. Dots denote -f/2 d/df."""
    magnetic = dot(y, y) >= 1e-24
    # Continue the first cutoff for derivative probes and rejected trials.
    cutoff = np.where(sign < 0, 1 - norm(y), 1.)
    probe = np.minimum(x, cutoff*(1 - 1e-8))
    longitudinal = dot(y, up)**2
    t = .5*np.maximum(dot(y, y) - longitudinal, 0.)
    q = 1 - probe
    beta = np.sqrt(t*t + longitudinal*q*q)
    dot_beta = (t*t + .5*longitudinal*q*(q - 2*probe))/beta
    b = t + beta
    dot_b = t + dot_beta
    a = np.where(sign > 0, 1 + longitudinal*q/b, 1 - b/q)
    dot_a = np.where(sign > 0, longitudinal*((q-probe) - q*dot_b/b)/b,
                     -(dot_b + b*probe/q)/q)
    n2 = 1 - probe/a - (x-probe)/cutoff
    group = 1 - probe*dot_a/(a*a)
    n2 = np.where(cutoff > 0, n2, np.nan)
    return np.where(magnetic, n2, 1-x), np.where(magnetic, group, 1.)


class Gradient(Plasma):
    stepper = DormandPrince
    max_step = 20.
    dx = .1
    plasma = (8.97866275e-6)**2
    gyro = 27992.49247

    def step_limit(self, height, cap):
        limit = super().step_limit(height, cap)
        return np.where((height > 150) & (height <= 500), np.minimum(5., limit), limit)

    def initial_index2(self, x, y):
        return indices(x, y, unit(self.start), self.sign)[0]

    def flow(self, ids, state, branch=None):
        r, p = state[:, :3], state[:, 3:6]
        points = r[:, None, :] + self.offsets
        x, y = self.samples(ids, points)
        n2, group = indices(x, y, unit(points), self.sign[ids, None])
        a = .5*difference(n2, self.dx)
        return self.motion(ids, r, p, p, a, group=group[:, 0])
