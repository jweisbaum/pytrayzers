"""L · AU-Ray, following the zero-collision equations in src/auray.rs."""
import numpy as np

from pytrazers.numerics.plasma import Plasma, dot, norm
from pytrazers.numerics.steps import RungeKutta, combine


class CashKarp(RungeKutta):
    """AU-Ray 5(4). The SI error scales are converted to km and ck/omega."""
    stages = (
        (1/5,),
        (3/40, 9/40),
        (3/10, -9/10, 6/5),
        (-11/54, 5/2, -70/27, 35/27),
        (1631/55296, 175/512, 575/13824, 44275/110592, 253/4096),
    )
    weights = (37/378, 0, 250/621, 125/594, 0, 512/1771)

    def error(self, y, end, h, stages, last):
        lower = y + h * combine((2825/27648, 0, 18575/48384, 13525/55296,
                                 277/14336, 1/4), stages)
        scale = np.maximum(abs(y[:, :6]), abs(end[:, :6]))
        scale[:, :3] += .001
        scale[:, 3:] += 299.792458 / (2*np.pi*self.model.batch.mhz)
        return norm((end[:, :6] - lower[:, :6]) / scale) / np.sqrt(6)


def appleton(t, b, w, x, sign):
    """H = t - n². Return partials with respect to t, b, w and X."""
    along = w*w/t
    q = 1-x
    transverse = (b-along)/2
    a = transverse/q
    root = sign*np.sqrt(transverse**2 + along*q*q)/q
    d = 1 - a + root
    f = x/(d*d)
    db = -f*(a/root - 1)/(2*q)
    ds = -db - f/(2*root)
    return 1 - ds*along/t, db, ds*2*w/t, 1/d + 2*db*a


def booker(t, b, w, x):
    """Partials of (1-X)a² + (1-t)(ba - Xw²), with a = t-1+X."""
    e = 1-t
    a = x-e
    q = 1-x
    return (2*q*a + b*(e-a) + x*w*w, e*a, -2*x*e*w,
            -a*a + 2*q*a + e*(b-w*w))


class Booker(Plasma):
    stepper = CashKarp
    first_step = 299792.458e-7
    gyro = 27992.490062550976
    plasma = 1/12404426091.133724

    def flow(self, ids, state, use_booker=None):
        r, p = state[:, :3], state[:, 3:6]
        x, y, dx, dy = self.fields(ids, r)
        t, b, w = dot(p, p), dot(y, y), dot(p, y)
        magnetic = b >= 1e-20
        # Freeze the choice of Hamiltonian throughout a Cash–Karp trial.
        if use_booker is None:
            use_booker = magnetic & (x > .1)
        ah = appleton(t, b, w, x, self.sign[ids])
        poly = booker(t, b, w, x)
        ht, hb, hw, hx = (np.where(use_booker, z, a) for a, z in zip(ah, poly))
        hp = 2*p*ht[:, None] + y*hw[:, None]
        hy = 2*y*hb[:, None] + p*hw[:, None]
        den = dot(p, hp) + 2*x*hx + dot(y, hy)
        force = dx*hx[:, None] + dot(dy, hy[:, None, :])
        v = np.where(magnetic[:, None], hp/den[:, None], p)
        a = np.where(magnetic[:, None], -force/den[:, None], -.5*dx)
        return self.motion(ids, r, p, v, a, branch=use_booker)
