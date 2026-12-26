"""L · AU-Ray, following the zero-collision equations in src/auray.rs."""
import numpy as np

from .plasma import Plasma, dot
from .steps import CashKarp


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
        return self.motion(ids, r, p, v, a, booker=use_booker)
