"""K · PHaRLAP-like Coleman and Haselgrove equations (src/pharlap)."""
import numpy as np

from pytrazers import EARTH_KM as R
from pytrazers.numerics.plasma import Flow, Plasma, dot, norm, unit
from pytrazers.numerics.steps import RungeKutta, combine


class BogackiShampine(RungeKutta):
    """PHaRLAP-like 5(4) coefficients and first derivative error estimate."""
    stages = (
        (1/6,),
        (2/27, 4/27),
        (.13338192419825073, -.47230320699708456, .7674927113702624),
        (.22895622895622897, -.36363636363636365, .2937062937062937, .5076405076405076),
        (.026500355113636364, .23011363636363635, .10772747760052448,
         .1602190777972028, .225439453125),
        (.18159821692916506, -.38707982536247293, .41288268560074054,
         .6409913191253497, -1.0121439383514517, 1.1637515420586695),
        (.07279265873015874, 0, .28662437773692473, .19513621794871794,
         .008638392857142857, .3595655806182122, .07724277210884353),
    )
    weights = (.07084476451760402, 0, .2956730769230769, .17965747482208388,
               .029861111111111113, .3462886755067825, .07176240133870539,
               .005912495780636172)

    def error(self, y, end, h, stages, last):
        diff = combine((-.00234375, 0, .0103760754048583, -.016490384615384615,
                        .018984375, -.010526315789473684), stages[:6])
        diff[:, 9] *= .1
        return norm(diff)


class PharlapLike(Plasma):
    stepper = BogackiShampine
    plasma = 8.06163849431291e-11
    gyro = 27992.492071667


class Coleman(PharlapLike):
    def initial(self):
        # Store only the radial momentum in column 3.
        state, valid = super().initial()
        state[:, 3] = dot(state[:, 3:6], unit(self.start))
        state[:, 4:6] = 0.
        return state, valid

    def flow(self, ids, state, branch=None):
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

    def flow(self, ids, state, branch=None):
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
