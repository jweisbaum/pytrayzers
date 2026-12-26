"""Adaptive integration schemes. Each row can retry or change step independently."""
import numpy as np

from .plasma import norm


def combine(weights, rates):
    return sum(w*k for w, k in zip(weights, rates, strict=True) if w)


def gap(diff):
    # Scale coordinates by a 100 km layer thickness, independent of Earth radius.
    return np.maximum(norm(diff[:, :3])/100, norm(diff[:, 3:6]))


class RungeKutta:
    def __init__(self, model):
        self.model = model

    def trial(self, ids, y, h, first, booker):
        stages = [first]
        for weights in self.stages:
            point = y + h * combine(weights, stages)
            stages.append(self.model.flow(ids, point, booker).rate)
        end = y + h * combine(self.weights, stages)
        after = self.model.flow(ids, end)
        error = self.error(y, end, h, stages, after.rate)
        return end, after, error

    def factor(self, ids, first, ratio):
        return np.clip(.9 * np.maximum(ratio, 1e-20)**(-.2), .2, 5.)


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


class Adams:
    """RK4 startup followed by a four-step Adams predictor and corrector."""
    def __init__(self, model):
        self.model = model
        n = len(model.start)
        self.history = np.zeros((3, n, 10))
        self.count = np.zeros(n, int)
        self.spacing = np.zeros(n)

    def trial(self, ids, y, h, first, booker):
        # Coefficients below require four equally spaced samples.
        self.count[ids[self.spacing[ids] != h[:, 0]]] = 0
        self.spacing[ids] = h[:, 0]
        startup = self.count[ids] < 3
        a = first
        b, c, d = self.history[:, ids]
        predictor = y + h/24 * (55*a - 59*b + 37*c - 9*d)
        # Batch the RK4 second stage with the Adams predictor evaluation.
        predictor[startup] = (y + h/2*a)[startup]
        slope = self.model.flow(ids, predictor).rate
        end = y + h/24 * (9*slope + 19*a - 5*b + c)
        if startup.any():
            i, z, dt = ids[startup], y[startup], h[startup]
            k2 = slope[startup]
            k3 = self.model.flow(i, z + dt/2*k2).rate
            k4 = self.model.flow(i, z + dt*k3).rate
            end[startup] = z + dt/6 * (a[startup] + 2*k2 + 2*k3 + k4)
        after = self.model.flow(ids, end)
        diff = (19/270) * (predictor - end)
        if startup.any():
            diff[startup] = dt/6 * (k4 - after.rate[startup])
        return end, after, self.model.error(diff)

    def factor(self, ids, first, ratio):
        grow = (self.count[ids] == 3) & (ratio < 1/64)
        keep = ids[ratio <= 1]
        self.history[1:, keep] = self.history[:2, keep]
        self.history[0, keep] = first[ratio <= 1]
        self.count[keep] = np.minimum(3, self.count[keep] + 1)
        return np.where(ratio > 1, .5, np.where(grow, 2., 1.))
