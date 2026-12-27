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

    def trial(self, ids, y, h, first, branch):
        stages = [first]
        for weights in self.stages:
            point = y + h * combine(weights, stages)
            stages.append(self.model.flow(ids, point, branch).rate)
        end = y + h * combine(self.weights, stages)
        after = self.model.flow(ids, end)
        error = self.error(y, end, h, stages, after.rate)
        return end, after, error

    def factor(self, ids, first, ratio):
        return np.clip(.9 * np.maximum(ratio, 1e-20)**(-.2), .2, 5.)


class Adams:
    """RK4 startup followed by a four-step Adams predictor and corrector."""
    def __init__(self, model):
        self.model = model
        n = len(model.start)
        self.history = np.zeros((3, n, 10))
        self.count = np.zeros(n, int)
        self.spacing = np.zeros(n)

    def trial(self, ids, y, h, first, branch):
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
