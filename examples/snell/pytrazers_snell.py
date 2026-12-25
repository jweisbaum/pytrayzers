"""Spherical Snell quadrature through the vertical profile above each launch.

The medium is locally stratified for each leg. Horizontal gradients are
intentionally omitted. No magnetic splitting or collisional absorption.
"""
from math import ceil, cos, sqrt, sin, hypot

from pytrazers import EARTH_KM as R, Leg, SolverSpec


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def scale(v, k):
    return tuple(x*k for x in v)


def add(a, b):
    return tuple(x+y for x, y in zip(a, b))


class Solver:
    spec = SolverSpec("org.pytrazers.snell", "Spherical Snell", "0.1.0",
                      ("section", "sweep"))

    def prepare(self, run):
        self.medium = run.medium
        self.cache = {}

    def trace(self, batch):
        for shot in batch.launches:
            yield self._trace(shot, batch)

    def _trace(self, shot, batch):
        r0 = hypot(*shot.start)
        up = scale(shot.start, 1/r0)
        radial = dot(shot.direction, up)
        along = add(shot.direction, scale(up, -radial))
        horizontal = hypot(*along)
        along = scale(along, 1/max(horizontal, 1e-15))
        top = self.medium.top_km
        count = max(1, ceil(top/min(batch.step_km, 2.)))
        key = (up, count)
        if key not in self.cache:
            if len(self.cache) >= 256:
                self.cache.clear()
            self.cache[key] = self.medium.ne_batch(
                scale(up, R + top*i/count) for i in range(count+1))
        ne = self.cache[key]
        critical = 1.24e10*batch.mhz**2
        n2 = 1-ne[0]/critical
        if not n2 > 0:
            return Leg("missing", shot.start, shot.direction)
        impact = r0*sqrt(n2)*horizontal
        q = max(0., n2 - (impact/r0)**2)
        theta = group = length = phase = 0.
        profile = [(r0, theta)]
        r = r0

        def point(radius, angle):
            return add(scale(up, radius*cos(angle)), scale(along, radius*sin(angle)))

        for i in range(1, count+1):
            next_r = R + top*i/count
            if next_r <= r:
                continue
            value = 1-ne[i]/critical
            next_q = value - (impact/next_r)**2
            if next_q != next_q:
                return Leg("missing", point(r, theta), shot.direction)
            turning = next_q <= 0
            if turning:
                if q <= 0:
                    return Leg("numerical", point(r, theta), shot.direction)
                fraction = q/(q-next_q)
                next_r = r + (next_r-r)*fraction
                value = (impact/next_r)**2
                next_q = 0.
            # Integrate 1/sqrt(q) exactly for linear q, including the turn.
            ds = 2*(next_r-r)/(sqrt(q)+sqrt(next_q))
            mean_n2 = (n2+value)*.5
            theta += ds*impact/((next_r+r)*.5)**2
            group += ds
            length += sqrt(mean_n2)*ds
            phase += mean_n2*ds
            profile.append((next_r, theta))
            r, q, n2 = next_r, next_q, value
            if turning:
                break
        else:
            return Leg("escape", point(r, theta), shot.direction, length, group,
                       phase, R*theta, [point(*v) for v in profile])
        angle = 2*theta
        end = point(R, angle)
        tangent = add(scale(up, -sin(angle)), scale(along, cos(angle)))
        arrival = add(scale(tangent, horizontal), scale(end, -radial/R))
        apex = point(r, theta)
        path = []
        if batch.paths:
            path = [point(*v) for v in profile[1:]]
            path.extend(point(h, angle-a) for h, a in reversed(profile[1:-1]))
        return Leg("ground", end, arrival, 2*length, 2*group, 2*phase,
                   R*angle, path, apex)
