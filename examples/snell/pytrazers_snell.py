"""Spherical Snell quadrature in planes, vector Snell refraction in volumes."""
from math import asin, ceil, cos, dist, hypot, isfinite, sin, sqrt

from pytrazers import EARTH_KM as R, Leg, SolverSpec


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def scale(v, k):
    return tuple(x*k for x in v)


def add(a, b):
    return tuple(x+y for x, y in zip(a, b))


def thin(path):
    if len(path) <= 1024:
        return path
    keep = {i*(len(path)-1)//1022 for i in range(1023)}
    keep.add(max(range(len(path)), key=lambda i: hypot(*path[i])))
    return [path[i] for i in sorted(keep)]


class Solver:
    spec = SolverSpec("org.pytrazers.snell", "Spherical Snell", "0.1.0",
                      ("section", "sweep", "volume"))

    def prepare(self, run):
        self.medium = run.medium
        self.volume = run.geometry == "volume"
        self.cache = {}

    def trace_paths(self, batch):
        from pytrazers import trace_hops
        return trace_hops(self.trace, batch)

    def trace(self, batch):
        if self.volume:
            yield from self._volume(batch)
            return
        # A fan shares a transmitter, but later hops can have hundreds of
        # distinct origins. Fetch their vertical profiles in bounded blocks.
        top = self.medium.top_km
        count = max(1, ceil(top/min(batch.step_km, 2.)))
        block = max(1, min(256, 131072//(count+1)))
        for offset in range(0, len(batch.launches), block):
            shots = batch.launches[offset:offset+block]
            keys = [(scale(s.start, 1/hypot(*s.start)), count) for s in shots]
            missing = list(dict.fromkeys(key for key in keys if key not in self.cache))
            if missing:
                values = self.medium.ne_batch(
                    scale(up, R + top*i/count) for up, _ in missing for i in range(count+1))
                for j, key in enumerate(missing):
                    self.cache[key] = values[j*(count+1):(j+1)*(count+1)]
            for shot, key in zip(shots, keys):
                yield self._trace(shot, batch, key[0], self.cache[key])
            if len(self.cache) > 256:
                self.cache = {key: self.cache[key] for key in keys}

    def _trace(self, shot, batch, up, ne):
        r0 = hypot(*shot.start)
        radial = dot(shot.direction, up)
        along = add(shot.direction, scale(up, -radial))
        horizontal = hypot(*along)
        along = scale(along, 1/max(horizontal, 1e-15))
        top = self.medium.top_km
        count = len(ne)-1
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
            end = point(r, theta)
            path = [point(*v) for v in profile[1:]] if batch.paths else []
            return Leg("escape", end, shot.direction, length, group,
                       phase, R*theta, thin(path), end)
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
                   R*angle, thin(path), apex)

    def _volume(self, batch):
        """Approximate each step by a layer with locally linear n².

        Snell's law preserves tangential momentum p = n * direction.
        Only the component normal to the layer changes, at grad(n²)/2
        per km of group path. Re-evaluate the normal at every midpoint.
        """
        shots = batch.launches
        critical = 1.24e10 * batch.mhz**2
        ceiling = R + self.medium.top_km
        step = min(batch.step_km, 5.)
        dx = .25
        xyz = [s.start for s in shots]
        momentum = []
        legs = []
        for s, ne in zip(shots, self.medium.ne_batch(xyz), strict=True):
            n2 = 1-ne/critical
            momentum.append(scale(s.direction, sqrt(n2)) if n2 > 0 else s.direction)
            stop = "" if n2 > 0 else "unsupported"
            if not isfinite(ne):
                stop = "missing"
            elif hypot(*s.start) >= ceiling:
                stop = "escape"
            legs.append(Leg(stop, s.start, s.direction, path=[], apex=s.start))
        live = [i for i, ray in enumerate(legs) if not ray.stop]

        def probes(i):
            mid = add(xyz[i], scale(momentum[i], .5*step))
            for axis in range(3):
                for offset in (dx, -dx):
                    p = list(mid)
                    p[axis] += offset
                    r = hypot(*p)
                    yield scale(p, min(ceiling, max(R, r))/r)

        for _ in range(20000):
            if not live:
                break
            ne = iter(self.medium.ne_batch(p for i in live for p in probes(i)))
            remaining = []
            for i in live:
                ray, p, x = legs[i], momentum[i], xyz[i]
                grad = tuple((next(ne)-next(ne))/(-2*dx*critical) for _ in range(3))
                if not all(map(isfinite, grad)):
                    ray.stop = "missing"
                    continue
                velocity = add(p, scale(grad, .25*step))
                end = add(x, scale(velocity, step))
                r = hypot(*end)
                ds = step
                if r <= R or r >= ceiling:
                    ray.stop, bound = ("ground", R) if r <= R else ("escape", ceiling)
                    r0 = hypot(*x)
                    ds *= (bound-r0)/(r-r0) if r != r0 else 0.
                    end = add(x, scale(velocity, ds))
                    end = scale(end, bound/hypot(*end))
                q = add(p, scale(grad, .5*ds))
                if not hypot(*q) or ds <= 0:
                    ray.stop = "numerical"
                    continue
                ray.direction = scale(q, 1/hypot(*q))
                ray.end = xyz[i] = end
                momentum[i] = q
                ray.group_km += ds
                ray.phase_km += ds*dot(velocity, velocity)
                ray.length_km += ds*hypot(*velocity)
                chord = dist(scale(x, 1/hypot(*x)), scale(end, 1/hypot(*end)))
                ray.range_km += 2*R*asin(min(1., chord/2))
                if batch.paths:
                    ray.path.append(end)
                if hypot(*end) > hypot(*ray.apex):
                    ray.apex = end
                if not ray.stop:
                    remaining.append(i)
            live = remaining
        for ray in legs:
            ray.stop = ray.stop or "limit"
            ray.path = thin(ray.path)
        return legs
