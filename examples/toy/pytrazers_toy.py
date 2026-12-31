"""Two straight segments and a perfect mirror 250 km above the Earth."""
from math import acos, hypot, sqrt

from pytrazers import EARTH_KM as R, Leg, SolverSpec


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def advance(point, direction, distance):
    return tuple(x + distance*d for x, d in zip(point, direction))


class Solver:
    spec = SolverSpec("org.pytrazers.toy", "Toy spherical mirror", "0.1.0",
                      ("section", "sweep", "volume"))

    def prepare(self, run):
        self.top = run.medium.top_km

    def trace_paths(self, batch):
        from pytrazers import trace_hops
        return trace_hops(self.trace, batch)

    def trace(self, batch):
        for shot in batch.launches:
            start, direction = shot.start, shot.direction
            radius = R + min(250., self.top)
            if hypot(*start) >= radius:
                yield Leg("unsupported", start, direction, apex=start)
                continue

            # Solve |start + distance * direction| = radius for the outward hit.
            along = dot(start, direction)
            impact2 = dot(start, start) - along**2
            distance = sqrt(radius**2 - impact2) - along
            apex = advance(start, direction, distance)
            path = [apex] if batch.paths else []
            if self.top <= 250.:
                end, stop = apex, "escape"
            elif impact2 > R**2:
                # An elevated, grazing ray would bounce forever inside the shell.
                end, stop = apex, "limit"
            else:
                normal = tuple(x / radius for x in apex)
                direction = advance(direction, normal, -2*dot(direction, normal))
                down = -dot(apex, direction) - sqrt(R**2 - impact2)
                end = advance(apex, direction, down)
                distance += down
                stop = "ground"

            cosine = dot(start, end) / (hypot(*start) * hypot(*end))
            arc = R * acos(max(-1., min(1., cosine)))
            yield Leg(stop, end, direction, distance, distance, distance,
                      arc, path, apex)
