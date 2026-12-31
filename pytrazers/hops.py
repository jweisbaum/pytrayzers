"""Optional batched, specular multi-hop propagation for protocol 2."""
from dataclasses import replace
from math import sqrt

from . import EARTH_KM, Launch, Leg


def _unit(v):
    length = sqrt(sum(x*x for x in v))
    if not length > 0:
        raise ValueError("Cannot reflect a zero or invalid vector")
    return tuple(x / length for x in v)


def reflected(shot: Launch, leg: Leg) -> Launch:
    """Next spherical launch. The host still decides whether it is used."""
    if leg.stop != "ground":
        raise ValueError("Only a ground arrival can reflect")
    start = tuple(x*EARTH_KM for x in _unit(leg.end))
    up = _unit(start)
    d = _unit(leg.direction)
    scale = 2 * sum(x*y for x, y in zip(d, up))
    outgoing = _unit(tuple(x - scale*y for x, y in zip(d, up)))
    return Launch(start, outgoing, shot.mode, shot.hop + 1)


def trace_hops(trace, batch):
    """Run a one-leg batch solver on surviving launches up to batch.max_hops.

    Return one sequence per original launch, in order. Distances are per leg.
    No ground or absorption losses are applied by this helper.
    """
    paths = [[] for _ in batch.launches]
    active = list(enumerate(batch.launches))
    while active:
        current = replace(batch, launches=[shot for _, shot in active])
        following = []
        for (i, shot), leg in zip(active, trace(current), strict=True):
            paths[i].append(leg)
            if leg.stop == "ground" and shot.hop < batch.max_hops:
                following.append((i, reflected(shot, leg)))
        active = following
    return paths
