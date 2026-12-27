"""Batched one-leg integration, turning points and boundary crossings."""
import numpy as np

from pytrazers import EARTH_KM as R, Leg

from .plasma import dot, norm, unit


def crossing(passed, high=1.):
    low = 0.
    for _ in range(38):
        mid = (low + high)/2
        if passed(mid):
            high = mid
        else:
            low = mid
    return high


def events(y, end, first, last, h, ceiling):
    """Interpolate a single accepted step that may contain a turn or exit."""
    delta = end - y

    def at(t):
        u = 1-t
        return y + t*t*(1+2*u)*delta + h*t*u*(u*first - t*last)

    def velocity(t):
        return (6*t*(1-t)/h*delta[:3] + (1-t)*(1-3*t)*first[:3]
                + t*(3*t-2)*last[:3])

    def radius(t):
        return norm(at(t)[:3])

    before, after = y[:3] @ first[:3], end[:3] @ last[:3]
    turn = None
    high = 1.
    if abs(before) > 1e-10 and before*after <= 0:
        turn = crossing(lambda t: before*(at(t)[:3] @ velocity(t)) <= 0)
        if not R < radius(turn) < ceiling:
            high = turn
    stop, t = "", 1.
    if radius(high) <= R:
        stop, t = "ground", crossing(lambda u: radius(u) <= R, high)
    elif radius(high) >= ceiling:
        stop, t = "escape", crossing(lambda u: radius(u) >= ceiling, high)
    if end[9] >= 40100:
        limit = crossing(lambda u: at(u)[9] >= 40100)
        if limit < t:
            stop, t = "limit", limit
    apex = at(turn)[:3] if before > 0 and turn is not None and turn < t else None
    if stop:
        end[:] = at(t)
        last[:3] = velocity(t)
        if stop != "limit":
            end[:3] = unit(end[:3]) * (R if stop == "ground" else ceiling)
    return stop, apex


def trace(model):
    # Inactive branches of vectorized equations can have singularities, e.g.
    # the magnetic expression in zero field. Check selected results per row.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return integrate(model)


def integrate(model):
    batch = model.batch
    state, valid = model.initial()
    n = len(state)
    paths = [[] for _ in range(n)]
    apex = model.start.copy()
    stop = np.full(n, "", dtype="U11")
    stop[~valid] = "unsupported"
    stop[norm(model.start) >= model.ceiling] = "escape"
    stop[model.missing] = "missing"
    rate = np.zeros_like(state)
    rate[:, :3] = model.direction
    residual = np.zeros(n)
    branch = np.zeros(n, bool)
    ids = np.flatnonzero(stop == "")
    if ids.size:
        rate[ids], residual[ids], branch[ids] = model.flow(ids, state[ids])
        bad = ~np.isfinite(rate).all(axis=1)
        stop[bad] = "numerical"
        rate[bad, :3] = model.direction[bad]
        stop[model.missing] = "missing"

    stepper = model.stepper(model)
    cap = min(batch.step_km, model.max_step)
    floor = min(1e-5, cap)
    step = np.full(n, min(cap, model.first_step), float)
    for _ in range(100_000):
        ids = np.flatnonzero(stop == "")
        if not ids.size:
            break
        y, first = state[ids], rate[ids]
        height = norm(y[:, :3]) - R
        h = np.minimum(step[ids], model.step_limit(height, cap))
        model.singular[ids] = False
        end, after, error = stepper.trial(ids, y, h[:, None], first, branch[ids])
        if model.residual_scale:
            drift = abs(after.residual - residual[ids])
            error = np.maximum(error, drift/model.residual_scale)
            bound = np.clip(1000*batch.tolerance, 1e-5, .01)
            error[abs(after.residual) > bound] = np.inf

        finite = np.isfinite(end).all(axis=1) & np.isfinite(after.rate).all(axis=1)
        finite &= ~model.singular[ids]
        ratio = np.where(finite & np.isfinite(error), error/batch.tolerance, np.inf)
        step[ids] = np.clip(h * stepper.factor(ids, first, ratio), floor, cap)
        stop[ids[(ratio > 1) & (h <= floor)]] = "numerical"
        stop[model.missing] = "missing"
        accepted = (ratio <= 1) & ~model.missing[ids]
        if not accepted.any():
            continue

        # Locate extrema even for compact results and grazing sphere crossings.
        radial = dot(y[:, :3], first[:, :3])
        final = dot(end[:, :3], after.rate[:, :3])
        radius = norm(end[:, :3])
        event = ((radial*final <= 0) | (radius <= R) | (radius >= model.ceiling)
                 | (end[:, 9] >= 40100))
        for k in np.flatnonzero(accepted & event):
            i = ids[k]
            stop[i], peak = events(y[k], end[k], first[k], after.rate[k], h[k], model.ceiling)
            if peak is not None:
                if norm(peak) > norm(apex[i]):
                    apex[i] = peak
                if batch.paths:
                    paths[i].append(peak.tolist())

        live = ids[accepted]
        state[live] = end[accepted]
        rate[live] = after.rate[accepted]
        if model.residual_scale:
            residual[live] = after.residual[accepted]
        branch[ids] = np.where(accepted, after.branch, branch[ids])
        higher = live[norm(state[live, :3]) > norm(apex[live])]
        apex[higher] = state[higher, :3]
        if batch.paths:
            for i, position in zip(live, state[live, :3].tolist()):
                paths[i].append(position)
        stop[(stop == "") & (state[:, 7] > 200_000)] = "limit"

    results = []
    for i, row in enumerate(state):
        direction = rate[i, :3]
        if row[9] == 0.:
            # The geometric speed has a cusp at a vertical reflection.
            row[6] = 2*norm(apex[i]) - norm(model.start[i]) - norm(row[:3])
        if norm(direction) < 1e-14:
            direction = model.direction[i]
            stop[i] = "numerical"
        path = paths[i]
        # Trayzers budgets 1024 vertices per launch. Retain the exact apex.
        if len(path) > 1024:
            peak = max(range(len(path)), key=lambda j: dot(path[j], path[j]))
            keep = set(np.linspace(0, len(path)-1, 1023, dtype=int))
            path = [path[j] for j in sorted(keep | {peak})]
        results.append(Leg(str(stop[i] or "limit"), tuple(row[:3]), tuple(unit(direction)),
                           *row[6:], path, tuple(apex[i])))
    return results
