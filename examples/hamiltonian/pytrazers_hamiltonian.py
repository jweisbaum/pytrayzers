"""NumPy scalar Hamiltonian solver. Spatial derivatives include lateral gradients.

Normalised momentum p = n * direction, ds = group range increment.
dr/ds = p and dp/ds = grad(n²)/2. A midpoint step advances every live ray.
"""
from pytrazers import EARTH_KM as R, Leg, SolverSpec


class Solver:
    spec = SolverSpec("org.pytrazers.hamiltonian", "Scalar Hamiltonian", "0.1.0",
                      ("section", "sweep", "volume"))

    def prepare(self, run):
        self.medium = run.medium
        self.spatial = run.geometry == "volume"

    def trace_paths(self, batch):
        from pytrazers import trace_hops
        return trace_hops(self.trace, batch)

    def trace(self, batch):
        if not batch.launches:
            return []
        import numpy as np
        norm = lambda x: np.linalg.norm(x, axis=1)
        unit = lambda x: x / np.maximum(norm(x), 1e-14)[:, None]
        critical = 1.24e10 * batch.mhz**2
        x = np.array([a.start for a in batch.launches], dtype=float)
        p = np.array([a.direction for a in batch.launches], dtype=float)
        plane = np.cross(x, p)
        plane[norm(plane) < 1e-8] = 0
        plane = unit(plane)
        n = len(x)
        result = [None]*n
        path = [[] for _ in range(n)]
        apex = x.copy()
        totals = np.zeros((n, 4))
        ds = min(batch.step_km, 5.)
        delta = .5
        offsets = np.concatenate((np.eye(3), -np.eye(3))) * delta
        density = np.asarray(self.medium.ne_batch(x))
        initial = 1 - density/critical
        good = np.isfinite(initial) & (initial > 0)
        idx = np.flatnonzero(good)
        for i in np.flatnonzero(~good):
            result[i] = Leg("missing", x[i], p[i])
        p[idx] *= np.sqrt(initial[idx])[:, None]
        for _ in range(int(40100/ds)):
            if not len(idx):
                break
            pos, mom = x[idx], p[idx]
            mid = pos + .5*ds*mom
            probes = (mid[:, None, :]+offsets).reshape(-1, 3)
            # Keep central differences inside the model at ground and ceiling.
            probes = unit(probes)*np.clip(norm(probes), R, R+self.medium.top_km)[:, None]
            ne = np.asarray(self.medium.ne_batch(probes)).reshape(-1, 6)
            grad = -(ne[:, :3]-ne[:, 3:])/(2*delta*critical)
            if not self.spatial:
                normal = plane[idx]
                grad -= (grad*normal).sum(axis=1)[:, None]*normal
                vertical = norm(normal) == 0
                up = unit(mid[vertical])
                grad[vertical] = (grad[vertical]*up).sum(axis=1)[:, None]*up
            missing = ~np.isfinite(grad).all(axis=1)
            grad[missing] = 0.
            dp = .5*ds*grad
            midpoint_p = mom + .5*dp
            end = pos + ds*midpoint_p
            radius = norm(end)
            returned = radius <= R
            escaped = radius >= R+self.medium.top_km
            scale = np.ones(len(idx))
            boundary = returned | escaped
            if np.any(boundary):
                start_r = norm(pos[boundary])
                bound = np.where(returned[boundary], R, R+self.medium.top_km)
                fraction = abs(start_r-bound) / np.maximum(abs(start_r-radius[boundary]), 1e-14)
                scale[boundary] = np.clip(fraction, 0., 1.)
                hit = pos[boundary] + (end[boundary]-pos[boundary])*scale[boundary, None]
                end[boundary] = bound[:, None]*unit(hit)
            p[idx] = mom + dp*scale[:, None]
            x[idx] = end
            higher = norm(end) > norm(apex[idx])
            apex[idx[higher]] = end[higher]
            speed = norm(midpoint_p)
            arc = R*np.arctan2(norm(np.cross(pos, end)), (pos*end).sum(axis=1))
            step = ds*scale
            totals[idx] += np.column_stack([step*speed, step, step*speed**2, arc])
            done = missing | escaped | returned
            if batch.paths:
                for i, point in zip(idx, end.tolist()):
                    path[i].append(point)
            for k in np.flatnonzero(done):
                i = idx[k]
                status = "missing" if missing[k] else "escape" if escaped[k] else "ground"
                if status == "ground" and totals[i, 0] <= 0:
                    status = "numerical"
                result[i] = Leg(status, x[i], unit(p[i:i+1])[0],
                                *totals[i], path[i], apex[i])
            idx = idx[~done]
        for i in idx:
            result[i] = Leg("limit", x[i], unit(p[i:i+1])[0],
                            *totals[i], path[i], apex[i])
        # Stay within Trayzers' shared path buffer for long fan and map legs.
        for ray in result:
            if len(ray.path) > 1024:
                keep = set(np.linspace(0, len(ray.path)-1, 1023, dtype=int))
                keep.add(norm(np.asarray(ray.path)).argmax())
                ray.path = [ray.path[i] for i in sorted(keep)]
        return result
