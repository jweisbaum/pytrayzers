"""Compiled CPU examples. Imports and JIT work are deferred until a run."""
from pytrazers import SolverSpec
from pytrazers_hamiltonian import Solver as Scalar
from pytrazers_ionotrace import Solver as Magnetic

GEOMETRIES = ("section", "sweep", "volume")


class Hamiltonian(Scalar):
    spec = SolverSpec("org.pytrazers.hamiltonian-numba", "Hamiltonian (Numba)",
                      "0.1.0", GEOMETRIES, shared_fields=("ne",))

    def prepare(self, run):
        super().prepare(run)
        self.grid = getattr(run.medium, "grids", {}).get("ne")
        if self.grid is not None:
            from . import kernels
            kernels.configure(run)
            self.grid = kernels.arrays(self.grid)

    def trace(self, batch):
        if self.grid is None or not batch.launches:
            return super().trace(batch)
        from .kernels import integrate
        return integrate(self.grid, self.medium, self.spatial, batch)


class IonoTrace(Magnetic):
    spec = SolverSpec("org.pytrazers.ionotrace-numba", "IonoTrace (Numba)",
                      "0.1.0", GEOMETRIES, ("O", "X"), shared_fields=("ne", "field"))

    def prepare(self, run):
        super().prepare(run)
        grids = getattr(run.medium, "grids", {})
        if grids:
            from . import kernels
            kernels.configure(run)
            for grid in grids.values():
                grid.batch_kernel = kernels.sampler(grid)
            if "ne" in grids and "field" in grids:
                from .ionotrace import CompiledOT
                self.model = CompiledOT
