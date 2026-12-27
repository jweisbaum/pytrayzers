"""PyRayHF phase-index gradient ray tracing."""
from pytrazers import SolverSpec
from pytrazers.numerics import PlasmaSolver

GEOMETRIES = ("section", "sweep", "volume")


class Solver(PlasmaSolver):
    spec = SolverSpec("org.pytrazers.pyrayhf", "PyRayHF", "0.1.0", GEOMETRIES, ("O", "X"))

    def prepare(self, run):
        from .model import Gradient
        super().prepare(run)
        self.model = Gradient
