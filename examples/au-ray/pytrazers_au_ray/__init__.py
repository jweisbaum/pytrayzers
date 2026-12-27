"""AU-Ray Appleton–Hartree and Booker ray tracing."""
from pytrazers import SolverSpec
from pytrazers.numerics import PlasmaSolver

GEOMETRIES = ("section", "sweep", "volume")


class Solver(PlasmaSolver):
    spec = SolverSpec("org.pytrazers.au-ray", "AU-Ray", "0.1.0", GEOMETRIES, ("O", "X"))

    def prepare(self, run):
        from .model import Booker
        super().prepare(run)
        self.model = Booker
