"""IonoTrace OT 75-76 ray tracing."""
from pytrazers import SolverSpec
from pytrazers.numerics import PlasmaSolver

GEOMETRIES = ("section", "sweep", "volume")


class Solver(PlasmaSolver):
    spec = SolverSpec("org.pytrazers.ionotrace", "IonoTrace", "0.1.0", GEOMETRIES, ("O", "X"))

    def prepare(self, run):
        from .model import OT7576
        super().prepare(run)
        self.model = OT7576
