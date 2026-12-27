"""PHaRLAP-like Coleman and Haselgrove ray tracing."""
from pytrazers import SolverSpec
from pytrazers.numerics import PlasmaSolver

GEOMETRIES = ("section", "sweep", "volume")


class Solver(PlasmaSolver):
    spec = SolverSpec("org.pytrazers.pharlap-like", "PHaRLAP-like · scalar", "0.1.0",
                      GEOMETRIES)

    def prepare(self, run):
        from .model import Coleman, Haselgrove
        super().prepare(run)
        self.model = Haselgrove if run.geometry == "volume" else Coleman


class MagneticSolver(PlasmaSolver):
    spec = SolverSpec("org.pytrazers.pharlap-like-3d", "PHaRLAP-like · Haselgrove", "0.1.0",
                      GEOMETRIES, ("O", "X"))

    def prepare(self, run):
        from .model import Haselgrove
        super().prepare(run)
        self.model = Haselgrove
