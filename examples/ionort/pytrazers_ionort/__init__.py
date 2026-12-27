"""IONORT cold-plasma Hamiltonian ray tracing."""
from pytrazers import SolverSpec
from pytrazers.numerics import PlasmaSolver

GEOMETRIES = ("section", "sweep", "volume")


class Solver(PlasmaSolver):
    spec = SolverSpec("org.pytrazers.ionort", "IONORT", "0.1.0", GEOMETRIES, ("O", "X"))

    def prepare(self, run):
        from .model import ColdPlasma
        super().prepare(run)
        self.model = ColdPlasma
