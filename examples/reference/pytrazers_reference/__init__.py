"""Trayzers methods K, L, M, N and P. Registration only needs the SDK."""
from pytrazers import SolverSpec

GEOMETRIES = ("section", "sweep", "volume")
MAGNETIC = ("O", "X")


class _Solver:
    def prepare(self, run):
        # Import the numerical code only when a job starts.
        from .rays import trace
        self.run = run
        self.integrate = trace

    def trace(self, batch):
        if not batch.launches:
            return []
        return self.integrate(self.model(self.run, batch))


class PharlapLike(_Solver):
    spec = SolverSpec("org.pytrazers.pharlap-like", "PHaRLAP-like · Coleman", "0.1.0",
                      ("section", "sweep"))

    def prepare(self, run):
        from .pharlap_like import Coleman
        super().prepare(run)
        self.model = Coleman


class PharlapLike3D(_Solver):
    spec = SolverSpec("org.pytrazers.pharlap-like-3d", "PHaRLAP-like · Haselgrove", "0.1.0",
                      ("volume",), MAGNETIC)

    def prepare(self, run):
        from .pharlap_like import Haselgrove
        super().prepare(run)
        self.model = Haselgrove


class PyRayHF(_Solver):
    spec = SolverSpec("org.pytrazers.pyrayhf", "PyRayHF", "0.1.0", GEOMETRIES, MAGNETIC)

    def prepare(self, run):
        from .pyrayhf import Gradient
        super().prepare(run)
        self.model = Gradient


class AURay(_Solver):
    spec = SolverSpec("org.pytrazers.au-ray", "AU-Ray", "0.1.0", GEOMETRIES, MAGNETIC)

    def prepare(self, run):
        from .auray import Booker
        super().prepare(run)
        self.model = Booker


class IONORT(_Solver):
    spec = SolverSpec("org.pytrazers.ionort", "IONORT", "0.1.0", GEOMETRIES, MAGNETIC)

    def prepare(self, run):
        from .ionort import ColdPlasma
        super().prepare(run)
        self.model = ColdPlasma


class IonoTrace(_Solver):
    spec = SolverSpec("org.pytrazers.ionotrace", "IonoTrace", "0.1.0", GEOMETRIES, MAGNETIC)

    def prepare(self, run):
        from .ionotrace import OT7576
        super().prepare(run)
        self.model = OT7576
