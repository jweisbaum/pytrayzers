"""Optional NumPy integration for batched plasma models."""


class PlasmaSolver:
    """In prepare(), call super().prepare(run) and set self.model to a Plasma subclass."""

    def prepare(self, run):
        # Import the numerical code only when a job starts.
        from .rays import trace
        self.run = run
        self.integrate = trace

    def trace(self, batch):
        if not batch.launches:
            return []
        return self.integrate(self.model(self.run, batch))
