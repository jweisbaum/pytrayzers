"""Public API. All distances are km, ECEF vectors are right-handed."""
from dataclasses import dataclass, field
from typing import Iterable

__version__ = "0.1.1"
EARTH_KM = 6371.0088
Vector = tuple[float, float, float]


@dataclass(frozen=True)
class SolverSpec:
    id: str
    name: str
    version: str
    geometries: tuple[str, ...] = ("section",)
    modes: tuple[str, ...] = ("scalar",)
    backends: tuple[str, ...] = ("cpu",)
    shared_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class Soil:
    relative_permittivity: float
    conductivity_s_m: float
    source: str


@dataclass(frozen=True)
class Launch:
    start: Vector
    direction: Vector
    mode: str
    hop: int


@dataclass(frozen=True)
class Batch:
    launches: list[Launch]
    mhz: float
    step_km: float
    tolerance: float
    paths: bool
    max_hops: int = 1  # Absolute last hop requested in this batch.


@dataclass
class Leg:
    """One result per launch, in input order. Direction points along travel."""
    stop: str
    end: Vector
    direction: Vector
    length_km: float = 0.0
    group_km: float = 0.0
    phase_km: float = 0.0
    range_km: float = 0.0
    path: Iterable[Vector] = field(default_factory=tuple)
    apex: Vector | None = None
    absorption_db: float | None = None
    spreading_km: float | None = None


from ._trz import read_trz, sample_ionosphere, write_trz

from .hops import reflected, trace_hops
