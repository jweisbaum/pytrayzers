# pytrazers

Write an ionospheric raytracer in a Python environment you control and run it in [Trayzers](https://github.com/jweisbaum/trayzers/tree/feature/pytrazers). The repository is named **pytrayzers**. The package, import and worker are **pytrazers**.

The SDK runs on Python 3.10+ and has no third-party runtime dependencies. Trayzers launches your chosen interpreter for each job. Your solver integrates batches of ray legs. Trayzers supplies the atmosphere, ground data and launch directions, handles reflections and homing, and draws and benchmarks the results.

## Install

Use an existing environment or create one. Run these commands from a checkout of this repository. The examples are separate packages.

```sh
git clone --branch feature/pytrazers https://github.com/jweisbaum/pytrayzers.git
cd pytrayzers
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

On Windows the interpreter is `.venv\Scripts\python.exe`. For a different environment use the path reported by `python -c "import sys; print(sys.executable)"` there.

| Optional installation | Trayzers source | Use |
| --- | --- | --- |
| `.venv/bin/python -m pip install -e examples/snell` | `entry:snell` | Scalar spherical Snell quadrature. Standard library. Great-circle sections and 2.5D maps |
| `.venv/bin/python -m pip install -e examples/hamiltonian` | `entry:hamiltonian` | Scalar midpoint Hamiltonian integration with NumPy. Supports sections, 2.5D and 3D gradients |

Each environment can have its own SDK installation and its own solver dependencies. Both examples are educational. Snell treats the profile above each launch as horizontally uniform. The Hamiltonian solver uses a fixed step and finite differences. Neither models magnetoionic splitting. Validate convergence and physical assumptions before relying on predictions.

## Connect to Trayzers

1. In the feature build, open **Settings → Python raytracers → Manage**. Choose the environment's exact Python executable. Selecting the virtual environment's executable preserves its packages.
2. Choose a local solver file and its factory name, or enter one of the entry point names above. Assign a recognizable label. **Trust, check and save** runs local code with your user permissions. Only use environments and solvers you trust.
3. Choose the label in a raytrace or coverage map, or in **Library → Benchmark**. Select **Great-circle only** for a section-only solver. Either and non-great-circle slices need volume support.
4. Edit your file and start a new job. Each run launches a fresh process. After changing the solver's capabilities, check the registration again.

## Implement a solver

Start with [the complete Snell solver](examples/snell/pytrazers_snell.py) or [the NumPy example](examples/hamiltonian/pytrazers_hamiltonian.py). This small adapter shows how to call your own function.

```python
from pytrazers import SolverSpec

class Solver:
    spec = SolverSpec("org.example.research", "Research solver", "1.0",
                      geometries=("section", "sweep", "volume"))

    def prepare(self, run):
        from my_physics import make_integrator
        self.integrator = make_integrator(run.medium, run.geometry)

    def trace(self, batch):
        return self.integrator.solve(batch.launches, batch.mhz, batch.paths)
```

The factory takes no arguments. The worker imports it and reads its spec during registration. Load expensive dependencies in the optional `prepare(run)` hook. An optional `close()` releases resources during orderly shutdown. Regular stdout and stderr are available for diagnostics.

* `run` carries `geometry`, `epoch` (UTC Unix seconds), `model`, `top_km`, `max_hops`, `backend`, `threads`, `buffer_bytes` and the frozen `medium`.
* Geometry `section` constrains rays to the specified great-circle plane. `sweep` means independent vertical planes around the transmitter. `volume` allows full spatial trajectories. Frequency sweeps call the same worker for successive batches at individual frequencies.
* `batch` has `mhz`, `step_km`, `tolerance`, `paths` and `launches`. Each [Launch](pytrazers/__init__.py) holds an Earth-centered Earth-fixed (ECEF) start position in km, outward unit direction, mode and one-based ground hop. Earth radius is 6,371.0088 km. A solver may declare `modes=("O", "X")` to receive both modes. Each mode continues independently after reflection.
* Return exactly one [Leg](pytrazers/__init__.py) per launch, in order. Supply ECEF end position, **forward** unit direction and a stop of `ground`, `escape`, `missing`, `limit`, `numerical` or `unsupported`. A ground return ends on the Earth sphere. Provide positive geometric, group and phase distances and nonnegative surface range, all in km. When `paths` is true include the intermediate vertices, including the turning region. Supply the apex for compact results.
* Optional `absorption_db` replaces the default empirical absorption for that leg. Leave ground loss to Trayzers. It applies soil-dependent loss once per intermediate reflection. A ray that ducts before returning to ground is still one leg.
* The default backend is CPU. GPU-capable solvers declare `backends=("cpu", "gpu")`, honor the requested policy (`auto`, `cpu` or `gpu`), synchronize device work before returning and set `self.used_backend` to the backend actually used for each batch. Device use is self-reported.

### Field and soil lookups

```python
density = run.medium.ne_batch(positions_km)           # electrons/m³
magnetic = run.medium.field_batch(positions_km)      # ECEF tesla
soil = run.medium.ground_at(40.0, -96.0)             # degrees, east positive
print(soil.conductivity_s_m, soil.relative_permittivity, soil.source)
coast = run.medium.ground_batch([40.0, 0.0], [-96.0, -30.0])
```

The scalar methods are `ne(position)`, `field(position)` and `ground_at(lat, lon)`. Query vectors in batches to reduce round trips. These synchronous calls use the original Rust field evaluators through shared buffers. Make calls from the worker's calling thread. Copy the samples before distributing calculations to additional processes. Missing density is NaN.

### Package an implementation

Give your project its own dependencies and register a factory in its `pyproject.toml`. A local file needs no packaging.

```toml
[project]
name = "research-rays"
version = "1.0.0"
dependencies = ["pytrazers>=0.1,<0.2"]

[project.entry-points."pytrazers.raytracers"]
research = "research_rays:Solver"
```

Install it with the chosen interpreter's `-m pip install -e .`, then enter `entry:research` in Trayzers. The worker only loads the selected factory.

## Verify

After installing the SDK, run `python -m unittest discover -s tests -v` in that environment. Optional example tests run for the installed packages. The [app integration fixture](https://github.com/jweisbaum/trayzers/blob/feature/pytrazers/tests/python_solver.py) exercises a local file, O/X paths, earth and soil lookups and saved benchmark results.
