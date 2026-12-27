# pytrazers

Write an ionospheric raytracer in a Python environment you control and run it in [Trayzers](https://github.com/jweisbaum/trayzers). The repository is named **pytrayzers**. The package, import and worker are **pytrazers**.

The SDK runs on Python 3.10+ and has no third-party runtime dependencies. Trayzers launches your chosen interpreter for each job. Your solver integrates batches of ray legs. Trayzers supplies the atmosphere, ground data and launch directions, handles reflections and homing, and draws and benchmarks the results.

## Install

Use an existing environment or create one. Run these commands from a checkout of this repository. The examples are separate packages.

```sh
git clone https://github.com/jweisbaum/pytrayzers.git
cd pytrayzers
python3 -m venv .venv
.venv/bin/python -m pip install -e .
```

On Windows the interpreter is `.venv\Scripts\python.exe`. For a different environment use the path reported by `python -c "import sys; print(sys.executable)"` there.

| Optional installation | Trayzers source | Use |
| --- | --- | --- |
| `.venv/bin/python -m pip install -e examples/toy` | `entry:toy` | Two straight segments and a spherical mirror. Standard library |
| `.venv/bin/python -m pip install -e examples/snell` | `entry:snell` | Scalar spherical Snell quadrature. Standard library. Great-circle sections and 2.5D maps |
| `.venv/bin/python -m pip install -e examples/hamiltonian` | `entry:hamiltonian` | Scalar midpoint Hamiltonian integration with NumPy. Supports sections, 2.5D and 3D gradients |
| `.venv/bin/python -m pip install -e examples/reference` | See below | PHaRLAP-like, PyRayHF, AU-Ray, IONORT and IonoTrace with NumPy |

Each environment can have its own SDK installation and solver dependencies. Snell treats the profile above each launch as horizontally uniform. The scalar Hamiltonian example uses a fixed step and finite differences. Both omit magnetic splitting.

## Check a solver during development

Run the four compatibility checks with the Python interpreter you plan to use in Trayzers. From this checkout you can try the toy solver without installing anything.

```sh
python -m pytrazers.check examples/toy/pytrazers_toy.py
```

Use a local file or an installed entry point. The default factory is `Solver`. To debug one case, add `--case` and `-v`.

```sh
python -m pytrazers.check my_solver.py
python -m pytrazers.check my_solver.py --factory MySolver --case homing -v
python -m pytrazers.check entry:snell --case range -v
```

| Case | Calls made to your solver |
| --- | --- |
| `2d` | One direction in a vertical section at 10 MHz, with paths requested |
| `3d` | One 10 MHz volume configuration with four bearings and two elevations, replayed in shuffled order |
| `homing` | Three compact elevation probes for a 1,000 km link at 10 MHz, then one replay with paths requested |
| `range` | The same link at 8, 10 and 12 MHz in a single worker session |

Each case starts a fresh SDK worker with a synthetic atmosphere, magnetic field and soil. The checker validates registration, backend reporting, one `Leg` per launch, field types, path vertices and the binary records Trayzers reads. Paired solvers receive O and X for each initial direction. The 3D replay can detect misplaced results when the same records recur. Identical records cannot be distinguished.

Trayzers owns the homing search. The checker exercises its Python call pattern and replays the nearest ground return, or the first probe if none returns. **Any valid stop can pass.** A pass says nothing about numerical accuracy, coverage or whether the receiver was reached.

Failures identify the case, batch and offending field when available. Verbose mode shows launch vectors, leg data, vertex counts, sample counts and solver logs. Use `--timeout 300` to extend the default 120 seconds per case. Homing prefers `section` and falls back to `volume`. Unsupported cases are skipped. The command exits nonzero if any case fails or none can run.

## Try the examples without Trayzers

[The toy solver](examples/toy/pytrazers_toy.py) reflects a ray at 250 km and returns the first ground intersection. A lower model ceiling ends the leg in escape. The mirror ignores frequency, density and magnetic field. Its geometric, group and phase lengths are equal.

After installing the SDK, run these commands from the repository root.

```sh
.venv/bin/python -m pip install -e examples/toy -e examples/reference
.venv/bin/python examples/fan.py toy
.venv/bin/python examples/fan.py pharlap-like
.venv/bin/python examples/fan.py ionotrace --mhz 10
```

[The fan](examples/fan.py) launches east from the equator at four elevations. It uses a synthetic Chapman layer and a tilted magnetic field. Pass any installed example's name without `entry:`. At 10 MHz and 20° elevation, IonoTrace returns the ordinary ray at about 1,182 km and the extraordinary ray at about 1,176 km. The toy returns one ray at about 1,175 km.

### Reference examples

One optional distribution installs the following CPU solvers. The equations and integration methods follow [trayzerses_raytracers at fd5260a](https://github.com/jweisbaum/trayzerses_raytracers/tree/fd5260a32fa74e5806b2662c1f1e87f0fef9a12e). The Python code runs independently of the Rust checkout.

| Trayzers source | Model | Integration |
| --- | --- | --- |
| `entry:pharlap-like` | [K · PHaRLAP-like](examples/reference/pytrazers_reference/pharlap_like.py) scalar Coleman sections and sweeps | Bogacki–Shampine 5(4) |
| `entry:pharlap-like-3d` | [K · PHaRLAP-like](examples/reference/pytrazers_reference/pharlap_like.py) Haselgrove O/X volumes | Bogacki–Shampine 5(4) |
| `entry:pyrayhf` | [P · PyRayHF](examples/reference/pytrazers_reference/pyrayhf.py) phase-index gradient using the angle between the field and local vertical | Dormand–Prince RK45 |
| `entry:au-ray` | [L · AU-Ray](examples/reference/pytrazers_reference/auray.py) Appleton–Hartree, switching to Booker above X = (fp/f)² = 0.1 in a magnetic field | Cash–Karp 5(4) |
| `entry:ionort` | [M · IONORT](examples/reference/pytrazers_reference/ionort.py) implicit cold-plasma Hamiltonian | RK4 startup, Adams predictor–corrector |
| `entry:ionotrace` | [N · IonoTrace](examples/reference/pytrazers_reference/ionotrace.py) OT 75-76 with analytic index derivatives | RK4 startup, Adams predictor–corrector |

Trayzers fixes the mode set at registration, so PHaRLAP-like has separate scalar and O/X entries. The other four trace both modes in all three geometries. Sections and sweeps constrain motion to the launch plane. Volumes allow lateral bending. With zero field both modes reduce to the scalar equations.

The [integrators](examples/reference/pytrazers_reference/steps.py) advance live rays in batches with independent step sizes. [Event handling](examples/reference/pytrazers_reference/rays.py) interpolates turns and boundary crossings, including when path storage is off. NumPy keeps the work on the CPU alongside the worker's synchronous field queries. The active batch can change size at every step. No JAX installation or GPU is required.

These are educational implementations. Protocol 1 supplies no collision profile, so the examples use collisionless propagation and leave absorption and reflections to Trayzers. O/X modes continue independently, including at AU-Ray ground bounces. The step controllers, sample spacing and path thinning can differ from the Rust implementations. Check convergence before relying on predictions. Upstream credits are in the [PyRayHF](examples/reference/LICENSE-PYRAYHF) and [IonoTrace](examples/reference/LICENSE-IONOTRACE) notices.

## Connect to Trayzers

1. In Trayzers, open **Settings → Python raytracers → Manage**. Choose the environment's exact Python executable. Selecting the virtual environment's executable preserves its packages.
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

After installing the SDK, run `python -m unittest discover -s tests -v` in that environment. Optional example tests run for the installed packages. The [reference tests](tests/test_reference.py) compare range, apex, geometric, group and phase lengths and cross-plane displacement against a frozen Rust run. The [app integration fixture](https://github.com/jweisbaum/trayzers/blob/main/tests/python_solver.py) exercises a local file, O/X paths, earth and soil lookups and saved benchmark results.
