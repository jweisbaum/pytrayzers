---
name: create-raytracer
description: Build, port and test Python ionospheric HF raytracers for Trayzers with the pytrazers SDK. Use for new solvers, solver packages or adapters for existing propagation equations. Skip graphics rendering and changes to the native Rust engine.
---

# Create a Trayzers raytracer

Deliver a runnable solver, focused tests, and the exact Trayzers registration settings. For a starter-only request, keep the wizard's example and identify its mirror approximation.

## Choose the model and target

- Extract the equations or reference implementation, geometry, modes, backend, dependencies and output location from the request. Infer routine naming and packaging details. If the physics is unspecified, distinguish a starter from a complete solver. Clarify a consequential ambiguity before claiming fidelity to a named method.
- Use the user's Python 3.10+ interpreter throughout. The checkout is [pytrayzers](https://github.com/jweisbaum/pytrayzers). The import is **pytrazers**. Commands below use `python` for the chosen executable, often `.venv/bin/python` or `.venv\Scripts\python.exe`.
- Verify the worker can import the SDK from outside the checkout. A successful checker run from the repository root can hide a missing install. For a virtual environment, check with isolated imports.

```sh
python -I -c "import sys, pytrazers.new, pytrazers.check; print(sys.executable, pytrazers.__file__)"
```

If needed, create a project virtual environment and install the SDK with `python -m pip install -e /path/to/pytrayzers`. Use a checkout with both commands. Declare extra dependencies in the solver's own package.

## Create the solver

For a new package, run the wizard noninteractively. Substitute the actual short name, display name, mode (`scalar` or `ox`) and parent directory.

```sh
python -m pytrazers.new sky-path --name "Sky Path" --modes scalar --output examples
```

The short name starts with a lowercase letter and uses lowercase letters, digits and single hyphens. This creates `examples/sky-path/pytrazers_sky_path.py`, `pyproject.toml` and `README.md`. Check for directory and entry point collisions. Preserve existing work. If the initial check fails, inspect the files the wizard saved before retrying. For a port, wrap the user's existing code in place when appropriate. A single local file can expose a factory without packaging.

Implement the requested equations in `Solver.trace_leg` or replace `trace` with batched integration. Remove obsolete mirror code and instructions. The starter's O and X trajectories are identical. Implement mode-specific physics when promising magnetic splitting.

Choose the closest example in the SDK checkout as needed.

| Need | Source |
| --- | --- |
| Standard-library scalar propagation, path thinning | `examples/snell/pytrazers_snell.py` |
| Batched NumPy gradients and sphere crossings | `examples/hamiltonian/pytrazers_hamiltonian.py` |
| Adaptive O/X integration | `examples/pyrayhf/pytrazers_pyrayhf/` and `pytrazers/numerics/` |
| Separate scalar and paired factories | `examples/pharlap-like/` |

Keep the SDK and other solvers independent. For a package with relative imports, register the factory under `[project.entry-points."pytrazers.raytracers"]`, update setuptools package discovery and test the installed entry. Retain applicable attributions and document external build requirements.

## Respect the worker contract

Read `pytrazers/__init__.py` for dataclasses and `pytrazers/_contract.py` for wire checks when needed.

- Expose a no-argument factory (default `Solver`) with a unique, stable `SolverSpec`. Declare only implemented geometries. Use `("scalar",)` or `("O", "X")` per registration. A batch may contain a single mode, repeated bearings or launches in any order.
- Use optional `prepare(run)` once per job. In `trace(batch)`, read `batch.mhz` on every call. Respect `step_km` and applicable `tolerance`. Scope caches to the run and include frequency and mode for quantities that depend on them. Use `close()` for cleanup if needed. For GPU support honor `run.backend`, synchronize and set `self.used_backend` per batch.
- `section` constrains motion to a great-circle plane. A 2.5D `sweep` has a separate vertical plane for each bearing. A 3D `volume` allows lateral bending. A frequency sweep reuses a worker at successive frequencies.
- Positions are ECEF km. Use `EARTH_KM` and ceiling radius `EARTH_KM + run.medium.top_km`. The example fan and tests pass only `run.medium` and `run.geometry` to `prepare`.
- Query `run.medium.ne_batch(points)` in electrons/m³ and `run.medium.field_batch(points)` in ECEF tesla on the worker thread. GIS, ICON SAMI3 and WAM-IPE Archive use this same interface. Treat NaN density as missing data. Keep invalid probes out of the batch and isolate failed rays.
- Return one finite `Leg` per launch in original order. Trace just the current leg. Trayzers handles reflections, soil loss, further hops and homing. Use the forward unit direction at the endpoint. Interpolate crossings of ground and ceiling. Use `ground`, `escape`, `missing`, `limit`, `numerical` or `unsupported` as appropriate.
- Ground arrivals point inward, end within 0.01 km of the Earth radius and have positive geometric, group and phase lengths. Track nonnegative surface range separately. Supply the apex even for compact probes. When `batch.paths` is true, include intermediate vertices for ground returns and retain the turning region when thinning to Trayzers' budget of 1,024 vertices per launch. Leave `absorption_db` unset unless the solver computes it.

## Verify the finished implementation

Run checks **after** replacing the starter. Use `--factory` for another local factory. Check each advertised entry separately.

```sh
python -m pytrazers.check examples/sky-path/pytrazers_sky_path.py
python -m pytrazers.check examples/sky-path/pytrazers_sky_path.py --case homing -v
```

- Diagnose failures with `--case 2d`, `3d`, `homing` or `range` and `-v`. Review stops and skips. The checker accepts any valid stop and skips unsupported cases. A sweep-only solver skips all four and the command exits nonzero.
- For declared `sweep` support, also run [scripts/check_sweep.py](scripts/check_sweep.py) from this skill directory with the same interpreter and an absolute solver path or installed `entry:name`. It checks compact and plotted rays on multiple bearings. The four SDK cases omit this geometry.
- For an installed package, use `python -m pip install -e examples/sky-path` and `python -m pytrazers.check entry:sky-path` in the selected development environment. Avoid replacing an unrelated installed solver.
- Add and run a deterministic test specific to the model. Compare against an analytic limit, a reference trajectory or a convergence study with justified tolerances. Examples include straight-line vacuum escape, O/X agreement at zero field and a known turning height. Check compact versus plotted endpoints and apex. Compatibility alone cannot establish accuracy.
- For repository examples, follow `tests/test_examples.py` and run `python -m unittest discover -s tests -v`. These tests find **installed** examples and expect all three geometries. Test a local-only file directly. For a deliberately limited solver, prefer a standalone project unless the user specifies another location.

Update the solver README with assumptions, installation, test commands and limitations. Report the files, actual check results, skipped or untested behavior, and any approximations. Give the interpreter path from `sys.executable`, absolute solver file and factory or verified `entry:name` for **Settings → Python raytracers → Manage**. Mention **Great-circle only** for section-only solvers and rechecking registration after capability changes.
