# pytrazers

Write an ionospheric raytracer in a Python environment you control and run it in [Trayzers](https://github.com/jweisbaum/trayzers). The repository is named **pytrayzers**. The package, import and worker are **pytrazers**.

The SDK runs on Python 3.10+ and uses only the standard library. Trayzers launches your chosen interpreter for each job. A solver can return a single leg per launch or propagate several hops in one batch. Trayzers supplies the atmosphere, ground data and launches, checks each bounce, handles homing, scores arrivals and builds map rasters. The SDK works without NumPy or Numba.

[Install](#install) · [Performance and multi-hop tracing](docs/performance.md) · [Create a raytracer](#create-a-new-example) · [Claude Code and Codex](#create-a-raytracer-with-claude-code-or-codex) · [Test a solver](#check-a-solver-during-development) · [PHaRLAP and MEX files](#native-pharlap-and-mex-files) · [Import and export .trz](#import-and-export-trz-files) · [Plot rays with Matplotlib](#plot-rays-with-matplotlib) · [Connect to Trayzers](#connect-to-trayzers) · [Run the test suite](#verify)

## Install

Create a virtual environment, install the SDK and run the four compatibility checks on the toy solver. This first check uses the local file and needs no example package or running Trayzers app.

```sh
git clone https://github.com/jweisbaum/pytrayzers.git
cd pytrayzers
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m pytrazers.check examples/toy/pytrazers_toy.py
```

Expect `4 passed, 0 failed, 0 skipped`. Run the remaining commands from the repository root. On Windows, use `.venv\Scripts\python.exe` in place of `.venv/bin/python`. In an activated environment, `python` works throughout.

### Install individual examples

Each example is an independent package. Install just the ones you need. The five NumPy reference implementations now share [`pytrazers.numerics`](pytrazers/numerics/) in the SDK.

**Upgrading from the old `examples/reference` bundle?** Remove the old distribution with `.venv/bin/python -m pip uninstall pytrazers-reference`, reinstall the SDK with `.venv/bin/python -m pip install -e .`, then install your examples below. This avoids duplicate entry points. Existing Trayzers source names still work.

| Optional installation | Trayzers source | Use |
| --- | --- | --- |
| `.venv/bin/python -m pip install -e examples/toy` | `entry:toy` | Two straight segments and a spherical mirror. Standard library |
| `.venv/bin/python -m pip install -e examples/snell` | `entry:snell` | Scalar spherical quadrature in planes and vector Snell refraction in 3D. Standard library |
| `.venv/bin/python -m pip install -e examples/hamiltonian` | `entry:hamiltonian` | Scalar midpoint Hamiltonian integration with NumPy. Supports sections, 2.5D and 3D gradients |
| `.venv/bin/python -m pip install -e examples/pharlap-like` | `entry:pharlap-like`, `entry:pharlap-like-3d` | PHaRLAP-like scalar and O/X rays with NumPy |
| `.venv/bin/python -m pip install -e examples/pyrayhf` | `entry:pyrayhf` | PyRayHF phase-index gradient with NumPy |
| `.venv/bin/python -m pip install -e examples/au-ray` | `entry:au-ray` | AU-Ray Appleton–Hartree and Booker equations with NumPy |
| `.venv/bin/python -m pip install -e examples/ionort` | `entry:ionort` | IONORT cold-plasma Hamiltonian with NumPy |
| `.venv/bin/python -m pip install -e examples/ionotrace` | `entry:ionotrace` | IonoTrace OT 75-76 with NumPy |
| `.venv/bin/python -m pip install -e examples/pharlap-matlab` | `entry:pharlap-matlab`, `entry:pharlap-matlab-3d` | Native PHaRLAP scalar and O/X rays. Requires NumPy and a [one-time local build](#native-pharlap-and-mex-files) |

In sections and sweeps Snell assumes a horizontally uniform profile above each launch. In volumes it samples the local refractive-index gradient at each step. The scalar Hamiltonian example uses a fixed step and finite differences. It interpolates crossings at both ground and the model ceiling. Both solvers omit magnetic splitting and keep the apex when reducing plotted paths to 1,024 vertices.

## Speed up a solver

The [performance guide](docs/performance.md) shows how to profile field queries, add multi-hop propagation, use read-only atmospheric grids, and test protocol 1 compatibility. These options work independently. The checker and SDK need only the standard library.

For a quick three-hop sweep, install Snell and check it from the repository root.

```sh
.venv/bin/python -m pip install -e . -e examples/snell
.venv/bin/python -m pytrazers.check entry:snell --case sweep --hops 3 --profile
.venv/bin/python examples/fan.py snell --geometry sweep --hops 3 --map-trz sweep.trz
```

The [optional Numba examples](examples/numba/README.md) add two CPU entries. Install the local reference packages in the same command.

```sh
.venv/bin/python -m pip install --only-binary=numba,llvmlite,numpy -e . -e examples/hamiltonian -e examples/ionotrace -e examples/numba
.venv/bin/python -m pytrazers.check entry:hamiltonian-numba --case 3d --hops 3 --profile
.venv/bin/python -m pytrazers.check entry:ionotrace-numba --case sweep --hops 2 --profile
```

Use `entry:hamiltonian-numba` for compiled scalar integration and density interpolation. Use `entry:ionotrace-numba` for compiled O/X derivatives, density and approximate magnetic interpolation with NumPy step control. The first run includes JIT compilation. Compare both warm and cold runs against their reference entries in **Benchmark**. The analytic standalone fan has no mapped grids, so these entries use their reference equations there.

## Create a new example

From the repository root, run the guided setup with the interpreter you plan to use in Trayzers.

```sh
.venv/bin/python -m pytrazers.new
```

Enter a display name such as **Sky Path**. Press Enter to accept the suggested short name `sky-path`, scalar propagation and the `examples` parent directory. Review the file list and confirm. The command leaves existing directories untouched and runs the four standard checks and a 2.5D sweep on the new file.

| Generated file | What to edit |
| --- | --- |
| `examples/sky-path/pytrazers_sky_path.py` | Start with `MIRROR_KM`, then replace `Solver.trace_leg` with your equations. |
| `examples/sky-path/pyproject.toml` | Add dependencies for your solver. The `entry:sky-path` registration is already defined. |
| `examples/sky-path/README.md` | Follow the local testing and Trayzers setup instructions. |

The starter reflects rays from a 250 km spherical mirror and supports sections, 2.5D maps and 3D volumes. Choose `ox` to receive paired O/X launches. Both modes follow the same path until you implement mode-specific physics.

For a scripted setup, supply a short name to skip prompts. Start with a lowercase letter and use lowercase letters, digits and single hyphens. The optional `--output` names the parent directory. This command creates a separate O/X example.

```sh
.venv/bin/python -m pytrazers.new sky-pair --name "Sky Pair" --modes ox --output examples
```

To generate a multi-hop solver with local density lookups, use the following command. Pass `--shared-fields ne,field` only when interpolated magnetic vectors are acceptable. The default starter keeps host lookups and the one-leg interface.

```sh
.venv/bin/python -m pytrazers.new sky-fast --multi-hop --shared-fields ne
```

The wizard creates files and runs checks. Installation is optional. Select the generated file directly in Trayzers with factory `Solver`, or install and test the entry point for the guided example.

```sh
.venv/bin/python -m pip install -e examples/sky-path
.venv/bin/python -m pytrazers.check entry:sky-path
```

## Create a raytracer with Claude Code or Codex

Open this checkout after [installing the SDK](#install). Invoke [`create-raytracer`](.claude/skills/create-raytracer/SKILL.md) with the equations or existing code you want to use. For example, try one of these prompts.

**Claude Code**

```text
/create-raytracer Build Clear Sky, a scalar CPU solver for straight-line vacuum escape in all three geometries. Test the distance to the model ceiling at two elevations.
```

**Codex**

```text
$create-raytracer Build a new scalar solver called Gradient RK4 using the equations in examples/hamiltonian. Use fourth-order Runge–Kutta in all three geometries and test convergence as the step size decreases.
```

The skill uses the wizard, implements the requested model and runs the offline checks. It includes a [2.5D sweep check](.claude/skills/create-raytracer/scripts/check_sweep.py) for several bearings in one batch. Ask for a starter only if you want to keep the wizard's spherical mirror.

Both tools read the same folder. `.agents/skills/create-raytracer` links to `.claude/skills/create-raytracer`. If your checkout lacks symlink support, copy the complete folder into `.agents/skills/` for Codex. To use the skill in another project, copy the folder into that project's `.claude/skills/` or `.agents/skills/` and use a Python environment with the SDK installed.

## Check a solver during development

Run `python -m pytrazers.check` with a local file or an installed entry point in the environment you plan to use in Trayzers. For the generated solver, run all four checks or inspect one case with `--case` and `-v`.

```sh
.venv/bin/python -m pytrazers.check examples/sky-path/pytrazers_sky_path.py
.venv/bin/python -m pytrazers.check examples/sky-path/pytrazers_sky_path.py --case homing -v
```

The default local factory is `Solver`. Use `--factory` for a different class or function. For a package, use its installed `entry:` name.

```sh
.venv/bin/python -m pytrazers.check my_solver.py --factory MySolver --case 2d -v
.venv/bin/python -m pytrazers.check entry:snell --case range -v
```

| Case | Calls made to your solver |
| --- | --- |
| `2d` | One direction in a vertical section at 10 MHz, with paths requested |
| `3d` | One 10 MHz volume configuration with four bearings and two elevations, replayed in shuffled order |
| `homing` | Three compact elevation probes for a 1,000 km link at 10 MHz, then one replay with paths requested |
| `range` | The same link at 8, 10 and 12 MHz in a single worker session |

Use `--case sweep` for an additional 2.5D test with oblique bearings and both compact and plotted rays. Use `--hops 3` to exercise a solver's `trace_paths` method and `--protocol 1` separately to test the original interface. Add `--profile` for elapsed times and local and remote sample counts.

Each case starts a fresh SDK worker with a synthetic atmosphere, magnetic field and soil. The checker validates registration, backend reporting, each returned `Leg`, field types, path vertices and the binary records Trayzers reads. Paired solvers receive O and X for each initial direction. The 3D replay can detect misplaced results when the same records recur. Identical records cannot be distinguished.

Trayzers owns the homing search. The checker exercises its Python call pattern and replays the nearest ground return, or the first probe if none returns. **Any valid stop can pass.** A pass says nothing about numerical accuracy, coverage or whether the receiver was reached.

Failures identify the case, batch and offending field when available. Verbose mode shows launch vectors, leg data, vertex counts, sample counts and solver logs. Use `--timeout 300` to extend the default 120 seconds per case. Homing prefers `section` and falls back to `volume`. Unsupported cases are skipped. The command exits nonzero if any case fails or none can run.

## Native PHaRLAP and MEX files

Use `examples/pharlap-matlab` for the native **PHaRLAP 4.7.4** routines. If you want the independent NumPy implementation, install `examples/pharlap-like` instead. It needs no toolbox.

1. Obtain your own copy of the [PHaRLAP toolbox](https://www.dst.defence.gov.au/partner-with-us/access-our-technology). Extract the complete archive outside the repository. Set `PHARLAP_HOME` to the directory containing `mex/`, `src/` and `lib/`.
2. **Leave the MEX files in `$PHARLAP_HOME/mex/`.** MATLAB uses those files. The Python worker loads a local C bridge built from two headers in `src/C/` and the `libpropagation.a` and `libmaths.a` archives in `lib/<platform>/`. A set of `.mex*` files alone cannot build the Python example. See [MEX file placement and MATLAB setup](examples/pharlap-matlab/README.md#mex-files-for-matlab) for filenames and optional MATLAB commands.
3. Install GCC with `gfortran` and OpenMP for your Python architecture. The bridge supports Intel and Apple silicon Macs and x86-64 Linux, including WSL. Follow the [platform instructions](examples/pharlap-matlab/README.md#install-the-binaries).

If you extracted the toolbox to `$HOME/opt/pharlap_4.7.4`, run the following from the repository root. Adjust the first line for your installation.

```sh
export PHARLAP_HOME="$HOME/opt/pharlap_4.7.4"
.venv/bin/python -m pip install -e examples/pharlap-matlab
.venv/bin/python -m pytrazers_pharlap_matlab.build "$PHARLAP_HOME"
.venv/bin/python -m pytrazers.check entry:pharlap-matlab
.venv/bin/python -m pytrazers.check entry:pharlap-matlab-3d
```

The build prints the library path under `~/.local/lib/pytrazers/`. Both entries use that library. Choose `entry:pharlap-matlab` for scalar propagation or `entry:pharlap-matlab-3d` for paired O/X rays. The worker runs without MATLAB or MATLAB Engine. Keep the toolbox, MEX files and linked library outside Git.

## Benchmark support

Every example accepts `section`, `sweep` and `volume` jobs. Select **CPU** or **Auto** in Trayzers. After upgrading an existing example, check and save its registration again so Trayzers sees its current geometry support.

| Trayzers benchmark | Worker geometry |
| --- | --- |
| 3D single frequency | `volume` |
| 3D frequency sweep | `volume` at successive frequencies |
| 2D ray fan, homing solver, homing ranges | `section` for **Great-circle only**, `volume` for **Either** or off-great-circle searches |

The `sweep` geometry is for 2.5D coverage maps with independent vertical planes. A homing search can finish without a return if no launch in the selected frequency and elevation range reaches the receiver.

## Try the examples without Trayzers

[The toy solver](examples/toy/pytrazers_toy.py) reflects a ray at 250 km and returns the first ground intersection. A lower model ceiling ends the leg in escape. The mirror ignores frequency, density and magnetic field. Its geometric, group and phase lengths are equal.

After installing the SDK, run these commands from the repository root.

```sh
.venv/bin/python -m pip install -e examples/toy -e examples/pharlap-like -e examples/ionotrace
.venv/bin/python examples/fan.py toy
.venv/bin/python examples/fan.py pharlap-like --geometry section
.venv/bin/python examples/fan.py pharlap-like-3d --geometry volume
.venv/bin/python examples/fan.py ionotrace --mhz 10
```

[The fan](examples/fan.py) launches east from the equator at four elevations. It uses a synthetic Chapman layer and a tilted magnetic field. Pass any installed example's name without `entry:`. The examples default to `volume` here. At 10 MHz and 20° elevation, IonoTrace returns the ordinary ray at about 1,182 km and the extraordinary ray at about 1,176 km. The toy returns one ray at about 1,175 km.

### Reference examples

Each of these five CPU examples installs independently with the SDK and NumPy. The equations and integration methods follow [trayzerses_raytracers at fd5260a](https://github.com/jweisbaum/trayzerses_raytracers/tree/fd5260a32fa74e5806b2662c1f1e87f0fef9a12e). The Python code runs independently of the Rust checkout.

| Trayzers source | Model | Integration |
| --- | --- | --- |
| `entry:pharlap-like` | [K · PHaRLAP-like](examples/pharlap-like/pytrazers_pharlap_like/model.py) scalar Coleman sections and sweeps, scalar Haselgrove volumes | Bogacki–Shampine 5(4) |
| `entry:pharlap-like-3d` | [K · PHaRLAP-like](examples/pharlap-like/pytrazers_pharlap_like/model.py) Haselgrove O/X rays in all geometries | Bogacki–Shampine 5(4) |
| `entry:pyrayhf` | [P · PyRayHF](examples/pyrayhf/pytrazers_pyrayhf/model.py) phase-index gradient using the angle between the field and local vertical | Dormand–Prince RK45 |
| `entry:au-ray` | [L · AU-Ray](examples/au-ray/pytrazers_au_ray/model.py) Appleton–Hartree, switching to Booker above X = (fp/f)² = 0.1 in a magnetic field | Cash–Karp 5(4) |
| `entry:ionort` | [M · IONORT](examples/ionort/pytrazers_ionort/model.py) implicit cold-plasma Hamiltonian | RK4 startup, Adams predictor–corrector |
| `entry:ionotrace` | [N · IonoTrace](examples/ionotrace/pytrazers_ionotrace/model.py) OT 75-76 with analytic index derivatives | RK4 startup, Adams predictor–corrector |

Trayzers fixes the mode set at registration, so PHaRLAP-like has separate scalar and O/X entries. The other four trace both modes in all three geometries. Sections and sweeps constrain motion to the launch plane. Volumes allow lateral bending. With zero field both modes reduce to the scalar equations.

Each package defines its own equations and selects an integration method. The SDK's optional `pytrazers.numerics` module provides [field sampling](pytrazers/numerics/plasma.py) and [integration routines](pytrazers/numerics/steps.py) that advance live rays in batches with independent step sizes. [Event handling](pytrazers/numerics/rays.py) interpolates turns and boundary crossings, including when path storage is off. NumPy keeps the work on the CPU alongside the worker's synchronous field queries. The active batch can change size at every step. No JAX installation or GPU is required.

These are educational implementations. The SDK supplies no collision profile, so the examples use collisionless propagation and leave absorption and reflections to Trayzers. O/X modes continue independently, including at AU-Ray ground bounces. The step controllers, sample spacing and path thinning can differ from the Rust implementations. Check convergence before relying on predictions. Upstream credits are in the [PyRayHF](examples/pyrayhf/LICENSE-PYRAYHF) and [IonoTrace](examples/ionotrace/LICENSE-IONOTRACE) notices.

## Import and export .trz files

Use **Export** in Trayzers to save a completed slice or a 2.5D or 3D map with trajectories. Pytrazers imports the rays, their metrics and source information, and available ionosphere samples. It discards raster grids and rejects raster-only files.

Trayzers builds with the **Rays only** export option can reopen these maps. Choose **Show** to see the trajectories in **Rays**. Older builds require rasters, so keep the original desktop file if you use one of those builds.

### Plot rays with Matplotlib

Open the [example notebook](examples/plot_trz.ipynb) to see the rendered plots without installing anything. It reads [a sample 3D map](tests/data/volume.trz) with `read_trz()` and plots height against ground range. The 7 MHz ray returns to Earth twice. The 14 MHz ray reaches the model ceiling at 1,000 km.

To run the notebook locally, [install pytrazers](#install), then install the optional plotting tools and launch JupyterLab from the repository root.

```sh
.venv/bin/python -m pip install jupyterlab matplotlib numpy
.venv/bin/python -m jupyterlab examples/plot_trz.ipynb
```

Choose **Run → Run All Cells**. To plot the [2.5D sweep](tests/data/sweep.trz), replace `volume.trz` with `sweep.trz` in the first code cell and run all cells again. For your own 2.5D or 3D map, set `source` to the path of a `.trz` file that includes trajectories.

### Read and write rays in Python

To inspect the same 3D run and save a copy of its rays, start in the repository root.

```python
from pytrazers import read_trz, write_trz

result = read_trz("tests/data/volume.trz")
run, utc = result["Map"]
print(run["settings"]["geometry"], run["center"], utc)
for stream in run["paths"]:
    print(stream["method"], stream["mhz"], "MHz", len(stream["legs"]), "legs")
    for leg in stream["legs"]:
        if leg["count"]:
            apex = leg["points"][leg["peak"]]
            print(leg["launch"], leg["mode"], leg["stop"], apex)
print(write_trz("rays.trz", result))
```

Both functions accept strings and `Path` objects. Existing files stay intact. The writer returns the actual path, adding a suffix such as `-2` when needed.

* `result["Slice"]` holds the section, options, layers and failures. Each layer keeps its rays, visibility, color and optional homing range report. Ray points give `distance_km`, `height_km` and `cross_km` in the plotted slice.
* `result["Map"]` holds the ray run and its timestamp string. Keep station coordinates as decimal strings and external solver IDs as integers.

### Full rays in 2.5D and 3D maps

Both `Sweep` (2.5D) and `Volume` (3D) use `run["paths"]`. Each entry holds one `method`, one carrier frequency in `mhz` and an ordered list of `legs`. Each leg has the following fields.

* `points` holds full-precision ECEF `[x, y, z]` triples in km. `count` is the number of points. `peak` is the zero-based index of the highest point, or 0 for an empty leg. Update these fields if you edit the path.
* `launch` identifies a launch within the stream. `parent` is either `None` or the zero-based index of an earlier leg of the same launch. Follow parent links to recover a multi-hop path. Branches can share a parent.
* `source` distinguishes fan launches, homed paths and lower or upper diffraction paths. `mode`, `stop` and `metrics` retain polarization, termination reason, launch angles, hop and available link measurements. Check `metrics.get("unreported_mode", False)` before interpreting the mode of an exit leg.

For large maps, use `read_trz(path, lazy=True)` to keep point sequences in a read-only file mapping. The SDK still checks every stream and coordinate. Keep the source file unchanged while using these sequences. You can pass the result directly to `write_trz`. The default reader returns editable lists.

### Ionosphere samples

A slice ray or map leg can carry an optional `ionosphere` dictionary. Its `ne_m3` array holds electron density in electrons/m³ and `field_t` holds ECEF magnetic field vectors in tesla. Each available array has one entry per point in the same order. A missing sample is `None`. Keep these arrays aligned if you edit the points.

Desktop runs include ray metrics and source references. Trayzers can preserve samples from imported rays when you re-export them. Pytrazers leaves unavailable channels absent. When you have the original medium, use its batch lookups to attach the available channels.

```python
from pytrazers import sample_ionosphere

# Inside a solver with access to the original medium and ECEF vertices
samples = sample_ionosphere(medium, leg["points"])
if samples:
    leg["ionosphere"] = samples
```

For a slice, sample the ECEF vertices before projecting them into slice coordinates. The [fan example](examples/fan.py) shows both cases.

Geographic exports keep the version 2 binary trajectory streams and checksums. The pytrazers gzip header uses `method_ids` to identify the streams and optional `path_samples` indexed by stream and leg. Its 512 MiB uncompressed limit includes the samples. The binary coordinates can be larger. Lazy mode applies to coordinates only.

### JSON conversion and standalone examples

The command line includes every leg, point and available sample in the JSON file. Omit the destination to change just the extension. Expanded JSON can be much larger than the binary file.

```sh
.venv/bin/python -m pytrazers.trz import tests/data/sweep.trz sweep.json
.venv/bin/python -m pytrazers.trz export sweep.json edited.trz
```

To create new files from Python, try the [fan example](examples/fan.py) with the toy solver installed.

```sh
.venv/bin/python examples/fan.py toy --trz fan.trz
.venv/bin/python examples/fan.py toy --geometry sweep --map-trz sweep.trz
.venv/bin/python examples/fan.py toy --geometry volume --map-trz volume.trz
```

The `--trz` option projects four eastbound launches onto a slice. The `--map-trz` option traces 12 bearings and six elevations per mode. Set `--hops` to include subsequent legs, with parent indices and cumulative arrival metrics in maps. Both save the example's synthetic Chapman electron density and magnetic field at each retained point, including escapes.

The files include station locations and omit solver code and the underlying atmosphere. Invalid runs raise `ValueError`. File system errors raise `OSError`.

## Connect to Trayzers

1. In Trayzers, open **Library → Python Raytracers → Add Python raytracer**. Choose the environment's exact Python executable. Selecting the virtual environment's executable preserves its packages.
2. Choose a local solver file and its factory name, or enter one of the entry point names above. Give it a recognizable **Name**. **Trust, check and save** runs local code with your user permissions. Only use environments and solvers you trust.
3. Enable the saved solver in the Library. Select it in **Raytracing**, **Live Verify** or **Benchmark**. Select **Great-circle only** for a section-only solver. Other slice policies need volume support.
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

### Optional protocol 2 hooks

Keep `trace(batch)` for one-leg requests. Implement `trace_paths(batch)` to return a nonempty sequence of legs for every launch. Reuse the existing solver with `return trace_hops(self.trace, batch)` after importing `trace_hops` from pytrazers. The helper respects `batch.max_hops`, preserves O/X modes and stops at non-ground exits. Trayzers retains the final decision on each bounce and applies losses.

Set `shared_fields=("ne",)` on `SolverSpec` to request local density. Add `"field"` for an approximate magnetic grid. Use the same batch methods below. The [grid and protocol reference](docs/performance.md) describes interpolation, fallbacks and how to compile a sampling kernel.

### Field and soil lookups

```python
density = run.medium.ne_batch(positions_km)           # electrons/m³
magnetic = run.medium.field_batch(positions_km)      # ECEF tesla
soil = run.medium.ground_at(40.0, -96.0)             # degrees, east positive
print(soil.conductivity_s_m, soil.relative_permittivity, soil.source)
coast = run.medium.ground_batch([40.0, 0.0], [-96.0, -30.0])
```

The scalar methods are `ne(position)`, `field(position)` and `ground_at(lat, lon)`. Query vectors in batches to reduce round trips. Channels without a local grid use synchronous Rust field queries through shared buffers. Make calls from the worker's calling thread. Copy the samples before distributing calculations to additional processes. Missing density is NaN.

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

Use [`pytrazers.check`](#check-a-solver-during-development) for a single solver. To test the SDK, wizard, checker and installed examples, run the repository suite after installing the SDK.

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Optional example tests skip missing packages. To include every example, install all ten packages and rerun the suite. For native PHaRLAP coverage, also complete the [local build](#native-pharlap-and-mex-files).

```sh
.venv/bin/python -m pip install -e examples/toy -e examples/snell -e examples/hamiltonian \
    -e examples/pharlap-like -e examples/pyrayhf -e examples/au-ray \
    -e examples/ionort -e examples/ionotrace -e examples/pharlap-matlab -e examples/numba
.venv/bin/python -m unittest discover -s tests -v
```

The [example tests](tests/test_examples.py) check the registered geometries, repeated frequencies and both compact and plotted paths. Tests that call [native PHaRLAP](tests/test_pharlap_matlab.py) require the [local build](examples/pharlap-matlab/README.md) and skip when it is absent.

For each installed NumPy reference solver, the [reference tests](tests/test_reference.py) compare range, apex, geometric, group and phase lengths and cross-plane displacement against a frozen Rust run. The [app integration fixture](https://github.com/jweisbaum/trayzers/blob/main/tests/python_solver.py) exercises a local file, O/X paths, earth and soil lookups and saved benchmark results.
