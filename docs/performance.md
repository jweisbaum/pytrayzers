# Faster raytracers in Trayzers

Start with an existing solver that implements `trace(batch)`. Upgrade the SDK in the interpreter Trayzers launches. Keep `trace` as your one-leg reference. A solver can request shared fields, implement multi-hop tracing or do both. No accelerator package is needed to use these APIs.

## Measure a baseline

From the repository root, use the same Python executable throughout. For example, install the scalar solver and check it at 10 MHz.

```sh
python -m pip install -e . -e examples/hamiltonian
python -m pytrazers.check entry:hamiltonian --case 3d --protocol 1 --profile
python -m pytrazers.check entry:hamiltonian --case 3d --hops 3 --profile
python -m pytrazers.check entry:hamiltonian --case sweep --hops 3 --profile
```

The first command checks a single leg per launch. The longer traces exercise the multi-hop contract. They do different amounts of work. For speed comparisons use **Benchmark** in Trayzers with the same geometry, carrier, elevation grid, hop limit, integration controls, path storage, model and UTC. Compare a small fan and a large one. Use CPU or Auto and include setup in end-to-end comparisons. Run twice to distinguish initial JIT compilation from cached code. A new worker still pays import and cache-loading costs.

The checker runs a synthetic atmosphere. `--profile` reports time from encoding launches to receiving the worker reply. It excludes interpreter startup, grid preparation and checker-side result validation. Its host is Python. Trayzers uses Rust. The two timings are not interchangeable.

### Reading a Trayzers benchmark

Expand a saved result. Older history entries may only have setup, trace, batch and leg counts.

| Measurement | Interpretation |
| --- | --- |
| Worker setup | Launch, registration, requested snapshots and prepare. Lazy imports and first-use JIT can instead appear in the first trace. |
| Python trace | Time inside the worker's solver calls including awaited field queries. This overlaps the app's Raytrace time. |
| Solver | Python trace less separately timed local lookups and synchronous query waits. Includes integration, Python object creation, probe preparation and fused compiled sampling. |
| Local lookup | Time inside separate local grid lookups. A fused kernel can count points while reporting zero separate lookup time. |
| Host sampling | Rust evaluation and result packing for live queries. |
| Worker encoding/decoding | Launch decoding and result serialization in the Python worker. |
| Other communication | Estimated request and response overhead, including Rust buffer work and scheduling. Calculated from elapsed time outside worker compute and encoding, plus host-query waits less host sampling. |
| Batches, legs, reused hops | Actual trace messages, all legs computed including speculative legs, and later legs accepted from the continuation cache. |
| Sample counts | Points in each channel. One batched host request can serve many points. Soil always uses the host. |

A shrinking batch can leave a few long trajectories driving many iterations. If host requests dominate, try shared sampling. If integration dominates, compile the inner loop or vectorize across active rays. If setup dominates, a small run can be faster on the original implementation.

## Add multi-hop propagation

Add this method alongside your existing `trace` implementation.

```python
from pytrazers import trace_hops

class Solver:
    # Keep your existing spec, prepare and trace.
    def trace_paths(self, batch):
        return trace_hops(self.trace, batch)
```

The helper batches surviving rays at each bounce and reflects them about the local spherical normal. A custom implementation can integrate across bounces in a compiled loop. Use `pytrazers.reflected(shot, leg)` for the next launch when working in Python.

* Return one nonempty iterable of `Leg` objects per input launch, in order. Each leg has its own forward direction, apex, lengths, optional absorption and up to 1,024 intermediate vertices. Start and end are supplied separately. Report distances for that leg alone.
* `run.max_hops` is the job limit. `batch.max_hops` is the **absolute last hop** allowed for this request. A launch already on hop 2 with a limit of 3 may return one or two legs. Only a ground arrival can be followed by another leg. Escape, missing data, numerical failure or any other stop ends the sequence.
* Retain the launch's mode. O and X may stop independently. Results must depend only on the frozen run and launch parameters. Batches can be reordered or retried. Leave ground loss, empirical absorption, scoring and homing to Trayzers.
* Rust validates every leg. The flight engine decides which reflections are actually needed after soil, range, leg and homing checks. It requests a later leg only if the previous hit was accepted. Trayzers can reuse an exact matching continuation or call Python again on a miss. Extra legs can be discarded. A bounded cache prevents unbounded growth.
* Implement `trace` even if you implement `trace_paths`. The app uses the one-leg interface for single-hop work, final hops, older workers and requests that would exceed the shared buffer. A short trajectory ending on the ground is valid.

Generate a complete working starter with `python -m pytrazers.new my-ray --multi-hop`. The mirror is a geometry fixture. Replace its equations before assessing propagation accuracy.

## Request shared fields

```python
from pytrazers import SolverSpec

class Solver:
    spec = SolverSpec("org.example.fast", "Fast solver", "1",
                      geometries=("section", "sweep", "volume"),
                      shared_fields=("ne",))

    def prepare(self, run):
        self.medium = run.medium
        self.local = tuple(getattr(run.medium, "grids", {}))
```

Keep using `ne_batch(positions)` and `field_batch(positions)`. Each available requested channel is read from a job-private, read-only memory map. Unrequested or unavailable channels use the existing synchronous host interface. The empty tuple is the default. Only request fields you consume. Creating a global snapshot costs time and temporary disk space. Cached values belong to a single frozen run. Do not retain buffers beyond that run.

* **Density** uses electrons/m³. Great-circle sections use the periodic section basis and smooth four-column blend. Geographic volumes preserve the frozen grid's axis origins, nonuniform height knots and periodic longitude. The host samples native vertical columns at their knots. The local sampler uses monotone cubic interpolation, first vertically and then across longitude and latitude. Roundoff can differ from the host. Unsupported sources keep host sampling.
* **Magnetic field** uses ECEF tesla. Request `shared_fields=("ne", "field")` to opt into a smooth approximation of the frozen field. Trayzers samples global vectors every 2° horizontally and at intervals up to 50 km vertically. The worker interpolates signed components cubically. Local gradients and propagation can change, particularly near poles, turning points and narrow structures. Leave out `"field"` for direct host evaluation. Verify O/X separation, stop reasons and endpoint convergence before using the approximation for research.
* **Ground** always uses the host. No soil or loss grids are transferred. The snapshot files are temporary worker inputs. They are independent of ray-only `.trz` exports.

For custom compiled code, `run.medium.grids.get("ne")` returns a `Grid` when available. Its `buffers` tuple contains flat read-only float64 values, heights in km, `(rows, columns, components)` and six axis values. Use `numpy.frombuffer` for a view. See [the compiled examples](../examples/numba/pytrazers_numba/kernels.py) for a fused midpoint integrator and a batched sampler that leaves the adaptive integrator in NumPy. A compiler can register the functions in `pytrazers.grids.INTERPOLATION_FUNCTIONS` in dependency order. Set `grid.batch_kernel` to a function accepting positions and returning aligned samples to accelerate existing batch calls. For fused kernels that read buffers directly, call `run.medium.record_local_samples(count)` once per kernel with the number of point-channel evaluations. The SDK's scalar Python fallback is a reference implementation. Local Python loops can be slower than batched Rust sampling.

## Wire format and compatibility

The greeting keeps `protocol=1` and adds `protocols=[1,2]` and a `multi` capability. Trayzers chooses the version in `prepare`. A worker without the capability list, an older Trayzers host, or a solver that requests neither new feature uses the original contract. Check the fallback with `--protocol 1`. For new features install SDK 0.1.1 or later.

* The private directory contains `legs.bin` and `queries.bin`. Protocol 2 can supply a `grids` object with descriptors for `ne.bin` and `field.bin`. Each descriptor has `shape=[ny,nx,nz]` and `axis`. Files begin with `nz` little-endian float64 heights followed by float64 values in row, column, height, component order. Density has one component and magnetic field has three. Geographic axes give the southern latitude, positive latitude increment and first longitude, all in degrees. Longitude spans one period without a duplicate column. A density section has one row and two ECEF basis vectors in `axis`.
* Launch records remain six float64 values followed by uint32 mode and one-based hop. A trace request with `multi=true` includes `max_hops`. Its result starts with a little-endian uint32 leg count per launch followed by the original leg records in launch order. A one-leg request has no count prefix. Each leg has two uint32 values for stop and vertex count, 15 float64 values and its XYZ vertices. The host budgets every possible leg and checks count, bounds, terminal stops and trailing data.
* `done` includes worker compute time, codec time, local lookup time and host wait time in seconds, plus sample and request counts. Control messages stay small regardless of the fan size. The worker owns one in-flight batch at a time.

See [the example setup](../examples/numba/README.md) for optional installations and [the regression tests](../tests/test_protocol2.py) for numerical and protocol checks.
