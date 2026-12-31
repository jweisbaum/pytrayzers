# Compiled CPU raytracers

In the pytrayzers repository root, install the SDK, the two reference packages and this example together. Use an environment with compatible NumPy, Numba and llvmlite wheels. This example is the only package here that needs Numba.

```sh
python -m pip install --only-binary=numba,llvmlite,numpy -e . -e examples/hamiltonian -e examples/ionotrace -e examples/numba
python -m pip check
python -m pytrazers.check entry:hamiltonian-numba --case 3d --hops 3 --profile
python -m pytrazers.check entry:ionotrace-numba --case sweep --hops 2 --profile
python -m pytrazers.check entry:hamiltonian-numba --protocol 1 --case 2d
python -c "import sys; print(sys.executable)"
```

In **Library → Python Raytracers → Add Python raytracer**, paste that executable into **Python path** and one entry below into **Solver file or entry:name**. Choose **Trust, check and save**, enable the solver and select CPU or Auto. Each entry supports section, sweep and volume jobs. Keep the original solvers registered for comparison.

| Entry | What runs in compiled code | Reference |
| --- | --- | --- |
| `entry:hamiltonian-numba` | Scalar midpoint integration, finite differences and local density interpolation. Independent launches use Numba threads within the job budget. | `entry:hamiltonian` |
| `entry:ionotrace-numba` | Local sampling, spatial derivatives and OT 75-76 flow for paired O/X rays. The adaptive Adams step controller and event handling use the original NumPy implementation. | `entry:ionotrace` |

The JIT compiler caches kernels on disk. The first run may take considerably longer. Use `NUMBA_NUM_THREADS` before launching the app to cap the thread pool. Rebuild the example's Numba cache after changing imported interpolation helpers. Older hosts and the standalone analytic fan provide no mapped grids and use the reference routines. Use the offline checker or Trayzers to exercise the compiled kernels.

The scalar integrator uses the same 5 km step cap and 0.5 km gradient offsets as the reference. Plotted paths are thinned online with the apex retained. The O/X example opts into an approximate 2° magnetic grid. Compare against direct host sampling before drawing physical conclusions. The [performance guide](../../docs/performance.md) covers fidelity, counters, multi-hop behavior and the binary layout. The IonoTrace [upstream license](LICENSE-IONOTRACE) applies to its reference implementation.
