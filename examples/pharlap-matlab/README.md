# Native PHaRLAP for Trayzers

This example calls the compiled spherical raytracers in your own copy of the
PHaRLAP 4.7.4 MATLAB toolbox. Python loads a locally built C bridge with
`ctypes`. You can run it without MATLAB, MATLAB Engine or PyLap. If you
already have MEX files, see [where to put them](#mex-files-for-matlab).

| Trayzers source | Sections and 2.5D sweeps | 3D volumes |
| --- | --- | --- |
| `entry:pharlap-matlab` | Scalar [`raytrace_2d_sp_`](pytrazers_pharlap_matlab/bridge.c) | Scalar [`raytrace_3d_sp_`](pytrazers_pharlap_matlab/volume.c) |
| `entry:pharlap-matlab-3d` | O/X tracks projected onto each launch plane | Full 3D ordinary and extraordinary rays using `raytrace_3d_sp_` |

Both entries support all five Trayzers benchmarks. Trayzers fixes the set
of modes when you register a solver. Choose the first entry for one scalar
ray per launch or the second to include magnetic splitting.

## Install the binaries

1. Request PHaRLAP 4.7.4 from Australia's
   [Defence Science and Technology Group](https://www.dst.defence.gov.au/partner-with-us/access-our-technology).
   Read the distribution's `00README.txt`, `DISCLAIMER.txt` and release terms.
   Keep the archive, extracted toolbox and linked library **outside the
   repository**. Each user obtains their own copy.
2. If you already extracted the toolbox, use the directory containing `lib/`
   and `src/`. Otherwise extract the full archive into its own directory.

   ```sh
   mkdir -p "$HOME/opt/pharlap_4.7.4"
   unzip "$HOME/Downloads/pharlap_4.7.4.zip" -d "$HOME/opt/pharlap_4.7.4"
   ```

3. Install GCC with GNU Fortran and OpenMP. The build uses `gfortran` on
   your PATH, both `iono_structures.h` and `iono_structures_3d.h` in
   `src/C/`, and two archives from the directory for your Python architecture.

   | Platform | Install compiler | Toolbox directory |
   | --- | --- | --- |
   | Intel Mac | `brew install gcc` | `lib/maci` |
   | Apple silicon Mac | `brew install gcc` | `lib/maca` |
   | x86-64 Linux, including WSL | `sudo apt install gcc gfortran` on Debian or Ubuntu | `lib/linux` |

   Use a native Python and compiler of the same architecture. On Windows
   run the example inside x86-64 Linux under WSL.

## MEX files for MATLAB

**For Trayzers only, skip to [Link and run](#link-and-run).** The Python
adapter links the PHaRLAP archives directly. If you received only
`raytrace_2d_sp.mex*` and `raytrace_3d_sp.mex*`, obtain the complete 4.7.4
toolbox. MEX files alone lack the headers and archives the build reads.

Keep the extracted directory structure. If you need to restore missing
MEX files for MATLAB, copy the matching files from the same release's
`mex/` directory into the external toolbox's `mex/` directory. Leave the
platform suffixes intact. Here is the layout with the relevant files shown.

```text
pharlap_4.7.4/
├── dat/
├── lib/<platform>/
│   ├── libmaths.a
│   └── libpropagation.a
├── mex/
│   ├── raytrace_2d_sp.<suffix>
│   └── raytrace_3d_sp.<suffix>
└── src/
    ├── C/
    │   ├── iono_structures.h
    │   └── iono_structures_3d.h
    └── matlab/
```

| MATLAB platform | MEX suffix | Example filename |
| --- | --- | --- |
| Intel Mac | `mexmaci64` | `raytrace_2d_sp.mexmaci64` |
| Apple silicon Mac | `mexmaca64` | `raytrace_2d_sp.mexmaca64` |
| x86-64 Linux | `mexa64` | `raytrace_2d_sp.mexa64` |
| 64-bit Windows | `mexw64` | `raytrace_2d_sp.mexw64` |

To use PHaRLAP in MATLAB separately, follow the toolbox's
`MATLAB_INSTALL_NOTES.txt`. For the current MATLAB session, replace the
first path below with the extracted toolbox root. Put `mex/` first on
the MATLAB path. The two `which` commands should resolve to the matching
MEX files. These MATLAB settings have no effect on the Python worker.

```matlab
root = '/absolute/path/to/pharlap_4.7.4';
setenv('DIR_MODELS_REF_DAT', fullfile(root, 'dat'));
addpath(genpath(root));
addpath(fullfile(root, 'mex'), '-begin');
mexext
which raytrace_2d_sp
which raytrace_3d_sp
```

## Link and run

From the repository root, use Python 3.10+ and your chosen virtual environment.
Skip the first command if you already have one. Replace the toolbox path in
the build command with your actual directory.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e . -e examples/pharlap-matlab
export PHARLAP_HOME="$HOME/opt/pharlap_4.7.4"
.venv/bin/python -m pytrazers_pharlap_matlab.build "$PHARLAP_HOME"
.venv/bin/python -m pytrazers.check entry:pharlap-matlab
.venv/bin/python -m pytrazers.check entry:pharlap-matlab-3d
```

Each check exercises a section, a volume, a homing probe and a frequency
range. To inspect the actual ray distances on a synthetic atmosphere, run
the fan example.

```sh
.venv/bin/python examples/fan.py pharlap-matlab --geometry section
.venv/bin/python examples/fan.py pharlap-matlab --geometry volume
.venv/bin/python examples/fan.py pharlap-matlab-3d --geometry volume
```

The [one-time build](pytrazers_pharlap_matlab/build.py) links
`libpropagation.a` and `libmaths.a` into a private shared library under
`~/.local/lib/pytrazers/`. It prints the installed path. You can omit the
toolbox argument if you have set `PHARLAP_HOME`. Rebuild after changing the
bridge or moving to a different architecture. Keep the GNU runtime libraries
installed. The worker needs no compiler or toolbox environment variables.

**Upgrading from the 2D example** requires rerunning both the install and
build commands above to add the O/X entry and the 3D functions.

At the default 10 MHz, the 20° launch should return at about 1,180 km
for scalar propagation, 1,182 km for O and 1,177 km for X. The 60° launch
escapes. Try `--geometry sweep` to exercise the 2.5D path.

In **Library → Python Raytracers → Add Python raytracer**, select the same interpreter
and enter one of the two sources above. **Trust, check and save** each
registration, enable it and then select it in **Benchmark** with **CPU** or **Auto**. Both 3D map benchmarks use volumes.
For ray fan, homing and homing ranges, **Great-circle only** requests a
section and **Either** allows lateral bending.

## Scope

The [scalar planar solver](pytrazers_pharlap_matlab/__init__.py) groups
ground launches by origin and bearing on Trayzers' 6,371.0088 km sphere.
It samples density every 50 km out to 10,000 km and about every 4 km up to
the model ceiling. It reuses the last section across frequencies. A missing
density column ends the usable section.

The [3D adapter](pytrazers_pharlap_matlab/volume.py) samples the frozen
atmosphere once per job and reuses it across bearings, hops and frequencies.
The global grid has 5° horizontal spacing. Density uses approximately 4 km
vertical spacing (up to 401 levels) and the Earth-fixed magnetic field uses
approximately 20 km (up to 201 levels). PHaRLAP's fixed arrays reserve
several GiB of virtual address space. The example writes only the sampled
rows. The coarse grid can smooth local gradients. Check convergence before
using the results for predictions.

For O/X sections and sweeps, the adapter projects the 3D positions and
arrival direction onto the launch plane after integration. This approximation
retains the native heights and path delays. Use a volume to preserve
cross-plane displacement.

This adapter keeps the one-leg interface and its own resampling scheme. Each call requests one hop. Trayzers handles reflections, absorption and
ground loss. The grid is static, with zero collision frequency and no
irregularities. A zero magnetic field gives scalar propagation.

PHaRLAP was created by Dr Manuel Cervera, Defence Science and Technology
Group, Australia. See `ACKNOWLEDGEMENT.txt` in the toolbox when publishing
results.
