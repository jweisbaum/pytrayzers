"""Link the PHaRLAP 4.7.4 archives once, outside the Python package."""
import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile

from .native import library_path, platform_dir


def build(root):
    root = root.expanduser().resolve()
    include = root / "src/C"
    lib = root / "lib" / platform_dir()
    archives = [lib / "libpropagation.a", lib / "libmaths.a"]
    for file in [include / "iono_structures.h", include / "iono_structures_3d.h", *archives]:
        if not file.is_file():
            raise FileNotFoundError(f"Missing {file}. Pass the extracted PHaRLAP 4.7.4 root")
    notes = root / "RELEASE_NOTES.txt"
    if notes.exists() and not notes.read_bytes().startswith(b"V4.7.4 "):
        raise ValueError("This binding targets the PHaRLAP 4.7.4 binary interface")

    source = Path(__file__).resolve().parent
    target = library_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Link and check the new library before replacing a working installation.
    with tempfile.TemporaryDirectory(dir=target.parent) as directory:
        output = Path(directory) / target.name
        subprocess.run(["gfortran", "-shared", "-fPIC", "-fopenmp", "-O2",
                        "-I", include, source / "bridge.c", source / "volume.c",
                        *archives, "-o", target.name],
                       cwd=directory, check=True)
        linked = ctypes.CDLL(str(output))
        for name in ("trace_section", "load_volume", "trace_volume", "volume_bytes"):
            getattr(linked, name)
        output.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=os.getenv("PHARLAP_HOME"),
                        help="extracted toolbox directory (defaults to PHARLAP_HOME)")
    args = parser.parse_args()
    if not args.root:
        parser.error("pass the PHaRLAP 4.7.4 directory or set PHARLAP_HOME")
    try:
        print(f"Installed {build(args.root)}")
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"PHaRLAP build failed. {exc}\n")
