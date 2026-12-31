"""Create a runnable example raytracer and check it with the local Python worker."""
import argparse
from contextlib import ExitStack
from importlib.resources import files
from pathlib import Path
import re
import shlex
from string import Template
import subprocess
import sys


def entry_name(text):
    if not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", text):
        raise ValueError("Use lowercase letters, digits and single hyphens, starting with a letter.")
    return text


def display_name(text):
    text = text.strip()
    if not text or not text.isprintable():
        raise ValueError("Enter a display name on one line.")
    return text


def mode_name(text):
    choice = text.lower()
    if choice == "o/x":
        return "ox"
    if choice not in ("scalar", "ox"):
        raise ValueError("Choose scalar or ox for paired ordinary and extraordinary rays.")
    return choice


def ask(label, validate, default=""):
    prompt = f"{label} [{default}] " if default else f"{label} "
    while True:
        try:
            return validate(input(prompt).strip() or default)
        except ValueError as exc:
            print(exc)


def configure(args):
    if args.entry:
        entry = entry_name(args.entry)
        name = display_name(args.name if args.name is not None else entry.replace("-", " ").title())
        return entry, name, args.modes or "scalar", args.output or Path("examples")

    print("Create a Trayzers raytracer with a working 250 km mirror example.")
    print("Press Enter for a bracketed default. Ctrl+C cancels.")
    print("Optional flags include --multi-hop and --shared-fields ne (see --help).")
    name = display_name(args.name) if args.name is not None else ask("Display name in Trayzers?", display_name)
    suggestion = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    if not suggestion or not suggestion[0].isalpha():
        suggestion = "my-ray"
    entry = ask("Short name for the folder and entry point?", entry_name, suggestion)
    modes = args.modes or ask("Propagation modes (scalar or ox for paired O/X)?", mode_name, "scalar")
    parent = args.output or ask("Parent directory?", Path, "examples")
    return entry, name, modes, parent


def render(entry, name, modes, module, multi=False, fields=()):
    templates = files("pytrazers").joinpath("templates")
    values = dict(entry=entry, module=module, display=repr(name),
                  shared=repr(tuple(fields)),
                  import_hops=", trace_hops" if multi else "",
                  multi_method=("    def trace_paths(self, batch: Batch):\n"
                                "        return trace_hops(self.trace, batch)\n\n" if multi else ""),
                  hops=" --hops 3" if multi else "",
                  multi_note=("The worker can call `trace_paths` for several hops. The helper reflects only ground arrivals."
                              if multi else "This starter leaves later hops to Trayzers. Add `trace_paths` to opt in."),
                  modes='("O", "X")' if modes == "ox" else '("scalar",)',
                  mode_note=("The starter traces O and X identically. Use `shot.mode` to distinguish them."
                             if modes == "ox" else "The starter declares scalar propagation."))
    for template, filename in (("solver.py", module + ".py"), ("pyproject.toml", "pyproject.toml"),
                               ("README.md", "README.md")):
        source = templates.joinpath(template + ".tmpl").read_text(encoding="utf-8")
        yield filename, Template(source).substitute(values)


def create(target, contents):
    # Reserve an entirely new directory. Only undo files we created if a write fails.
    with ExitStack() as cleanup:
        target.mkdir(parents=True)
        cleanup.callback(target.rmdir)
        for filename, text in contents.items():
            path = target / filename
            with path.open("x", encoding="utf-8") as out:
                cleanup.callback(path.unlink)
                out.write(text)
        cleanup.pop_all()


def command(*args):
    words = [sys.executable, *map(str, args)]
    return subprocess.list2cmdline(words) if sys.platform == "win32" else shlex.join(words)


def main():
    parser = argparse.ArgumentParser(
        prog="python -m pytrazers.new", description=__doc__,
        epilog="Omit the short name for the guided setup. Existing directories are left untouched.")
    parser.add_argument("entry", nargs="?", help="short name, e.g. my-ray (skips prompts)")
    parser.add_argument("--name", help="display name in Trayzers")
    parser.add_argument("--modes", choices=("scalar", "ox"), help="propagation modes (default: scalar)")
    parser.add_argument("--output", type=Path, help="parent directory (default: examples)")
    parser.add_argument("--multi-hop", action="store_true", help="include batched trace_paths and check three hops")
    parser.add_argument("--shared-fields", choices=("ne", "field", "ne,field"),
                        help="request local density or approximate magnetic interpolation on protocol 2")
    args = parser.parse_args()
    try:
        entry, name, modes, parent = configure(args)
        module = "pytrazers_" + entry.replace("-", "_")
        target = parent.expanduser() / entry
        solver = target / (module + ".py")
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"{target} already exists. Choose another short name or parent directory.")
        fields = tuple(args.shared_fields.split(",")) if args.shared_fields else ()
        contents = dict(render(entry, name, modes, module, args.multi_hop, fields))
        print(f"\n{name}  ·  entry:{entry}  ·  {modes}  ·  2D, 2.5D and 3D")
        for filename in contents:
            print(f"  {target / filename}")
        if not args.entry:
            answer = input("Create these files and run the checks? [Y/n] ").strip().lower()
            if answer not in ("", "y", "yes"):
                print("Cancelled. No files created.")
                return 0
        create(target, contents)
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled. No files created.")
        return 1
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print("\nRunning compatibility checks...", flush=True)
    options = ["--hops", "3"] if args.multi_hop else []
    check = [sys.executable, "-m", "pytrazers.check", str(solver.absolute())]
    result = subprocess.run(check + options + ["--profile"])
    if not result.returncode:
        result = subprocess.run(check + options + ["--case", "sweep"])
    if not result.returncode and (options or fields):
        result = subprocess.run(check + ["--protocol", "1", "--case", "2d"])
    if result.returncode:
        print(f"Files saved in {target}. Rerun with diagnostics.", file=sys.stderr)
        print(command("-m", "pytrazers.check", solver, *options, "-v"), file=sys.stderr)
        return 1
    print(f"\nEdit Solver.trace_leg in {solver}. Then rerun")
    print("  " + command("-m", "pytrazers.check", solver, *options, "-v"))
    print(f"\nIn Library → Python Raytracers → Add Python raytracer, use\n  Python path  {sys.executable}\n  Solver file  {solver.absolute()}\n  Class Name   Solver")
    print(f"To use entry:{entry} instead, install the example in this environment.")
    print("  " + command("-m", "pip", "install", "-e", target))
    return 0


if __name__ == "__main__":
    sys.exit(main())
