"""Exercise 2.5D rays in independent launch planes with the SDK's offline worker."""
import argparse
from math import cos, isfinite, radians, sin
from pathlib import Path
import sys

from pytrazers.check import launch, worker


def check_plane(azimuth, leg):
    # check.launch starts at (lat, lon) = (0, 0). East is +y and north is +z.
    az = radians(azimuth)
    east, north = cos(az), -sin(az)

    def offset(vector):
        return abs(east * vector[1] + north * vector[2])

    # Diagnostic tolerances for this fixture, independent of protocol validation.
    distance = max(map(offset, (leg.end, leg.apex, *leg.path)))
    if distance > 0.01:
        raise ValueError(f"position {distance:g} km outside launch plane")
    if offset(leg.direction) > 1e-5:
        raise ValueError(f"arrival direction outside launch plane {leg.direction}")


def check(args):
    with worker(args) as host:
        if "sweep" not in host.register()["geometries"]:
            print("SKIP sweep (geometry not declared)")
            return
        host.prepare("sweep")
        # Oblique bearings catch code that only handles the cardinal axes.
        rays = [(az, launch(az, el, mode))
                for az, el in ((0, 20), (53, 35), (121, 50), (257, 25))
                for mode in host.modes]
        for paths, batch in ((False, rays), (True, rays[::-1])):
            legs = host.trace([shot for _, shot in batch], 10., paths)
            for i, ((az, shot), leg) in enumerate(zip(batch, legs, strict=True)):
                try:
                    check_plane(az, leg)
                except ValueError as exc:
                    raise ValueError(f"paths={paths} leg[{i}] {shot.mode} az={az}: {exc}") from exc
    print(f"PASS sweep (compact and plotted, 10 MHz) {dict(host.stops)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="solver file or entry:name")
    parser.add_argument("--factory", default="Solver")
    parser.add_argument("--timeout", type=float, default=120., help="seconds per worker")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    if not isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    if not args.source.startswith("entry:"):
        args.source = str(Path(args.source).expanduser().resolve())
    try:
        check(args)
    except Exception as exc:
        if args.verbose:
            raise
        print(f"FAIL sweep: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
