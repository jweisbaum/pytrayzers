"""Try an installed example on a synthetic ionosphere without starting Trayzers."""
import argparse
from math import cos, exp, hypot, radians, sin
from types import SimpleNamespace

from pytrazers import EARTH_KM as R, Batch, Launch
from pytrazers.worker import load


class Chapman:
    """8 MHz peak at 300 km, a northward density gradient and a tilted field."""
    top_km = 1000.

    def ne_batch(self, points):
        def density(p):
            z = (hypot(*p) - R - 300)/45
            return 7.936e11 * exp(.5*(1 - z - exp(-z))) * (1 + .0001*p[2])
        return [density(p) for p in points]

    def field_batch(self, points):
        return [tuple(b*(R/hypot(*p))**3 for b in (15e-6, 10e-6, 30e-6))
                for p in points]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="toy", help="installed entry point")
    parser.add_argument("--mhz", type=float, default=10.)
    parser.add_argument("--geometry", choices=("section", "sweep", "volume"))
    args = parser.parse_args()
    if not 0 < args.mhz <= 70:
        parser.error("choose a positive frequency up to 70 MHz")
    solver, _ = load("entry:" + args.name, None)
    geometry = args.geometry or ("volume" if "volume" in solver.spec.geometries else "section")
    if geometry not in solver.spec.geometries:
        parser.error(f"{args.name} does not support {geometry}")
    solver.prepare(SimpleNamespace(medium=Chapman(), geometry=geometry))
    elevations = (10, 20, 35, 60)
    launches = []
    for elevation in elevations:
        el = radians(elevation)
        for mode in solver.spec.modes:
            launches.append(Launch((R, 0., 0.), (sin(el), cos(el), 0.), mode, 1))
    batch = Batch(launches, args.mhz, 10., 1e-7, paths=False)
    print(f"{solver.spec.name} at {args.mhz:g} MHz ({geometry})")
    print("Elev.    Mode    Stop       Range km    Apex km    Group km")
    for i, (shot, leg) in enumerate(zip(launches, solver.trace(batch), strict=True)):
        elevation = elevations[i // len(solver.spec.modes)]
        apex = hypot(*(leg.apex if leg.apex is not None else leg.end)) - R
        print(f"{elevation:4}°  {shot.mode:>6}    {leg.stop:9} {leg.range_km:9.2f}"
              f"  {apex:9.2f}  {leg.group_km:10.2f}")


if __name__ == "__main__":
    main()
