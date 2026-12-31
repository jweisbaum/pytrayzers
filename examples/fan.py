"""Try an installed example on a synthetic ionosphere without starting Trayzers."""
import argparse
from datetime import datetime, timezone
from itertools import chain
from math import atan2, cos, exp, hypot, radians, sin
from types import SimpleNamespace

from pytrazers import EARTH_KM as R, Batch, Launch, reflected, sample_ionosphere, trace_hops, write_trz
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


def ray_metrics(shot, leg, elevation, bearing):
    metrics = dict(escaped=leg.stop == "escape", launch_az_deg=bearing, elevation_deg=elevation,
                   hop=shot.hop)
    if leg.stop == "ground":
        metrics.update(arrival_hop=shot.hop, surface_km=float(leg.range_km),
                       delay_ms=float(leg.group_km)/299.792458)
        if leg.absorption_db is not None:
            metrics["absorption_db"] = float(leg.absorption_db)
    return metrics


def plot_ray(shot, leg, elevation, volume, medium):
    """Project this example's eastbound equatorial path onto the slice."""
    points, ecef = [], []
    for x, y, z in chain([shot.start], leg.path, [leg.end]):
        point = dict(distance_km=R*atan2(y, x), height_km=max(0., hypot(x, y, z)-R),
                     cross_km=R*atan2(z, hypot(x, y)) if volume else 0.)
        if not points or point != points[-1]:
            points.append(point)
            ecef.append((x, y, z))
    return dict(points=points, label=f"{elevation}° · {shot.mode} · {leg.stop}",
                mode="Scalar" if shot.mode == "scalar" else shot.mode,
                metrics=ray_metrics(shot, leg, elevation, 90.),
                ionosphere=sample_ionosphere(medium, ecef))


def fan_options(spec, batch, geometry, elevations, step):
    # Zero is an unregistered Python solver. Viewing a saved run needs no registration.
    method = {"External": [0, "O" in spec.modes]}
    return dict(
        method=method, ensemble=False, mode="Fan", mhz=batch.mhz, max_hops=batch.max_hops,
        min_deg=min(elevations), max_deg=max(elevations), step_deg=step,
        step_km=batch.step_km, tolerance=batch.tolerance, terrain=False,
        off_gc=dict(policy="Automatic" if geometry == "volume" else "GreatCircleOnly", threshold_km=5.,
                    initial_span_deg=15., max_span_deg=90., az_step_deg=3., adaptive=True,
                    max_extra=256),
        ranges=dict(start_mhz=3., stop_mhz=30., step_mhz=1., max_w=100., target_pct=90,
                    required_snr_db=-10.),
        power_w=100., soil="Combined", search_min_deg=1., search_max_deg=90.,
        search_step_deg=1., miss_km=.5, width_km=1., bandwidth_hz=3000.,
        max_seeds=96, branch_floor=1e-6, max_legs=48,
    )


def fan_result(spec, batch, geometry, elevations, rays):
    """Build a completed slice with the editor settings Trayzers saves."""
    options = fan_options(spec, batch, geometry, elevations, 5.)
    points = [p for ray in rays for p in ray["points"]]
    section = dict(center=["0", "0"], az_deg=90., max_km=max(1., max(p["distance_km"] for p in points)))
    layer = dict(
        id={"method": options["method"]}, name=f"{spec.name} · {batch.mhz:g} MHz", enabled=True,
        color=[78, 194, 255, 255], from_b=False, rays=rays,
        peak_km=max(p["height_km"] for p in points),
        peak_cross_km=max(abs(p["cross_km"]) for p in points) if geometry == "volume" else None,
        details=f"{spec.name} {spec.version} · synthetic Chapman fan ({geometry})\n"
                f"Elevations (degrees) {', '.join(map(str, elevations))}",
    )
    return {"Slice": dict(section=section, options=options, from_b=False, layers=[layer], failures=[])}


def trajectories(solver, batch):
    """Exercise the multi-hop hook or repeat a single-leg implementation."""
    if batch.max_hops > 1 and hasattr(solver, "trace_paths"):
        groups = solver.trace_paths(batch)
    else:
        groups = trace_hops(solver.trace, batch)
    for i, (shot, group) in enumerate(zip(batch.launches, groups, strict=True)):
        distance = delay = 0.
        for leg in group:
            distance += float(leg.range_km)
            delay += float(leg.group_km)/299.792458
            yield i, shot, leg, distance, delay
            if leg.stop != "ground":
                break
            shot = reflected(shot, leg)


def map_result(solver, geometry, mhz, medium, hops=1):
    """Trace a fan per direction and mode from (0°, 0°)."""
    utc = datetime.now(timezone.utc).isoformat()
    bearings = 12
    elevations = range(10, 61, 10)
    launches, angles = [], []
    for i in range(bearings):
        bearing = (i + .5) * 360 / bearings
        az = radians(bearing)
        for elevation in elevations:
            el = radians(elevation)
            direction = (sin(el), cos(el)*sin(az), cos(el)*cos(az))
            angles.append((bearing, elevation))
            for mode in solver.spec.modes:
                launches.append(Launch((R, 0., 0.), direction, mode, 1))
    batch = Batch(launches, mhz, 10., 1e-7, paths=True, max_hops=hops)
    options = fan_options(solver.spec, batch, geometry, elevations, elevations.step)
    settings = dict(options=options, geometry=geometry.title(), off_gc=options["off_gc"],
                    long_path=False, launch_bearings=bearings, adaptive_launches=False, refine=False,
                    reverse_w=100., sweep="Off", best_frequency=False)
    legs = []
    for i, shot, leg, distance, delay in trajectories(solver, batch):
        launch = i // len(solver.spec.modes)
        bearing, elevation = angles[launch]
        points = [list(shot.start)]
        points.extend(list(map(float, p)) for p in leg.path)
        end = list(map(float, leg.end))
        if points[-1] != end:
            points.append(end)
        metrics = ray_metrics(shot, leg, elevation, bearing)
        if leg.stop == "ground":
            metrics.update(surface_km=distance, delay_ms=delay)
        parent = len(legs)-1 if shot.hop > 1 else None
        legs.append(dict(source="Fan", launch=launch+1, parent=parent, mode=shot.mode.title(),
                         stop=leg.stop.title(), metrics=metrics,
                         count=len(points), peak=max(range(len(points)), key=lambda j: hypot(*points[j])),
                         points=points, ionosphere=sample_ionosphere(medium, points)))
    run = dict(center=["0", "0"], radius_deg=30., settings=settings,
               caption=f"{solver.spec.name} · synthetic Chapman rays · {mhz:g} MHz",
               warnings=[], paths=[dict(method=options["method"], mhz=mhz, legs=legs)])
    return {"Map": [run, utc]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?", default="toy", help="installed entry point")
    parser.add_argument("--mhz", type=float, default=10.)
    parser.add_argument("--geometry", choices=("section", "sweep", "volume"))
    parser.add_argument("--hops", type=int, default=1, help="maximum hops per launch (default 1)")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--trz", metavar="FILE", help="save the plotted slice for Trayzers")
    output.add_argument("--map-trz", metavar="FILE", help="save 2.5D or 3D rays and samples for pytrazers")
    args = parser.parse_args()
    if not 1 <= args.hops <= 16:
        parser.error("choose between 1 and 16 hops")
    if not 0 < args.mhz <= 70:
        parser.error("choose a positive frequency up to 70 MHz")
    if args.map_trz and args.mhz < .01:
        parser.error("maps require a frequency of at least 0.01 MHz")
    solver, _ = load("entry:" + args.name, None)
    default = "sweep" if args.map_trz else "section"
    geometry = args.geometry or ("volume" if "volume" in solver.spec.geometries else default)
    if args.map_trz and geometry == "section":
        parser.error("--map-trz needs --geometry sweep or volume")
    if geometry not in solver.spec.geometries:
        parser.error(f"{args.name} does not support {geometry}")
    medium = Chapman()
    solver.prepare(SimpleNamespace(medium=medium, geometry=geometry, max_hops=args.hops))
    if args.map_trz:
        result = map_result(solver, geometry, args.mhz, medium, args.hops)
        print("Saved", write_trz(args.map_trz, result))
        return
    elevations = (10, 20, 35, 60)
    launches = []
    for elevation in elevations:
        el = radians(elevation)
        for mode in solver.spec.modes:
            launches.append(Launch((R, 0., 0.), (sin(el), cos(el), 0.), mode, 1))
    batch = Batch(launches, args.mhz, 10., 1e-7, paths=bool(args.trz), max_hops=args.hops)
    rays = []
    print(f"{solver.spec.name} at {args.mhz:g} MHz ({geometry})")
    print("Elev.    Mode  Hop    Stop       Range km    Apex km    Group km")
    for i, shot, leg, distance, delay in trajectories(solver, batch):
        elevation = elevations[i // len(solver.spec.modes)]
        apex = hypot(*(leg.apex if leg.apex is not None else leg.end)) - R
        print(f"{elevation:4}°  {shot.mode:>6}  {shot.hop:3}   {leg.stop:9} {leg.range_km:9.2f}"
              f"  {apex:9.2f}  {leg.group_km:10.2f}")
        if args.trz:
            ray = plot_ray(shot, leg, elevation, geometry == "volume", medium)
            if leg.stop == "ground":
                ray["metrics"].update(surface_km=distance, delay_ms=delay)
            rays.append(ray)
    if args.trz:
        result = fan_result(solver.spec, batch, geometry, elevations, rays)
        print("Saved", write_trz(args.trz, result))


if __name__ == "__main__":
    main()
