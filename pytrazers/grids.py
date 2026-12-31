"""Read-only run snapshots. The scalar kernels can also be compiled by examples.

Values are little-endian f64 in latitude, longitude, altitude, component order.
Sections have one row, periodic columns and a pair of ECEF basis vectors.
"""
from math import asin, atan2, degrees, isfinite, pi, sqrt
import mmap
import sys

from . import EARTH_KM


def _blend(a, b, c, d, t):
    diff = c - b
    left = diff - (b - a)
    right = d - c - diff
    curve = left + (right - left) * t*t * (3 - 2*t)
    return b + (diff + curve * (.5 * (t - 1))) * t


def _slope(a, b):
    return 2*a*b / (a+b) if a*b > 0 else 0.


def _cubic(a, b, c, d, t):
    w = 1 - t
    return b + (c-b)*t*t*(3-2*t) + t*w*(w*a-t*d)


def _horizontal(a, b, c, d, t, magnetic):
    if magnetic:
        return _cubic((c-a)*.5, b, c, (d-b)*.5, t)
    return _cubic(_slope(b-a, c-b), b, c, _slope(c-b, d-c), t)


def _column(data, z, index, k, t, stride, section):
    j = index + k*stride
    b, c = data[j], data[j+stride]
    a = data[j-stride] if k else b
    d = data[j+2*stride] if k+2 < len(z) else c
    if section:
        return _blend(a, b, c, d, t)
    dz = z[k+1]-z[k]
    m = (c-b)/dz
    if stride == 3:
        # Smooth signed magnetic components, with one-sided endpoint slopes.
        low = (c-a)/(z[k+1]-z[k-1]) if k else m
        high = (d-b)/(z[k+2]-z[k]) if k+2 < len(z) else m
        return _cubic(low*dz, b, c, high*dz, t)
    low = _slope((b-a)/(z[k]-z[k-1]), m) if k else m
    high = _slope(m, (d-c)/(z[k+2]-z[k+1])) if k+2 < len(z) else m
    return max(0., _cubic(low*dz, b, c, high*dz, t))


def _row(data, z, nx, row, col, frac, k, t, stride, component, section):
    offset = row*nx*len(z)*stride + component
    pitch = len(z)*stride
    a = _column(data, z, offset + ((col-1) % nx)*pitch, k, t, stride, section)
    b = _column(data, z, offset + (col % nx)*pitch, k, t, stride, section)
    c = _column(data, z, offset + ((col+1) % nx)*pitch, k, t, stride, section)
    d = _column(data, z, offset + ((col+2) % nx)*pitch, k, t, stride, section)
    if section:
        return max(0., _blend(a, b, c, d, frac))
    return _horizontal(a, b, c, d, frac, stride == 3)


def interpolate(grid, x, y, z, component=0):
    """Sample a Grid.buffers tuple at ECEF km. Component is 0 for density."""
    data, heights, shape, axis = grid
    ny, nx, stride = shape
    radius = sqrt(x*x + y*y + z*z)
    if not 1 <= radius <= 1e6:
        raise ValueError("Invalid ECEF position")
    h = radius - EARTH_KM
    k, hi = 0, len(heights)-1
    while hi-k > 1:
        mid = (k+hi)//2
        if heights[mid] < h:
            k = mid
        else:
            hi = mid
    t = min(1., max(0., (h-heights[k]) / (heights[k+1]-heights[k])))
    if ny == 1:
        along = axis[3]*x + axis[4]*y + axis[5]*z
        up = axis[0]*x + axis[1]*y + axis[2]*z
        lon = (atan2(along, up) * (nx/(2*pi))) % nx
        return _row(data, heights, nx, 0, int(lon), lon-int(lon), k, t, 1, 0, True)
    lon = (degrees(atan2(y, x)) - axis[2]) % 360 / 360 * nx
    lat = (degrees(asin(min(1., max(-1., z/radius)))) - axis[0]) / axis[1]
    lat = min(ny-1., max(0., lat))
    j, i = int(lat), int(lon)
    f = lon-i
    a = _row(data, heights, nx, max(j-1, 0), i, f, k, t, stride, component, False)
    b = _row(data, heights, nx, j, i, f, k, t, stride, component, False)
    c = _row(data, heights, nx, min(j+1, ny-1), i, f, k, t, stride, component, False)
    d = _row(data, heights, nx, min(j+2, ny-1), i, f, k, t, stride, component, False)
    return _horizontal(a, b, c, d, lat-j, stride == 3)


# Dependency order for optional compilers. Keep the list next to the kernels
# so a compiler adapter never has to name private SDK functions.
INTERPOLATION_FUNCTIONS = (_slope, _blend, _cubic, _horizontal, _column, _row, interpolate)


class Grid:
    """Owned by the worker for one run. Treat all buffers as immutable."""
    def __init__(self, name, meta):
        if name not in ("ne", "field") or sys.byteorder != "little":
            raise ValueError("Unsupported shared grid")
        ny, nx, nz = meta["shape"]
        axis = tuple(map(float, meta["axis"]))
        stride = 1 if name == "ne" else 3
        if (not all(type(n) is int and n > 0 for n in (ny, nx, nz)) or nz < 2
                or not all(map(isfinite, axis)) or len(axis) != (6 if ny == 1 else 3)
                or (ny == 1 and stride != 1) or (ny > 1 and axis[1] <= 0)):
            raise ValueError("Invalid shared grid dimensions or axes")
        with open(name+".bin", "rb") as file:
            if file.seek(0, 2) != 8*nz*(1+ny*nx*stride):
                raise ValueError("Invalid shared grid file size")
            self._mapping = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        view = memoryview(self._mapping).cast("d")
        heights = view[:nz]
        if heights[0] != 0 or any(not isfinite(b) or a >= b for a, b in zip(heights, heights[1:])):
            raise ValueError("Invalid shared grid heights")
        self.buffers = (view[nz:], heights, (ny, nx, stride), axis + (0.,)*(6-len(axis)))
        self.shape = ny, nx, nz, stride
        self.batch_kernel = None

    def sample(self, points):
        if self.batch_kernel is not None:
            return self.batch_kernel(points)
        if self.shape[3] == 1:
            return [interpolate(self.buffers, x, y, z) for x, y, z in points]
        return [tuple(interpolate(self.buffers, x, y, z, i) for i in range(3))
                for x, y, z in points]
