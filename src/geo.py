"""Coordinate helpers (pure numpy fallback for UTM so the code also runs without pyproj)."""
import numpy as np
import config

try:  # preferred: exact PROJ transformation
    from pyproj import Transformer
    _PF = Transformer.from_crs(4326, config.UTM_EPSG, always_xy=True)
    _PI = Transformer.from_crs(config.UTM_EPSG, 4326, always_xy=True)
except Exception:  # pragma: no cover
    _PF = _PI = None

_A, _FL, _K0, _FE = 6378137.0, 1 / 298.257223563, 0.9996, 500000.0
_ZONE = config.UTM_EPSG % 100
_LON0 = np.radians(6 * _ZONE - 183)
_N = _FL / (2 - _FL)
_E = np.sqrt(_FL * (2 - _FL))
_A1 = _A / (1 + _N) * (1 + _N ** 2 / 4 + _N ** 4 / 64)
_ALPHA = (_N / 2 - 2 * _N ** 2 / 3 + 5 * _N ** 3 / 16, 13 * _N ** 2 / 48 - 3 * _N ** 3 / 5, 61 * _N ** 3 / 240)
_BETA = (_N / 2 - 2 * _N ** 2 / 3 + 37 * _N ** 3 / 96, _N ** 2 / 48 + _N ** 3 / 15, 17 * _N ** 3 / 480)
_DELTA = (2 * _N - 2 * _N ** 2 / 3 - 2 * _N ** 3, 7 * _N ** 2 / 3 - 8 * _N ** 3 / 5, 56 * _N ** 3 / 15)


def _fwd(lon, lat):
    phi, lam = np.radians(lat), np.radians(lon) - _LON0
    s = np.sin(phi)
    t = np.sinh(np.arctanh(s) - _E * np.arctanh(_E * s))
    xi0 = np.arctan2(t, np.cos(lam))
    eta0 = np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))
    xi, eta = xi0.copy(), eta0.copy()
    for j, a in enumerate(_ALPHA, 1):
        xi = xi + a * np.sin(2 * j * xi0) * np.cosh(2 * j * eta0)
        eta = eta + a * np.cos(2 * j * xi0) * np.sinh(2 * j * eta0)
    return _FE + _K0 * _A1 * eta, _K0 * _A1 * xi


def _inv(x, y):
    xi, eta = y / (_K0 * _A1), (x - _FE) / (_K0 * _A1)
    xi0, eta0 = xi.copy(), eta.copy()
    for j, b in enumerate(_BETA, 1):
        xi0 = xi0 - b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta0 = eta0 - b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xi0) / np.cosh(eta0))
    phi = chi.copy()
    for j, d in enumerate(_DELTA, 1):
        phi = phi + d * np.sin(2 * j * chi)
    lam = _LON0 + np.arctan2(np.sinh(eta0), np.cos(xi0))
    return np.degrees(lam), np.degrees(phi)


def lonlat_to_xy(lon, lat):
    lon, lat = np.asarray(lon, float), np.asarray(lat, float)
    if _PF is not None:
        x, y = _PF.transform(lon, lat)
        return np.asarray(x), np.asarray(y)
    return _fwd(lon, lat)


def xy_to_lonlat(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if _PI is not None:
        lo, la = _PI.transform(x, y)
        return np.asarray(lo), np.asarray(la)
    return _inv(x, y)


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(np.asarray(lon2) - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def densify(xy, step):
    """Add vertices every `step` metres along a polyline given as (M,2) projected coords."""
    xy = np.asarray(xy, float)
    seg = np.hypot(*np.diff(xy, axis=0).T) if len(xy) > 1 else np.array([0.0])
    cum = np.concatenate([[0], np.cumsum(seg)])
    if len(xy) < 2 or cum[-1] == 0:
        return xy[:1]
    s = np.unique(np.concatenate([np.arange(0, cum[-1], step), cum]))
    return np.column_stack([np.interp(s, cum, xy[:, 0]), np.interp(s, cum, xy[:, 1])])
