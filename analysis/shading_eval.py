"""Independent shading evaluator for fields of two-axis tracking dish concentrators.

Used only to evaluate layouts a posteriori (validation of the 2D proxy); it is not
used in the optimization.

Geometry (x = East, y = North, z = up). Each dish i has an aperture disc of radius
r_i whose centre is at (x_i, y_i, h_i) and whose normal points to the sun (two-axis
tracking). Dish i shades dish j at a given sun position when i lies between the sun
and j, i.e. (C_i - C_j) . s > 0, and the two apertures overlap when projected onto
the plane normal to the sun vector s. The shaded fraction of each aperture is the
area of the union of the projected discs of its shaders that falls inside it,
estimated on a fixed set of sample points of the aperture.
"""
import numpy as np


def sun_vector(elev_deg, azim_deg):
    """Unit vector pointing to the sun; azimuth clockwise from North (+y)."""
    a = np.radians(elev_deg)
    g = np.radians(azim_deg)
    return np.array([np.sin(g) * np.cos(a), np.cos(g) * np.cos(a), np.sin(a)])


def _disc_samples(n=1000):
    """Equal-area sample points on the unit disc (Vogel sunflower pattern), shape (n, 2)."""
    k = np.arange(n)
    rad = np.sqrt((k + 0.5) / n)
    th = k * np.pi * (3 - np.sqrt(5))
    return np.column_stack([rad * np.cos(th), rad * np.sin(th)])


_UNIT = _disc_samples()


def shaded_fraction(xy, r, h, s):
    """Fraction of the total aperture area shaded at sun vector s (s[2] > 0).

    xy: (n, 2) centres, r: (n,) aperture radii, h: (n,) aperture-centre heights.
    Returns (fraction_of_total_area, per_dish_fraction).
    """
    xy = np.asarray(xy, float)
    r = np.asarray(r, float)
    h = np.asarray(h, float)
    n = len(r)
    C = np.column_stack([xy, h])
    # orthonormal basis (u, v) of the plane normal to s
    ref = np.array([0.0, 0.0, 1.0]) if abs(s[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(s, ref)
    u /= np.linalg.norm(u)
    v = np.cross(s, u)
    P = np.column_stack([C @ u, C @ v])          # projected centres
    depth = C @ s                                 # larger = closer to the sun
    frac = np.zeros(n)
    for j in range(n):
        cand = np.flatnonzero((depth > depth[j] + 1e-12) &
                              (np.hypot(*(P - P[j]).T) < r + r[j]))
        if cand.size == 0:
            continue
        pts = P[j] + r[j] * _UNIT                 # sample points of aperture j
        d = np.linalg.norm(pts[:, None, :] - P[cand][None, :, :], axis=2)
        frac[j] = np.mean((d < r[cand][None, :]).any(axis=1))
    area = np.pi * r ** 2
    return float((frac * area).sum() / area.sum()), frac


def annual_shading_loss(xy, r, h, suns):
    """Weighted mean shaded fraction of the aperture area over sun positions.

    suns: iterable of (elevation_deg, azimuth_deg, weight), e.g. hourly positions
    weighted by clear-sky direct normal irradiance.
    """
    num = 0.0
    den = 0.0
    for el, az, w in suns:
        if el <= 0 or w <= 0:
            continue
        f, _ = shaded_fraction(xy, r, h, sun_vector(el, az))
        num += w * f
        den += w
    return num / den if den > 0 else np.nan
