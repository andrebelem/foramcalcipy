"""Test-only reference for depth-ordered profile crossings (NOT library code).

Clean-room statement of the mathematics the corrected inversion is expected
to satisfy, used to judge v0.2.1 in the Phase A tests. It is deliberately
independent of ``foramcalcipy.core``.

Definition: with levels ordered by depth, ``r_i = predicted_i - observed``.
A *solution* is a depth where the piecewise-linear profile equals the
observation, using ONLY adjacent depth levels (a NaN level is never bridged).
- sign change between adjacent levels -> one ``"point"`` by linear interpolation;
- a single level with ``r_i == 0`` -> one solution at that level's depth, counted
  once even though two adjacent segments meet there. It is ``"tangent"`` when
  both neighbours are finite and lie on the SAME side (the profile touches the
  observation without crossing it) and ``"point"`` (transverse) when they lie on
  opposite sides. A zero at the first/last level or next to a NaN level has no
  two-sided neighbourhood; it is reported as ``"point"`` (classification
  undefined -- open question, no real case depends on it);
- a run of adjacent levels with ``r == 0`` -> a closed interval
  ``(z_first, z_last)`` (flat segment), reported whole, never as tangent.
Equality is exact (no tolerance).
No depth threshold is applied and no solution is ranked or discarded.
"""

from __future__ import annotations

import numpy as np


def reference_solutions(predicted, depth, observed):
    """Return a depth-sorted list of ``("point", z)`` / ``("interval", z0, z1)``."""
    pred = np.asarray(predicted, dtype=float)
    z = np.asarray(depth, dtype=float)
    order = np.argsort(z, kind="stable")
    pred, z = pred[order], z[order]
    r = pred - observed
    finite = np.isfinite(r) & np.isfinite(z)
    n = len(z)
    out: list[tuple] = []

    i = 0
    while i < n:
        if finite[i] and r[i] == 0.0:
            j = i
            while j + 1 < n and finite[j + 1] and r[j + 1] == 0.0:
                j += 1
            if j > i:
                out.append(("interval", float(z[i]), float(z[j])))
            else:
                two_sided = 0 < i < n - 1 and finite[i - 1] and finite[i + 1]
                tangent = two_sided and r[i - 1] * r[i + 1] > 0.0
                out.append(("tangent" if tangent else "point", float(z[i])))
            i = j + 1
        else:
            i += 1
    for i in range(n - 1):
        if finite[i] and finite[i + 1] and r[i] * r[i + 1] < 0.0:
            zc = z[i] + (z[i + 1] - z[i]) * (0.0 - r[i]) / (r[i + 1] - r[i])
            out.append(("point", float(zc)))
    out.sort(key=lambda s: s[1])
    return out


def point_depths(solutions):
    """Depths of isolated solutions (transverse and tangent); intervals excluded."""
    return [s[1] for s in solutions if s[0] in ("point", "tangent")]


def tangent_depths(solutions):
    """Depths of tangent contacts only."""
    return [s[1] for s in solutions if s[0] == "tangent"]


def make_profile_dataset(depth, predicted):
    """Single-column runtime-style dataset whose predicted ``d18o_c`` equals
    ``predicted`` when evaluated with ``identity_equation()``.

    ``d18o_VPDB = 0`` and ``t_an = predicted`` so that, with a = 0 and b = 1,
    ``d18o_c = d18o_w + (T - a) / b = predicted``. ``depth`` may be passed in
    any order; it is stored in the order given.
    """
    import xarray as xr

    depth = np.asarray(depth)
    shape = (len(depth), 1, 1)
    t_an = np.asarray(predicted, dtype="float64").reshape(shape)
    return xr.Dataset(
        {
            "d18o_VPDB": (("depth", "lat", "lon"), np.zeros(shape)),
            "t_an": (("depth", "lat", "lon"), t_an),
            "depth_min": (("lat", "lon"), np.array([[-5000.0]])),
            "depth_max": (("lat", "lon"), np.array([[-6000.0]])),
        },
        coords={
            "depth": depth.astype("float64"),
            "lat": np.array([0.0], dtype="float32"),
            "lon": np.array([0.0], dtype="float32"),
        },
    )


def identity_equation():
    from foramcalcipy.equations import create_equation

    return create_equation("identity_for_tests", a=0.0, b=1.0)


# Synthetic profiles (depth in m, predicted d18o_c in per mil) used by the
# Phase A tests. They are test constructs, not measurements.
Z12 = [0.0, 10.0, 20.0, 30.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 250.0, 300.0]
P_NONMONO = [0.0, 0.2, 0.4, 0.6, 0.9, 1.2, 1.4, 1.2, 0.9, 0.5, 0.1, -0.3]
P_MONO = [round(0.1 * k, 10) for k in range(12)]  # 0.0 .. 1.1
P_FLAT = [0.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
P_TAIL = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

# Tangent / mixed synthetic profiles (test constructs). Observed 1.0 on P_MIXED:
# idx2 (20 m) touches from below -> tangent; idx4 (50 m) and idx8 (150 m) are
# transverse nodes where two adjacent segments meet.
P_MIXED = [0.0, 0.5, 1.0, 0.5, 1.0, 1.5, 2.0, 1.5, 1.0, 0.5, 0.0, -0.5]
# Observed 0.5: flat 10-30 m, then a transverse node at 100 m.
P_FLATMIX = [0.0, 0.5, 0.5, 0.5, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.1]
