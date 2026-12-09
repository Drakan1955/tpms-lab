"""TPMS Lab - triangle estimate and triangle cap (pure numpy).

The estimate is made BEFORE building, so a cap never interrupts a build
and never wastes one:

* plain triangles: the surface is extracted on two coarse grids (no
  projection, no smoothing) and the counts are fitted with
  T(r) = a r^2 + b r  (faces grow with the square of the Detail, the
  rounded cut edges roughly with the Detail);
* refinement: a few thousand cubes of the REAL grid, picked at random, get
  the same bend test as the refinement, which gives the share of cubes
  that Refine would split; the growth for that share was fitted on many
  surfaces and deformations.

`plan()` then chooses what to build: if the estimate is above the cap it
lowers Refine first (the refined parts cost the most per triangle), then
the Detail, until the estimate fits.
"""
import math

import numpy as np

from . import tpms_fields as fields
from .tpms_adapt import TOL, bend
from .tpms_extract import _CORNERS, cubes_with_surface, extract, grid_axes

PROBE_SAMPLES = 60_000     # grid samples of the larger probe
PROBE_RES = 10             # highest Detail of the probes
SAMPLE_CUBES = 8000        # cubes tested for the refinement share
# plain triangles never exceeded ~150 per cell and per Detail^2 on random
# parameter sets (thin walls, Genome 3, strong Warp): a safe upper bound
# that lets small objects skip the probe altogether
SAFE_PER_CELL = 200.0

# growth of the triangle count with Refine n, for a share phi of split
# surface cubes: ratio = 1 + A_n * (1 - exp(-B * phi))
_REFINE_A = {1: 0.0, 2: 3.4, 3: 11.5}
_REFINE_B = {1: 1.0, 2: 2.75, 3: 1.25}


def _count(q, prof, res):
    f = fields.Field(dict(q, res=res))
    return len(extract(f, prof, refine=1)[1])


class Probe:
    """Measurements of one parameter set, cheap compared with a build."""

    def __init__(self, p):
        from .tpms_mesh import make_profile
        self.q = fields.complete(p)
        self.fld = fields.Field(self.q)
        self.prof = make_profile(self.fld)        # profile of the real Detail
        self._phi = {}
        self._fit = False

    def _fit_plain(self):
        """Count the triangles on one or two coarse grids (done on demand)."""
        self._fit = True
        q = self.q
        res = int(q["res"])
        rb = min(res, PROBE_RES, fields.auto_res(dict(q, res=PROBE_RES), PROBE_SAMPLES))
        rb = max(4, rb)
        self.exact = None
        if rb >= res:                              # small: just count
            self.exact = _count(q, self.prof, res)
            self.a, self.b = self.exact / float(res * res), 0.0
        else:
            ra = max(4, int(round(rb * 0.6)))
            if ra >= rb:
                ra = rb - 1
            ta, tb = _count(q, self.prof, ra), _count(q, self.prof, rb)
            # T = a r^2 + b r through the two counts
            det = ra * ra * rb - rb * rb * ra
            a = (ta * rb - tb * ra) / det
            b = (ra * ra * tb - rb * rb * ta) / det
            if a <= 0:                              # keep it sensible
                a, b = tb / float(rb * rb), 0.0
            self.a, self.b = a, b

    def phi(self, res):
        """Share of surface cubes that Refine splits at this Detail."""
        if res in self._phi:
            return self._phi[res]
        q = dict(self.q, res=res)
        fld = fields.Field(q)
        axes = grid_axes(fld)
        n = np.array([len(a) - 1 for a in axes])
        rng = np.random.default_rng(1234)
        idx = rng.integers(0, n, size=(SAMPLE_CUBES, 3))
        h = 1.0 / fld.res
        base = np.stack([axes[i][idx[:, i]] for i in range(3)], axis=1)
        pts = base[:, None, :] + _CORNERS[None] * h               # (K, 8, 3)
        ctr = base + 0.5 * h
        allp = np.concatenate([pts.reshape(-1, 3), ctr])
        s, _ = fld.sigma(allp[:, 0], allp[:, 1], allp[:, 2], grad=False)
        b, _ = fld.beta(allp[:, 0], allp[:, 1], allp[:, 2])
        K = SAMPLE_CUBES
        S, B = s[:8 * K].reshape(K, 8), b[:8 * K].reshape(K, 8)
        surf = cubes_with_surface(self.prof.lines, S.min(1), S.max(1),
                                  B.min(1), B.max(1))
        if not surf.any():
            val = 0.0
        else:
            e = bend(S[surf], B[surf], s[8 * K:][surf], b[8 * K:][surf], h)
            val = float(np.mean(e > TOL))
        self._phi[res] = val
        return val

    def bound(self, res, refine):
        """Cheap upper bound of the triangles (no probe needed)."""
        cells = 1
        for c in self.q["cells"]:
            cells *= max(1, int(c))
        return SAFE_PER_CELL * cells * res * res * self._grow(res, refine)

    def _grow(self, res, refine):
        n = max(1, min(3, int(refine)))
        if n == 1:
            return 1.0
        return 1.0 + _REFINE_A[n] * (1.0 - math.exp(-_REFINE_B[n] * self.phi(res)))

    def plain(self, res):
        if not self._fit:
            self._fit_plain()
        if self.exact is not None and res == int(self.q["res"]):
            return float(self.exact)
        return max(self.a * res * res + self.b * res, 0.0)

    def tris(self, res, refine):
        return int(self.plain(res) * self._grow(res, refine))


def plan(p, refine, cap, min_res=4):
    """Settings that keep the estimated triangles under `cap`.

    Returns (res, refine, estimate or None when not needed, capped)."""
    q = fields.complete(p)
    res0 = int(q["res"])
    refine = max(1, int(refine))
    probe = Probe(q)
    if probe.bound(res0, refine) <= cap:          # clearly small: no probe
        return res0, refine, None, False
    est = probe.tris(res0, refine)
    if est <= cap:
        return res0, refine, est, False
    # 1. less refinement
    for n in range(refine - 1, 0, -1):
        est = probe.tris(res0, n)
        if est <= cap:
            return res0, n, est, True
    # 2. lower Detail, Refine off: T grows smoothly with r, so solve for it
    res = res0
    while res > min_res:
        res -= 1
        est = probe.tris(res, 1)
        if est <= cap:
            break
    return res, 1, est, True
