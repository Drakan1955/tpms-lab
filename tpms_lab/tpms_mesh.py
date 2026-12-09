"""TPMS Lab - mesher (pure numpy, no Blender dependency).

1. profile marching tetrahedra (tpms_extract): a closed piecewise linear
   surface, whatever the thickness of the walls
2. every vertex is moved onto the exact surface with Newton steps that use
   the analytic gradient: vertices of one piece onto h_j = 0, vertices on
   a crease between two pieces onto h_j = h_j+1 = 0 (both at once)
3. optional tangential relaxation (creases slide only along themselves),
   re-projected so the shape does not shrink
"""
import numpy as np

from .tpms_fields import Field
from .tpms_profile import MIN_ARC_STEPS, sheet_profile, solid_profile
from .tpms_extract import extract
from .tpms_guard import Adjacency, pair_angles, unfold
from . import tpms_fields as _fields


# a shift far below any visible size, with no simple relation to the grid
_NUDGE = (3.0972e-7, 2.2361e-7)


def make_profile(fld, preview=False):
    p = fld.p
    m = 1 if preview else MIN_ARC_STEPS
    rho = _fields.edge_radius(p, fld.g0)
    step = 1.0 / fld.res
    if p["mode"] == "SHEET":
        tau = max(float(p["thickness"]), 1e-4) / fld.g0
        prof = sheet_profile(tau, rho, step, m)
    else:
        prof = solid_profile(rho, step, m)
    return prof.shifted(_NUDGE[0] * step, _NUDGE[1] * step)


# ----------------------------------------------------------------------------
# Projection onto the exact surface
# ----------------------------------------------------------------------------

def _pieces(fld, P):
    """sigma, beta and their gradients at the points P (N, 3)."""
    x, y, z = P[:, 0], P[:, 1], P[:, 2]
    s, gs = fld.sigma(x, y, z)
    b, gb = fld.beta(x, y, z)
    return s, gs.T, b, gb.T


def _clamp(step, limit):
    n = np.linalg.norm(step, axis=1)
    scale = np.where(n > limit, limit / np.maximum(n, 1e-30), 1.0)
    return step * scale[:, None]


def _well_defined(g, parts, lo=0.12, hi=0.35):
    """0..1 weight of a Newton step from the conditioning g / parts of a
    constraint (1 where its gradient is a clear sum of its components)."""
    c = g / np.maximum(parts, 1e-12)
    return np.clip((c - lo) / (hi - lo), 0.0, 1.0)


class Constraints:
    """What each vertex must satisfy.

    * on a straight piece of the profile (a wall face, the flat cut):
      h_j(sigma, beta) = 0;
    * on a crease between two straight pieces: both at once;
    * on a rounded corner (any chord of an arc, or a corner of the polygon
      next to an arc): the true circle, |(sigma, beta) - centre| = radius.
      The polygon only decided the triangles; the surface itself is smooth
      and meets the faces tangentially, so no crease is left along the arc.
    """

    def __init__(self, con, prof):
        L = prof.lines
        self.prof = prof
        j0 = con[:, 0]
        has1 = con[:, 1] >= 0
        j1 = np.where(has1, con[:, 1], 0)
        arc0 = prof.arc_of[j0]
        arc1 = np.where(has1, prof.arc_of[j1], -1)
        self.arc = np.where(arc0 >= 0, arc0, arc1)
        on_arc = self.arc >= 0
        self.crease = has1 & ~on_arc                 # two straight pieces
        self.line = ~on_arc                          # first constraint: a line
        self.j0, self.j1 = j0, j1
        self.a0, self.b0, self.c0 = L[j0, 0], L[j0, 1], L[j0, 2]
        self.a1, self.b1, self.c1 = L[j1, 0], L[j1, 1], L[j1, 2]
        k = np.where(on_arc, self.arc, 0)
        if len(prof.arcs):
            self.cs, self.cb, self.r = prof.arcs[k, 0], prof.arcs[k, 1], prof.arcs[k, 2]
        else:
            self.cs = self.cb = self.r = np.zeros(len(con))

    def near_cut(self):
        """Vertices on the cut or on its rounded edges: on an arc, on a
        crease, or on a piece that depends on beta (the flat cut)."""
        return (self.arc >= 0) | self.crease | (np.abs(self.b0) > 1e-12)

    def primary(self, s, gs, b, gb):
        """Residual, gradient and conditioning of the first constraint."""
        ns = np.linalg.norm(gs, axis=1)
        nb = np.linalg.norm(gb, axis=1)
        r = self.a0 * s + self.b0 * b + self.c0
        g = self.a0[:, None] * gs + self.b0[:, None] * gb
        parts = np.abs(self.a0) * ns + np.abs(self.b0) * nb
        arc = ~self.line
        if arc.any():
            ds = s[arc] - self.cs[arc]
            db = b[arc] - self.cb[arc]
            D = np.maximum(np.hypot(ds, db), 1e-12)
            r[arc] = self.r[arc] - D
            g[arc] = -(ds[:, None] * gs[arc] + db[:, None] * gb[arc]) / D[:, None]
            parts[arc] = (np.abs(ds) * ns[arc] + np.abs(db) * nb[arc]) / D
        return r, g, _well_defined(np.linalg.norm(g, axis=1), parts)

    def secondary(self, s, gs, b, gb):
        """The second line of the crease vertices (rows of self.crease)."""
        m = self.crease
        r = self.a1[m] * s[m] + self.b1[m] * b[m] + self.c1[m]
        g = self.a1[m][:, None] * gs[m] + self.b1[m][:, None] * gb[m]
        parts = (np.abs(self.a1[m]) * np.linalg.norm(gs[m], axis=1)
                 + np.abs(self.b1[m]) * np.linalg.norm(gb[m], axis=1))
        return r, g, _well_defined(np.linalg.norm(g, axis=1), parts)


def project(P, cons, fld, iters=4, limit=None, reach=None):
    """Move every vertex onto its constraint(s).

    `reach` caps the total displacement: the piecewise linear surface is
    already within a fraction of a grid step of the true one, so a vertex
    that wants to travel further is chasing another sheet or an ill-defined
    crease, and stays closer to where it was found. Where a constraint is
    ill-defined (a wall touching the cut almost tangentially) the step is
    shortened in proportion.
    """
    if limit is None:
        limit = 0.35 / fld.res
    if reach is None:
        reach = 0.6 / fld.res
    P0 = P
    P = P.copy()
    two = cons.crease
    one = ~two
    for _ in range(iters):
        s, gs, b, gb = _pieces(fld, P)
        r0, g0, w0 = cons.primary(s, gs, b, gb)
        step = np.zeros_like(P)
        # one constraint: x -= r g / |g|^2
        n2 = np.maximum((g0[one] ** 2).sum(axis=1), 1e-12)
        step[one] = (w0[one] * r0[one] / n2)[:, None] * g0[one]
        if two.any():
            # two constraints: least-norm step  x -= J^T (J J^T)^-1 r,
            # damped (Levenberg-Marquardt) where the pieces are almost parallel
            r1, g1, w1 = cons.secondary(s, gs, b, gb)
            g0t = g0[two]
            lam = 0.05 * (g0t * g0t + g1 * g1).sum(axis=1)
            m00 = (g0t * g0t).sum(axis=1) + lam
            m01 = (g0t * g1).sum(axis=1)
            m11 = (g1 * g1).sum(axis=1) + lam
            det = np.maximum(m00 * m11 - m01 * m01, 1e-30)
            l0 = (m11 * r0[two] - m01 * r1) / det
            l1 = (m00 * r1 - m01 * r0[two]) / det
            step[two] = (np.minimum(w0[two], w1)[:, None]
                         * (l0[:, None] * g0t + l1[:, None] * g1))
        P = P - _clamp(step, limit)
        P = P0 + _clamp(P - P0, reach)
    return P


# ----------------------------------------------------------------------------
# Relaxation
# ----------------------------------------------------------------------------

def relax(P, tris, cons, fld, iters):
    """Even out the triangles, keeping every vertex on its constraint and
    every crease vertex on its crease."""
    if iters <= 0 or len(tris) == 0:
        return P
    n = len(P)
    a = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]])
    b = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]])
    src = np.concatenate([a, b])
    dst = np.concatenate([b, a])
    key = np.unique(src * n + dst)          # each neighbour once
    src, dst = key // n, key % n
    two = cons.crease
    # crease vertices follow only their neighbours on the same crease
    same = (cons.j0[src] == cons.j0[dst]) & (cons.j1[src] == cons.j1[dst]) & two[dst]
    use = ~two[src] | same
    src, dst = src[use], dst[use]
    cnt = np.bincount(src, minlength=n).astype(np.float64)
    has = cnt > 0
    cnt = np.maximum(cnt, 1.0)
    step_lim = 0.5 / fld.res
    for _ in range(int(iters)):
        avg = np.empty_like(P)
        for c in range(3):
            avg[:, c] = np.bincount(src, weights=P[dst, c], minlength=n) / cnt
        d = np.where(has[:, None], avg - P, 0.0)
        s, gs, b, gb = _pieces(fld, P)
        _, g0, _ = cons.primary(s, gs, b, gb)
        g0 = g0 / np.maximum(np.linalg.norm(g0, axis=1), 1e-12)[:, None]
        one = ~two
        # sliding on the surface: remove the normal part
        d[one] -= (d[one] * g0[one]).sum(axis=1)[:, None] * g0[one]
        if two.any():
            _, g1, _ = cons.secondary(s, gs, b, gb)
            t = np.cross(g0[two], g1)
            t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
            d[two] = (d[two] * t).sum(axis=1)[:, None] * t
        P = project(P + 0.6 * _clamp(d, step_lim), cons, fld, iters=2)
    return P


# ----------------------------------------------------------------------------
# Clean up
# ----------------------------------------------------------------------------

def _is_closed(tris, n):
    """True when every directed edge appears once and has its opposite."""
    a = np.concatenate([tris[:, 0], tris[:, 1], tris[:, 2]]).astype(np.int64)
    b = np.concatenate([tris[:, 1], tris[:, 2], tris[:, 0]]).astype(np.int64)
    fwd = np.sort(a * n + b)
    rev = np.sort(b * n + a)
    return bool(np.array_equal(fwd, rev)) and not (fwd[1:] == fwd[:-1]).any()


def weld(P, tris, tol=1e-7):
    """Merge vertices that ended up at the same place (the surface passed
    exactly through a sample) and drop the triangles that collapse."""
    key = np.round(P / tol).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    if len(first) == len(P):
        return P, tris
    new = inv[tris]
    keep = ((new[:, 0] != new[:, 1]) & (new[:, 1] != new[:, 2])
            & (new[:, 0] != new[:, 2]))
    new = new[keep]
    if not _is_closed(new, len(first)):      # a pinch point: keep it as it was
        return P, tris
    return P[first], new


def _drop_unused(P, tris):
    used = np.zeros(len(P), dtype=bool)
    used[tris.ravel()] = True
    if used.all():
        return P, tris
    remap = np.cumsum(used) - 1
    return P[used], remap[tris]


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------

def generate(p, stats=None, refine=1, budget=400_000, iters=4, preview=False,
             guard=True):
    """Return (verts Nx3 float32, tris Mx3 int).
    refine: split factor of the cubes where the grid is too coarse (1 = off),
    budget: the most vertices the refinement may add,
    iters: Newton steps that move the vertices onto the exact surface,
    preview: lighter rounded edges for live editing,
    guard: never let projection and smoothing fold the mesh."""
    fld = Field(p)
    prof = make_profile(fld, preview)
    P, tris, con = extract(fld, prof, refine=refine, budget=budget, stats=stats)
    if len(tris) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int64)
    # the linear surface never folds: its angles are the reference that the
    # projection and the relaxation may not make much sharper
    cons = Constraints(con, prof)
    if guard:
        adj = Adjacency(tris, len(P))
        if preview:
            # live: only the rounded cut edges, where the pieces of the
            # profile are ill-defined and most folds come from; the pairs
            # that touch a vertex of the cut are watched
            rim = cons.near_cut()
            watch = np.nonzero(rim[adj.quad].any(axis=1))[0]
            ref = np.zeros(len(adj.f0))
            ref[watch] = pair_angles(P, adj, watch)
        else:
            # final build: every pair, so that walls thinner than the grid
            # (strong Warp / Genome, or a Detail lowered by the triangle cap)
            # cannot fold inside either
            watch = None
            ref = pair_angles(P, adj)
        P = unfold(P, project(P, cons, fld, iters=iters), adj, ref, watch)
    else:
        adj = ref = watch = None
        P = project(P, cons, fld, iters=iters)
    # the relaxation is checked once, as a whole move
    Pr = relax(P, tris, cons, fld, fld.p["smooth"])
    P = Pr if adj is None else unfold(P, Pr, adj, ref, watch)
    P, tris = weld(P, tris)
    P, tris = _drop_unused(P, tris)
    scale = float(fld.p["cell_size"])
    return (P * scale).astype(np.float32), tris
