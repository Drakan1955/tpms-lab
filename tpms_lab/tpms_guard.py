"""TPMS Lab - fold guard and mesh quality check (pure numpy).

The piecewise linear surface found by the extraction is almost never folded:
every triangle lies inside one tetrahedron and keeps the orientation of the
field (sharp spots appear only where a feature is smaller than the grid).
Moving the vertices onto the exact surface (Newton) and evening out
the triangles (relaxation) can fold it where the surface is badly defined:
where a wall touches the clipping shape almost tangentially, or where a
wall is very thin, two neighbouring vertices may be pushed in opposite
directions and a small triangle turns over (the "pyramid holes" and
"diamond notches").

`unfold()` accepts a move only as far as it keeps every pair of adjacent
triangles no sharper than it was before (within a margin): where the move
would fold the mesh, the vertices involved go only half way, then a quarter,
and so on, back to where they were if needed. Elsewhere the move is kept in
full, so the exact projection is untouched on the good parts.

`check()` measures what the user sees: the largest angle between adjacent
triangles, folded pairs, and badly shaped triangles.
"""
import numpy as np

FOLD_MARGIN = 25.0      # degrees a pair may get sharper in one move
FOLD_FLOOR = 75.0       # pairs up to this angle are always accepted
BACKTRACK = 10          # halvings before a vertex is put back


class Adjacency:
    """The pairs of triangles that share an edge (fixed topology)."""

    def __init__(self, tris, n_verts):
        t = np.asarray(tris, dtype=np.int64)
        a = np.concatenate([t[:, 0], t[:, 1], t[:, 2]])
        b = np.concatenate([t[:, 1], t[:, 2], t[:, 0]])
        fid = np.tile(np.arange(len(t)), 3)
        key = np.minimum(a, b) * n_verts + np.maximum(a, b)
        o = np.argsort(key, kind="stable")
        k = key[o]
        same = k[1:] == k[:-1]
        self.f0 = fid[o][:-1][same]
        self.f1 = fid[o][1:][same]
        self.tris = t
        self.n_verts = n_verts
        # the 4 vertices of each pair (shared edge and the two tips)
        self.quad = np.concatenate([t[self.f0], t[self.f1]], axis=1)
        self._vp = None

    def _index(self):
        """Pairs around each vertex (CSR), built only when first needed."""
        pv = self.quad.ravel()
        pid = np.repeat(np.arange(len(self.f0)), 6)
        o = np.argsort(pv, kind="stable")
        self._vp = pid[o]
        self._vstart = np.searchsorted(pv[o], np.arange(self.n_verts + 1))

    def pairs_of(self, verts):
        """Pairs that touch any of the given vertices (unique)."""
        if len(verts) == 0:
            return np.zeros(0, dtype=np.int64)
        if self._vp is None:
            self._index()
        st, en = self._vstart[verts], self._vstart[verts + 1]
        cnt = en - st
        idx = np.repeat(st - np.cumsum(np.r_[0, cnt[:-1]]), cnt) + np.arange(cnt.sum())
        return np.unique(self._vp[idx])


def _unit_normals(P, tris):
    n = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    return n / np.maximum(np.sqrt((n * n).sum(axis=1)), 1e-30)[:, None]


def normals(P, tris):
    n = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    a = np.linalg.norm(n, axis=1)
    return n / np.maximum(a, 1e-30)[:, None], 0.5 * a


def pair_angles(P, adj, pairs=None):
    """Angle in degrees between the normals of adjacent triangles (0 =
    flat, 180 = folded back), for all pairs or the given ones."""
    if pairs is None:
        n = _unit_normals(P, adj.tris)
        c = (n[adj.f0] * n[adj.f1]).sum(axis=1)
    else:
        c = (_unit_normals(P, adj.tris[adj.f0[pairs]])
             * _unit_normals(P, adj.tris[adj.f1[pairs]])).sum(axis=1)
    return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))


def unfold(P_from, P_to, adj, ref_angles, watch=None):
    """P_from + t (P_to - P_from), with t = 1 except around the pairs that
    the move would fold; there t is halved until they are no sharper than
    ref_angles (+ margin). The triangle normals are kept in a buffer and
    only those around moved vertices are computed again, so the cost
    follows the number of trouble spots."""
    limit = np.maximum(ref_angles + FOLD_MARGIN, FOLD_FLOOR)
    cos_limit = np.cos(np.radians(limit))
    if watch is None:                       # all pairs
        watch = np.arange(len(adj.f0))
    if len(watch) == 0:
        return P_to
    N = np.zeros((len(adj.tris), 3))
    tri = np.unique(np.concatenate([adj.f0[watch], adj.f1[watch]]))
    N[tri] = _unit_normals(P_to, adj.tris[tri])
    c = (N[adj.f0[watch]] * N[adj.f1[watch]]).sum(axis=1)
    bad = watch[c < cos_limit[watch]]
    if len(bad) == 0:
        return P_to
    watched = np.zeros(len(adj.f0), dtype=bool)
    watched[watch] = True
    move = P_to - P_from
    t = np.ones(len(P_from))
    P = P_to.copy()
    for k in range(BACKTRACK + 1):
        v = np.unique(adj.quad[bad].ravel())
        t[v] = 0.0 if k == BACKTRACK else t[v] * 0.5
        P[v] = P_from[v] + t[v, None] * move[v]
        near = adj.pairs_of(v)
        near = near[watched[near]]
        tri = np.unique(np.concatenate([adj.f0[near], adj.f1[near]]))
        N[tri] = _unit_normals(P, adj.tris[tri])
        cn = (N[adj.f0[near]] * N[adj.f1[near]]).sum(axis=1)
        bad = near[cn < cos_limit[near]]
        if len(bad) == 0:
            break
    return P


def quality(P, tris):
    """Shape quality of each triangle: 1 equilateral, 0 degenerate."""
    _, area = normals(P, tris)
    e = sum(((P[tris[:, (i + 1) % 3]] - P[tris[:, i]]) ** 2).sum(axis=1)
            for i in range(3))
    return 4.0 * np.sqrt(3.0) * area / np.maximum(e, 1e-30)


def check(P, tris, sharp=60.0, folded=150.0, poor=0.1):
    """Numbers that describe the visible defects of a mesh."""
    adj = Adjacency(tris, len(P))
    ang = pair_angles(P, adj)
    q = quality(P, tris)
    sharp_pairs = ang > sharp
    return dict(
        max_angle=float(ang.max()) if len(ang) else 0.0,
        sharp_vertices=int(len(np.unique(adj.quad[sharp_pairs][:, :3].ravel()))) if sharp_pairs.any() else 0,
        sharp_pairs=int(sharp_pairs.sum()),
        folded_pairs=int((ang > folded).sum()),
        poor_triangles=int((q < poor).sum()),
        min_quality=float(q.min()) if len(q) else 1.0,
    )
