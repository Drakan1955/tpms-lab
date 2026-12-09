"""TPMS Lab - surface extraction (pure numpy, no Blender dependency).

"Profile marching tetrahedra":

The grid samples only the two SMOOTH functions sigma and beta (see
tpms_fields). Inside each tetrahedron of the grid both are linear, so every
boundary piece h_j(sigma, beta) = 0 of the profile (see tpms_profile) is a
flat polygon there, which is cut exactly against its two neighbouring
pieces. Consequences:

* the two faces of a sheet are two different level sets (sigma = +tau and
  sigma = -tau): a wall much thinner than the grid step is still found and
  never gets holes, because no sample has to fall inside the wall;
* the cut edges are exact rounded profiles, not a function sampled across a
  crease, so they come out without teeth;
* the pieces meet along shared edges with shared vertices: the result is a
  closed, watertight mesh.

Every output vertex remembers on which piece (or between which two pieces)
it lies, so the next step can move it onto the exact surface.
"""
import numpy as np

_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
                     [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]])
_TETS = np.array([[0, 1, 3, 7], [0, 3, 2, 7], [0, 2, 6, 7],
                  [0, 6, 4, 7], [0, 4, 5, 7], [0, 5, 1, 7]])

KIND_EDGE = 0      # vertex on a grid edge, on one piece
KIND_CREASE = 1    # vertex on a grid face, where two pieces meet


def grid_axes(fld):
    """Sample positions, a few steps beyond the clipping shape on every side.
    The shape boundary is placed half-way between two layers of samples."""
    s = 1.0 / fld.res
    axes = []
    for n in fld.cells:
        k = n * fld.res
        off = 0.5 if k % 2 == 0 else 0.0
        m = k // 2 + 3
        axes.append(s * (np.arange(-m, m + 1) + off))
    return axes


class Grid:
    """Samples of sigma and beta on the regular grid, plus the vertices that
    the adaptive refinement adds (ids from n_grid on). Every vertex has exact
    integer coordinates on a lattice S times finer than the grid."""

    def __init__(self, fld, S=1):
        self.fld = fld
        self.axes = grid_axes(fld)
        self.shape = tuple(len(a) for a in self.axes)
        self.S = int(S)
        self.origin = np.array([a[0] for a in self.axes])
        self.step = 1.0 / fld.res
        U, V, W = np.meshgrid(*self.axes, indexing="ij")
        sig, _ = fld.sigma(U.ravel(), V.ravel(), W.ravel(), grad=False)
        bet, _ = fld.beta(U.ravel(), V.ravel(), W.ravel())
        del U, V, W
        self.n_grid = len(sig)
        self.sig = sig
        self.bet = bet
        self._extra = np.zeros((0, 3), dtype=np.int64)
        mx, my, mz = self.shape
        S = sig.reshape(self.shape)
        B = bet.reshape(self.shape)
        # range of sigma and beta on each cube (from its 8 corners)
        sl = [(slice(dx, mx - 1 + dx), slice(dy, my - 1 + dy), slice(dz, mz - 1 + dz))
              for dx, dy, dz in _CORNERS]
        self.smin = np.minimum.reduce([S[s] for s in sl])
        self.smax = np.maximum.reduce([S[s] for s in sl])
        self.bmin = np.minimum.reduce([B[s] for s in sl])
        self.bmax = np.maximum.reduce([B[s] for s in sl])

    # -- vertices -------------------------------------------------------------
    @property
    def n_extra(self):
        return len(self._extra)

    def reset_extra(self):
        self._extra = np.zeros((0, 3), dtype=np.int64)
        self.sig = self.sig[:self.n_grid]
        self.bet = self.bet[:self.n_grid]

    def extra_coords(self):
        return self._extra

    def lattice_pos(self, c):
        return self.origin + c * (self.step / self.S)

    def add_vertices(self, c):
        """New vertices at lattice coordinates c (n, 3); returns their ids."""
        p = self.lattice_pos(c)
        s, _ = self.fld.sigma(p[:, 0], p[:, 1], p[:, 2], grad=False)
        b, _ = self.fld.beta(p[:, 0], p[:, 1], p[:, 2])
        first = self.n_grid + len(self._extra)
        self._extra = np.concatenate([self._extra, c.astype(np.int64)])
        self.sig = np.concatenate([self.sig, s])
        self.bet = np.concatenate([self.bet, b])
        return np.arange(first, first + len(c))

    def icoord(self, ids):
        """Integer lattice coordinates of any vertex ids (any shape)."""
        ids = np.asarray(ids)
        _, my, mz = self.shape
        g = np.minimum(ids, self.n_grid - 1)
        c = np.stack([g // (my * mz), (g // mz) % my, g % mz], axis=-1) * self.S
        if len(self._extra):
            ex = ids >= self.n_grid
            if ex.any():
                c[ex] = self._extra[ids[ex] - self.n_grid]
        return c

    def pos(self, ids):
        return self.lattice_pos(self.icoord(ids))

    def sig_of(self, ids):
        return self.sig[ids]

    def bet_of(self, ids):
        return self.bet[ids]

    def cube_range(self, line):
        """Lowest and highest value of a profile line over each cube
        (conservative: taken over the cube's (sigma, beta) box)."""
        a, b, c = line
        lo = c + np.minimum(a * self.smin, a * self.smax) + np.minimum(b * self.bmin, b * self.bmax)
        hi = c + np.maximum(a * self.smin, a * self.smax) + np.maximum(b * self.bmin, b * self.bmax)
        return lo, hi

    def tets_of(self, cube_mask):
        ci, cj, ck = np.nonzero(cube_mask)
        _, my, mz = self.shape
        base = (ci * my + cj) * mz + ck
        off = (_CORNERS[:, 0] * my + _CORNERS[:, 1]) * mz + _CORNERS[:, 2]
        corner_ids = base[:, None] + off[None, :]            # (C, 8)
        return corner_ids[:, _TETS].reshape(-1, 4)            # (6C, 4)


# ----------------------------------------------------------------------------
# Polygons of one piece
# ----------------------------------------------------------------------------

class Polys:
    """A batch of convex polygons, padded to K vertices.

    Per vertex: kind, key (3 ints), pos (3), sig, bet.
    Per edge k (vertex k -> k+1): the grid face it lies on (3 ids) or -1
    when it runs inside a tetrahedron (a crease between two pieces).
    """

    def __init__(self, n, K):
        self.cnt = np.zeros(n, dtype=np.int64)
        self.kind = np.zeros((n, K), dtype=np.int8)
        self.key = np.full((n, K, 3), -1, dtype=np.int64)
        self.pos = np.zeros((n, K, 3))
        self.sig = np.zeros((n, K))
        self.bet = np.zeros((n, K))
        self.face = np.full((n, K, 3), -1, dtype=np.int64)

    def take(self, rows):
        out = Polys(0, self.kind.shape[1])
        for name in ("cnt", "kind", "key", "pos", "sig", "bet", "face"):
            setattr(out, name, getattr(self, name)[rows])
        return out

    @staticmethod
    def concat(parts, K):
        out = Polys(0, K)
        parts = [p for p in parts if len(p.cnt)]
        if not parts:
            return out
        for name in ("cnt", "kind", "key", "pos", "sig", "bet", "face"):
            arrs = []
            for p in parts:
                a = getattr(p, name)
                if a.ndim > 1 and a.shape[1] < K:
                    pad = [(0, 0), (0, K - a.shape[1])] + [(0, 0)] * (a.ndim - 2)
                    fill = -1 if name in ("key", "face") else 0
                    a = np.pad(a, pad, constant_values=fill)
                arrs.append(a)
            setattr(out, name, np.concatenate(arrs))
        return out


def _face_of(e0lo, e0hi, e1lo, e1hi):
    """Grid face (sorted 3 ids) holding two tet edges that share a vertex."""
    s = np.sort(np.stack([e0lo, e0hi, e1lo, e1hi], axis=-1), axis=-1)
    mid = np.where(s[..., 0] == s[..., 1], s[..., 2], s[..., 1])
    return np.stack([s[..., 0], mid, s[..., 3]], axis=-1)


# for each of the 16 inside/outside patterns of a tet: its corners with the
# inside ones first (stable order)
_INSIDE_FIRST = np.array([sorted(range(4), key=lambda i: not (m >> i) & 1)
                          for m in range(16)])


def _mt_polys(grid, tv, hv, j):
    """Cross sections of the plane h_j = 0 with the tetrahedra tv (M, 4)."""
    ins = hv > 0
    c = ins.sum(axis=1)
    code = ins[:, 0] + 2 * ins[:, 1] + 4 * ins[:, 2] + 8 * ins[:, 3]
    order = _INSIDE_FIRST[code]                           # inside first
    o = np.take_along_axis(tv, order, axis=1)
    oh = np.take_along_axis(hv, order, axis=1)
    groups = []
    for cc, pairs in ((1, [(0, 1), (0, 2), (0, 3)]),
                      (3, [(0, 3), (1, 3), (2, 3)]),
                      (2, [(0, 2), (0, 3), (1, 3), (1, 2)])):
        m = c == cc
        if not m.any():
            continue
        oi, ohi = o[m], oh[m]
        a = np.stack([oi[:, p] for p, _ in pairs], axis=1)     # inside ends
        b = np.stack([oi[:, q] for _, q in pairs], axis=1)     # outside ends
        ha = np.stack([ohi[:, p] for p, _ in pairs], axis=1)
        hb = np.stack([ohi[:, q] for _, q in pairs], axis=1)
        groups.append((a, b, ha, hb))
    parts = []
    for a, b, ha, hb in groups:
        n, k = a.shape
        # orientation from exact integer grid coordinates: the normal of the
        # polygon must point from the inside corners to the outside ones
        ia, ib = grid.icoord(a), grid.icoord(b)
        mid = ia + ib
        nrm = np.cross(mid[:, 1] - mid[:, 0], mid[:, 2] - mid[:, 0])
        dirv = ib.sum(axis=1) - ia.sum(axis=1)
        flip = np.einsum("ij,ij->i", nrm, dirv) < 0
        a[flip] = a[flip][:, ::-1]
        b[flip] = b[flip][:, ::-1]
        ia[flip] = ia[flip][:, ::-1]
        ib[flip] = ib[flip][:, ::-1]
        ha[flip] = ha[flip][:, ::-1]
        hb[flip] = hb[flip][:, ::-1]
        P = Polys(n, k)
        P.cnt[:] = k
        t = ha / (ha - hb)
        pa, pb = grid.lattice_pos(ia), grid.lattice_pos(ib)
        P.pos[:, :k] = pa + t[..., None] * (pb - pa)
        P.sig[:, :k] = grid.sig[a] + t * (grid.sig[b] - grid.sig[a])
        P.bet[:, :k] = grid.bet[a] + t * (grid.bet[b] - grid.bet[a])
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        P.kind[:, :k] = KIND_EDGE
        P.key[:, :k, 0] = lo
        P.key[:, :k, 1] = hi
        P.key[:, :k, 2] = j
        nxt = np.roll(np.arange(k), -1)
        P.face[:, :k] = _face_of(lo, hi, lo[:, nxt], hi[:, nxt])
        parts.append(P)
    return parts


def _clip(P, line, pv, V):
    """Keep the part of every polygon where line > 0 (Sutherland-Hodgman).
    New vertices lie where the piece meets the next one: profile corner pv,
    whose (sigma, beta) is exactly V."""
    a, b, c = line
    K = P.kind.shape[1]
    n = len(P.cnt)
    if n == 0:
        return []
    h = a * P.sig + b * P.bet + c
    valid = np.arange(K)[None, :] < P.cnt[:, None]
    ins = (h > 0) | ~valid
    outs = (h <= 0) | ~valid
    all_in = ins.all(axis=1)
    all_out = outs.all(axis=1)
    mixed = ~(all_in | all_out)
    if all_in.all():
        return [P]                      # nothing to cut: no copy
    keep = P.take(np.nonzero(all_in)[0])
    if not mixed.any():
        return [keep]
    Q = P.take(np.nonzero(mixed)[0])
    hq = h[mixed]
    m = len(Q.cnt)
    R = Polys(m, K + 1)
    rows = np.arange(m)
    ptr = np.zeros(m, dtype=np.int64)
    inq = hq > 0

    for k in range(K):
        act = k < Q.cnt
        if not act.any():
            break
        nx = np.where(k + 1 < Q.cnt, k + 1, 0)
        ic = inq[rows, k]
        inn = inq[rows, nx]
        cur_face = Q.face[rows, k]
        # 1. the current vertex, if inside
        sel = act & ic
        if sel.any():
            r = rows[sel]
            pr = ptr[r]
            R.kind[r, pr] = Q.kind[r, k]
            R.key[r, pr] = Q.key[r, k]
            R.pos[r, pr] = Q.pos[r, k]
            R.sig[r, pr] = Q.sig[r, k]
            R.bet[r, pr] = Q.bet[r, k]
            R.face[r, pr] = cur_face[sel]
            ptr[r] += 1
        # 2. the crossing on edge k -> nx
        sel = act & (ic != inn)
        if sel.any():
            r = rows[sel]
            pr = ptr[r]
            h0, h1 = hq[r, k], hq[r, nx[sel]]
            t = (h0 / (h0 - h1))[:, None]
            pos = Q.pos[r, k] + t * (Q.pos[r, nx[sel]] - Q.pos[r, k])
            # an exit continues along the crease, an entry along edge k
            out_face = np.where(ic[:, None], -1, cur_face)
            # a crease vertex is identified by its grid face and the profile
            # corner (coded in `kind`), so both pieces and both tetrahedra
            # that touch it find the same vertex
            R.kind[r, pr] = KIND_CREASE + pv * 2
            R.key[r, pr] = cur_face[sel]
            R.pos[r, pr] = pos
            R.sig[r, pr] = V[0]
            R.bet[r, pr] = V[1]
            R.face[r, pr] = out_face[sel]
            ptr[r] += 1
    R.cnt = ptr
    R = R.take(np.nonzero(R.cnt >= 3)[0])
    return [keep, R]


# ----------------------------------------------------------------------------
# Whole surface
# ----------------------------------------------------------------------------

def crossing_tets(prof, sig, bet):
    """True for the tetrahedra (corner values (M, 4)) that hold a piece."""
    L = prof.lines
    nl = len(L)
    H = [L[j, 0] * sig + L[j, 1] * bet + L[j, 2] for j in range(nl)]
    out = np.zeros(sig.shape[0], dtype=bool)
    for j in range(nl):
        pos = H[j] > 0
        m = pos.any(axis=1) & ~pos.all(axis=1)
        for nb in (j - 1, j + 1):
            if 0 <= nb < nl:
                m &= (H[nb] > 0).any(axis=1)
        out |= m
    return out


def surface_cubes(grid, prof):
    """Cubes that may hold a piece (conservative)."""
    return cubes_with_surface(prof.lines, grid.smin, grid.smax,
                              grid.bmin, grid.bmax)


def _line_range(line, smin, smax, bmin, bmax):
    a, b, c = line
    lo = c + np.minimum(a * smin, a * smax) + np.minimum(b * bmin, b * bmax)
    hi = c + np.maximum(a * smin, a * smax) + np.maximum(b * bmin, b * bmax)
    return lo, hi


def cubes_with_surface(L, smin, smax, bmin, bmax):
    """Same test on any set of cubes given their (sigma, beta) ranges."""
    nl = len(L)
    out = np.zeros(np.shape(smin), dtype=bool)
    for j in range(nl):
        lo, hi = _line_range(L[j], smin, smax, bmin, bmax)
        m = (lo <= 0) & (hi > 0)
        for nb in (j - 1, j + 1):
            if 0 <= nb < nl:
                m &= _line_range(L[nb], smin, smax, bmin, bmax)[1] > 0
        out |= m
    return out


def _piece_cubes(grid, L, j):
    nl = len(L)
    lo, hi = grid.cube_range(L[j])
    cube = (lo <= 0) & (hi > 0)
    for nb in (j - 1, j + 1):            # the neighbours must not cut it all
        if 0 <= nb < nl:
            _, hn = grid.cube_range(L[nb])
            cube &= hn > 0
    return cube


def extract(fld, prof, refine=1, budget=400_000, stats=None):
    """Return P (N, 3) positions on the piecewise linear surface, tris (T, 3),
    and con (N, 2): the profile pieces each vertex lies on (-1 if none).
    refine = n > 1 splits the cubes where the field bends too fast for the
    grid into n x n x n smaller ones."""
    n = max(1, int(refine))
    grid = Grid(fld, 2 * n if n > 1 else 1)
    L = prof.lines
    nl = len(L)
    zone = None
    ztets = np.zeros((0, 4), dtype=np.int64)
    if n > 1:
        from .tpms_adapt import refine as _refine
        zone, ztets, zpar = _refine(grid, fld, surface_cubes(grid, prof), n,
                                    budget=budget)
        if stats is not None and zone is not None:
            stats["special_cubes"] = int(zone.sum())
            stats["new_verts"] = int(grid.n_extra)
            stats["zone_tets"] = len(ztets)
    if len(ztets):
        zs, zb = grid.sig[ztets], grid.bet[ztets]
    flat = {"kind": [], "key": [], "pos": [], "tri": [], "n": 0}
    for j in range(nl):
        a, b, c = L[j]
        cube = _piece_cubes(grid, L, j)
        if zone is not None:
            cube &= ~zone
        tv = grid.tets_of(cube)
        hv = a * grid.sig[tv] + b * grid.bet[tv] + c
        if len(ztets):
            # the refined tets have samples inside the cube, so they are
            # tested on their own values, not on the cube's corners
            zh = a * zs + b * zb + c
            zp = zh > 0
            zsel = zp.any(axis=1) & ~zp.all(axis=1)
            tv = np.concatenate([tv, ztets[zsel]])
            hv = np.concatenate([hv, zh[zsel]])
        ins = hv > 0
        cnt = ins.sum(axis=1)
        sel = (cnt > 0) & (cnt < 4)
        tv, hv = tv[sel], hv[sel]
        if len(tv) == 0:
            continue
        batches = _mt_polys(grid, tv, hv, j)
        for nb, pv in ((j - 1, j - 1), (j + 1, j)):
            if 0 <= nb < nl:
                nxt = []
                for B in batches:
                    nxt += _clip(B, L[nb], pv, prof.verts[pv])
                batches = nxt
        for B in batches:
            _emit(B, flat)
    if not flat["kind"]:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros((0, 2), dtype=np.int64)
    kind = np.concatenate(flat["kind"]).astype(np.int64)
    key = np.concatenate(flat["key"])
    pos = np.concatenate(flat["pos"])
    tri_flat = np.concatenate(flat["tri"])

    # unique vertices: edge vertices by (grid edge, piece),
    # crease vertices by (grid face, profile corner)
    B = np.int64(1) << 27                 # vertex ids stay below 2^27
    is_e = kind == KIND_EDGE
    k1 = key[:, 0] * B + key[:, 1]
    k2 = np.where(is_e, key[:, 2], (np.int64(1) << 45) + key[:, 2] * 64 + kind)
    order = np.lexsort((k2, k1))
    s1, s2 = k1[order], k2[order]
    new = np.ones(len(order), dtype=bool)
    new[1:] = (s1[1:] != s1[:-1]) | (s2[1:] != s2[:-1])
    uid = np.cumsum(new) - 1
    inv = np.empty(len(order), dtype=np.int64)
    inv[order] = uid
    first = order[new]
    verts = pos[first]
    ukind = kind[first]
    con = np.full((len(first), 2), -1, dtype=np.int64)
    edge = ukind == KIND_EDGE
    con[edge, 0] = key[first[edge], 2]
    pv = (ukind[~edge] - KIND_CREASE) // 2
    con[~edge, 0] = pv
    con[~edge, 1] = pv + 1

    tris = inv[tri_flat]
    bad = (tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 0] == tris[:, 2])
    tris = tris[~bad]
    return verts, tris, con


def _emit(P, flat):
    """Append the vertices of a batch of polygons and their fan triangles."""
    for c in np.unique(P.cnt):
        if c < 3:
            continue
        rows = np.nonzero(P.cnt == c)[0]
        base = flat["n"]
        flat["kind"].append(P.kind[rows, :c].ravel())
        flat["key"].append(P.key[rows, :c].reshape(-1, 3))
        flat["pos"].append(P.pos[rows, :c].reshape(-1, 3))
        start = base + np.arange(len(rows)) * c
        for k in range(1, c - 1):
            flat["tri"].append(np.stack([start, start + k, start + k + 1], axis=1))
        flat["n"] = base + len(rows) * c
