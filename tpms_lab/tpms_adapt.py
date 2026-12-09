"""TPMS Lab - adaptive refinement of the grid (pure numpy).

Where the field bends faster than the grid can follow (strong Warp, Genome,
saddles, small rounded corners), the cube is split into n x n x n smaller
cubes (n = the "Refine" setting). A cube next to a split one becomes a
"transition" cube: it is cut into tetrahedra that join its centre to the
triangles of its faces, and each face is triangulated exactly like the face
of the neighbour that shares it. So the fine and the coarse parts meet
without gaps, without any chain reaction through the grid, and the result
stays watertight.

Face rules (the same for the two cubes that share a face):
  fine   one of the two cubes is split: the n x n grid of the face
  plain  no edge of the face is split: the two triangles of the grid
  fan    some edge is split: a fan from the centre of the face

All vertices sit on a lattice 2n times finer than the grid, so keys and
orientation tests stay exact integers.
"""
import numpy as np

from .tpms_extract import _CORNERS, _TETS

TOL = 0.3           # allowed bend of the linear pieces, in grid steps

# the 6 faces of a cube: (axis, side, u, v, corners in cyclic order)
_FACES = []
for _ax in range(3):
    for _side in (0, 1):
        _u, _v = [a for a in range(3) if a != _ax]
        _cyc = []
        for _a, _b in ((0, 0), (1, 0), (1, 1), (0, 1)):
            _c = [0, 0, 0]
            _c[_ax] = _side
            _c[_u] = _a
            _c[_v] = _b
            _cyc.append(_c)
        _FACES.append((_ax, _side, _u, _v, np.array(_cyc)))


def bend(S, B, sc, bc, h):
    """Bend of cubes, in grid steps: how far sigma and beta at the centre
    (sc, bc) are from the middle of the main diagonal, compared with the
    gradient estimated from the 8 corners S, B (n, 8)."""
    def rel(c, V):
        e = np.abs(c - 0.5 * (V[:, 0] + V[:, 7]))
        g = np.sqrt(sum(((V[:, _CORNERS[:, a] == 1].mean(1)
                          - V[:, _CORNERS[:, a] == 0].mean(1)) / h) ** 2
                        for a in range(3)))
        return e / np.maximum(g, 1e-3) / h
    return np.maximum(rel(sc, S), rel(bc, B))


def flag_cubes(grid, fld, cube_mask, tol=TOL):
    """Among the cubes that hold surface, those whose main diagonal bends
    by more than tol grid steps (measured at the cube centre). Returns the
    mask and the error of every cube (in grid steps)."""
    ci, cj, ck = np.nonzero(cube_mask)
    out = np.zeros(cube_mask.shape, dtype=bool)
    err = np.zeros(cube_mask.shape)
    if len(ci) == 0:
        return out, err
    mx, my, mz = grid.shape
    base = (ci * my + cj) * mz + ck
    off = (_CORNERS[:, 0] * my + _CORNERS[:, 1]) * mz + _CORNERS[:, 2]
    ids = base[:, None] + off[None, :]
    h = grid.step
    ctr = np.stack([grid.axes[0][ci], grid.axes[1][cj], grid.axes[2][ck]], axis=1) + 0.5 * h
    sc, _ = fld.sigma(ctr[:, 0], ctr[:, 1], ctr[:, 2], grad=False)
    bc, _ = fld.beta(ctr[:, 0], ctr[:, 1], ctr[:, 2])
    e = bend(grid.sig[ids], grid.bet[ids], sc, bc, h)
    bad = e > tol
    out[ci[bad], cj[bad], ck[bad]] = True
    err[ci, cj, ck] = e
    return out, err


def _shift(mask, d):
    """mask moved by the integer offset d (no wrap)."""
    out = np.zeros_like(mask)
    src = []
    dst = []
    for ax in range(3):
        n = mask.shape[ax]
        k = d[ax]
        if k >= 0:
            src.append(slice(0, n - k))
            dst.append(slice(k, n))
        else:
            src.append(slice(-k, n))
            dst.append(slice(0, n + k))
    out[tuple(dst)] = mask[tuple(src)]
    return out


class Refinement:
    """Fine and transition cubes, as explicit tetrahedra."""

    def __init__(self, grid, fine, n):
        self.grid = grid
        self.n = n
        self.fine = fine
        # an edge of the grid is split when one of the 4 cubes around it is
        # fine; a cube is "transition" when one of its 12 edges is split
        near = np.zeros_like(fine)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if abs(dx) + abs(dy) + abs(dz) in (1, 2):
                        near |= _shift(fine, (dx, dy, dz))
        self.trans = near & ~fine
        self.special = fine | self.trans
        self._req = []            # lattice points requested
        self._count = 0

    def _points(self, c):
        """Register lattice points c (..., 3); returns their slot numbers."""
        flat = np.asarray(c, dtype=np.int64).reshape(-1, 3)
        start = self._count
        self._req.append(flat)
        self._count += len(flat)
        return (start + np.arange(len(flat))).reshape(np.shape(c)[:-1])

    def build(self):
        """Tetrahedra (M, 4) of the fine and transition cubes, as vertex ids
        of the grid (new vertices are added to it)."""
        g = self.grid
        n = self.n
        S = g.S
        st = S // n                       # lattice steps per sub-cube
        tets = []
        par = []                          # parent cube of every tet
        flat = lambda c: (c[..., 0] * self.fine.shape[1] + c[..., 1]) * self.fine.shape[2] + c[..., 2]
        fi = np.argwhere(self.fine)
        if len(fi):
            a = np.arange(n)
            sub = np.stack(np.meshgrid(a, a, a, indexing="ij"), -1).reshape(-1, 3)
            corners = (fi[:, None, None, :] * S
                       + (sub[None, :, None, :] + _CORNERS[None, None, :, :]) * st)
            slots = self._points(corners)                 # (F, n^3, 8)
            tets.append(slots[:, :, _TETS].reshape(-1, 4))
            par.append(np.repeat(flat(fi), n ** 3 * 6))
        ti = np.argwhere(self.trans)
        if len(ti):
            centre = self._points(ti * S + S // 2)        # (T,)
            for ax, side, u, v, cyc in _FACES:
                for rows, t3 in self._face_tris(ti, ax, side, u, v, cyc):
                    c = np.repeat(centre[rows][:, None, None], t3.shape[1], axis=1)
                    tets.append(np.concatenate([t3, c], axis=-1).reshape(-1, 4))
                    par.append(np.repeat(flat(ti[rows]), t3.shape[1]))
        if not tets:
            return np.zeros((0, 4), dtype=np.int64), np.zeros(0, dtype=np.int64)
        tets = np.concatenate(tets)
        par = np.concatenate(par)
        ok = (tets >= 0).all(axis=1)
        tets, par = tets[ok], par[ok]
        # resolve lattice points: grid vertices or new vertices
        req = np.concatenate(self._req)
        W = int(max(g.shape)) * S + 1
        key = (req[:, 0] * W + req[:, 1]) * W + req[:, 2]
        uk, first, inv = np.unique(key, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        uc = req[first]
        ids = np.empty(len(uk), dtype=np.int64)
        on_grid = (uc % S == 0).all(axis=1)
        gi = uc[on_grid] // S
        _, my, mz = g.shape
        ids[on_grid] = (gi[:, 0] * my + gi[:, 1]) * mz + gi[:, 2]
        if (~on_grid).any():
            ids[~on_grid] = g.add_vertices(uc[~on_grid])
        return ids[inv][tets], par

    def _face_tris(self, ti, ax, side, u, v, cyc):
        """Triangles (as lattice slots) of one face of each transition cube."""
        g = self.grid
        n = self.n
        S = g.S
        st = S // n
        d = np.zeros(3, dtype=np.int64)
        d[ax] = 1 if side else -1
        q = ti + d
        inb = ((q >= 0) & (q < np.array(self.fine.shape))).all(axis=1)
        nb_fine = np.zeros(len(ti), dtype=bool)
        qq = q[inb]
        nb_fine[inb] = self.fine[qq[:, 0], qq[:, 1], qq[:, 2]]
        split = np.stack([self._edge_split(ti, cyc[k], cyc[(k + 1) % 4])
                          for k in range(4)], axis=1)          # (T, 4)
        any_split = split.any(axis=1)
        out = []
        base = ti * S
        # fine faces: n x n squares, diagonal from the low to the high corner
        rows = np.nonzero(nb_fine)[0]
        if len(rows):
            a = np.arange(n)
            A, B = np.meshgrid(a, a, indexing="ij")
            A, B = A.ravel(), B.ravel()

            def P(da, db):
                c = np.zeros((len(rows), len(A), 3), dtype=np.int64) + base[rows][:, None]
                c[..., ax] += side * S
                c[..., u] += (A + da) * st
                c[..., v] += (B + db) * st
                return self._points(c)
            p00, p10, p11, p01 = P(0, 0), P(1, 0), P(1, 1), P(0, 1)
            t1 = np.stack([p00, p10, p11], -1)
            t2 = np.stack([p00, p11, p01], -1)
            out.append((rows, np.concatenate([t1, t2], axis=1)))
        # plain faces: the two triangles of the grid
        rows = np.nonzero(~nb_fine & ~any_split)[0]
        if len(rows):
            s = self._points(base[rows][:, None, :] + cyc[None] * S)   # (R, 4)
            t = np.stack([np.stack([s[:, 0], s[:, 1], s[:, 2]], -1),
                          np.stack([s[:, 0], s[:, 2], s[:, 3]], -1)], axis=1)
            out.append((rows, t))
        # fan faces: from the centre of the face to the (split) boundary
        rows = np.nonzero(~nb_fine & any_split)[0]
        if len(rows):
            fc = base[rows].copy()
            fc[:, ax] += side * S
            fc[:, u] += S // 2
            fc[:, v] += S // 2
            cs = self._points(fc)                               # (R,)
            seg = []
            for k in range(4):
                p0, p1 = cyc[k], cyc[(k + 1) % 4]
                t = np.arange(n)                                # without the end
                c = (base[rows][:, None, :] + p0[None, None] * S
                     + (p1 - p0)[None, None] * (t[None, :, None] * st))
                sp = split[rows, k]
                # an edge that is not split keeps only its start corner: the
                # other points collapse onto it (degenerate, dropped below)
                c[~sp] = base[rows][~sp][:, None, :] + p0[None, None] * S
                seg.append(c)
            ring = np.concatenate(seg, axis=1)                  # (R, 4n, 3)
            rs = self._points(ring)
            nxt = np.roll(np.arange(ring.shape[1]), -1)
            same = (ring == ring[:, nxt]).all(axis=2)
            t = np.stack([rs, rs[:, nxt], np.repeat(cs[:, None], rs.shape[1], 1)], -1)
            t = np.where(same[..., None], -1, t)
            out.append((rows, t))
        return out

    def _edge_split(self, ti, p0, p1):
        """Is the cube edge from corner p0 to p1 split (a fine cube around it)?"""
        ax = int(np.nonzero(p1 - p0)[0][0])
        lo = np.minimum(p0, p1)
        o = [a for a in range(3) if a != ax]
        res = np.zeros(len(ti), dtype=bool)
        for s0 in (-1, 0):
            for s1 in (-1, 0):
                d = np.zeros(3, dtype=np.int64)
                d[o[0]] = lo[o[0]] + s0
                d[o[1]] = lo[o[1]] + s1
                q = ti + d
                inb = ((q >= 0) & (q < np.array(self.fine.shape))).all(axis=1)
                qq = q[inb]
                res[inb] |= self.fine[qq[:, 0], qq[:, 1], qq[:, 2]]
        return res


def refine(grid, fld, surface, n, tol=TOL, budget=400_000):
    """Choose the fine cubes (within the budget of new vertices) and build
    the tetrahedra of the refined zone. Returns (special cube mask, tets)."""
    fine, err = flag_cubes(grid, fld, surface, tol)
    per_cube = (n + 1) ** 3 - 8
    cap = max(1, budget // max(per_cube, 1))
    if fine.sum() > cap:                   # keep the worst cubes
        thr = np.sort(err[fine])[-cap]
        fine &= err >= thr
    if not fine.any():
        return None, np.zeros((0, 4), dtype=np.int64), np.zeros(0, dtype=np.int64)
    R = Refinement(grid, fine, n)
    tets, par = R.build()
    return R.special, tets, par
