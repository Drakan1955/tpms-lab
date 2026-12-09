"""TPMS Lab - cross-section profile of the solid (pure numpy).

The solid is the set of points whose pair (sigma, beta) lies inside a convex
region R of the plane (sigma: signed field in cell units, beta: depth inside
the clipping shape). R is stored as a chain of lines h_j(sigma, beta) =
a_j*sigma + b_j*beta + c_j, each > 0 on the inside, so that the boundary of
the solid is made of the pieces {h_j = 0} between the neighbouring lines.

  sheet:  |sigma| < tau, beta > 0, the two corners rounded with radius rho
          (rho = tau gives a half-round bead along the cut)
  solid:  sigma > 0, beta > 0, the corner rounded with radius rho

Because every h_j is linear in (sigma, beta), it is linear inside each
tetrahedron of the grid once sigma and beta are: the mesher can cut each
piece exactly, however thin the wall is.
"""
import math

import numpy as np

MAX_ARC_STEPS = 4      # segments of a quarter of a rounded corner
MIN_ARC_STEPS = 3      # fewer leave visible ridges across a thin rim


def arc_steps(rho, step, min_steps=MIN_ARC_STEPS):
    """Fewer segments for a corner that is small compared to the grid:
    each segment is a strip of triangles of its own. At least three for a
    finished mesh, so a thin rim keeps enough vertices across to follow the
    true arc smoothly (the live preview may use one)."""
    return int(max(min_steps, min(MAX_ARC_STEPS, np.ceil(2.0 * rho / step))))


class Profile:
    """lines: (n, 3) rows (a, b, c), unit normals pointing inside.
    verts: (n-1, 2) corner between line j and line j+1.
    arcs: (k, 3) rows (centre sigma, centre beta, radius) of the rounded
    corners; arc_of[j] is the arc that line j approximates (-1: straight).

    The lines (a polygon) decide which triangles exist and how they join,
    because they can be cut exactly inside each tetrahedron. The vertices
    on the rounded corners are then moved onto the true arcs, so the
    finished surface is smooth there instead of creased at every corner of
    the polygon."""

    def __init__(self, lines, verts, arcs=None, arc_of=None):
        self.lines = np.asarray(lines, dtype=np.float64)
        self.verts = np.asarray(verts, dtype=np.float64)
        if arcs is None:
            arcs = np.zeros((0, 3))
            arc_of = np.full(len(self.lines), -1, dtype=np.int64)
        self.arcs = np.asarray(arcs, dtype=np.float64).reshape(-1, 3)
        self.arc_of = np.asarray(arc_of, dtype=np.int64)

    def __len__(self):
        return len(self.lines)

    def h(self, j, sigma, beta):
        a, b, c = self.lines[j]
        return a * sigma + b * beta + c

    def shifted(self, ds, db):
        """The same profile moved by (ds, db). A tiny, "irregular" shift keeps
        its corners off the exact values (0, round numbers) that symmetric
        fields take on symmetric grids, where two pieces could otherwise
        disagree, by rounding, on which side of a grid edge a crease runs."""
        L = self.lines.copy()
        L[:, 2] -= L[:, 0] * ds + L[:, 1] * db
        A = self.arcs.copy()
        A[:, 0] += ds
        A[:, 1] += db
        return Profile(L, self.verts + np.array([ds, db]), A, self.arc_of)


def _chain(points, first, last):
    """Lines of a convex chain: an unbounded first ray, the segments between
    `points`, an unbounded last ray. first/last: (a, b, c) of the rays."""
    lines = [first]
    for p, q in zip(points[:-1], points[1:]):
        d = q - p
        n = np.array([-d[1], d[0]]) / math.hypot(d[0], d[1])
        lines.append((n[0], n[1], -float(n @ p)))
    lines.append(last)
    lines = np.array(lines)
    return lines


def _arc(cx, cy, r, a0, a1, steps):
    t = np.linspace(a0, a1, steps + 1)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], axis=1)


def _orient(lines, inside_pt):
    """Flip lines whose normal does not point to `inside_pt`."""
    s = lines[:, 0] * inside_pt[0] + lines[:, 1] * inside_pt[1] + lines[:, 2]
    lines[s < 0] *= -1.0
    return lines


def _corners(lines):
    v = []
    for j in range(len(lines) - 1):
        A = np.array([lines[j, :2], lines[j + 1, :2]])
        v.append(np.linalg.solve(A, -np.array([lines[j, 2], lines[j + 1, 2]])))
    return np.array(v)


def _drop_short(points, eps):
    keep = [points[0]]
    for q in points[1:]:
        if np.hypot(*(q - keep[-1])) > eps:
            keep.append(q)
    return np.array(keep)


def _assign_arcs(lines, verts, circles):
    """Which circle each chord of the polygon approximates: the circle on
    which both of its end corners lie (the two end rays are straight)."""
    arcs = []
    for c in circles:                      # identical circles are merged
        if not any(np.allclose(c, a, rtol=0, atol=1e-12 + 1e-9 * c[2]) for a in arcs):
            arcs.append(c)
    arcs = np.array(arcs, dtype=np.float64).reshape(-1, 3)
    arc_of = np.full(len(lines), -1, dtype=np.int64)
    for j in range(1, len(lines) - 1):
        p, q = verts[j - 1], verts[j]
        for k, (cx, cy, r) in enumerate(arcs):
            tol = 1e-6 * max(r, 1e-12)
            if (abs(math.hypot(p[0] - cx, p[1] - cy) - r) < tol
                    and abs(math.hypot(q[0] - cx, q[1] - cy) - r) < tol):
                arc_of[j] = k
                break
    return arcs, arc_of


def sheet_profile(tau, rho, step, min_steps=MIN_ARC_STEPS):
    rho = min(rho, tau)
    full = rho >= tau * (1.0 - 1e-6)
    steps = arc_steps(rho, step, min_steps)
    # boundary from the right face (sigma = tau) round to the left one
    right = _arc(tau - rho, rho, rho, 0.0, -0.5 * math.pi, steps)
    left = _arc(-(tau - rho), rho, rho, -0.5 * math.pi, -math.pi, steps)
    pts = np.concatenate([right, left[1:]] if full else [right, left])
    pts = _drop_short(pts, 1e-9 * max(tau, 1e-9))
    lines = _chain(pts, (-1.0, 0.0, tau), (1.0, 0.0, tau))
    lines = _orient(lines, (0.0, tau + 10.0))
    verts = _corners(lines)
    arcs, arc_of = _assign_arcs(lines, verts, [(tau - rho, rho, rho),
                                               (-(tau - rho), rho, rho)])
    return Profile(lines, verts, arcs, arc_of)


def solid_profile(rho, step, min_steps=MIN_ARC_STEPS):
    steps = arc_steps(rho, step, min_steps)
    pts = _arc(rho, rho, rho, math.pi, 1.5 * math.pi, steps)
    lines = _chain(pts, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    lines = _orient(lines, (rho + 10.0, rho + 10.0))
    verts = _corners(lines)
    arcs, arc_of = _assign_arcs(lines, verts, [(rho, rho, rho)])
    return Profile(lines, verts, arcs, arc_of)
