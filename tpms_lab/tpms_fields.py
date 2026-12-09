"""TPMS Lab - scalar fields (pure numpy, no Blender dependency).

Every function here returns its value AND its exact gradient, so the mesher
can move vertices onto the true surface with few, cheap Newton steps.
Coordinates are in cell units and centred on the object.

Two smooth functions describe a shape:
  sigma  the TPMS field (mid surface at 0), rescaled to about cell units
  beta   the clipping shape (> 0 inside, 0 on its boundary), in cell units
The solid is the set of points whose (sigma, beta) pair falls inside a 2D
"profile" (see tpms_profile): a band |sigma| < tau for a sheet, a quarter
plane for a solid, with rounded corners where it meets the cut.
"""
import math

import numpy as np

TWO_PI = 2.0 * math.pi


# ----------------------------------------------------------------------------
# Classic level-set approximations with gradients.
# x, y, z are already multiplied by 2*pi. Return f, fx, fy, fz.
# ----------------------------------------------------------------------------

def _trig(x, y, z):
    return np.sin(x), np.sin(y), np.sin(z), np.cos(x), np.cos(y), np.cos(z)


def _gyroid(x, y, z, grad=True):
    sx, sy, sz, cx, cy, cz = _trig(x, y, z)
    f = sx * cy + sy * cz + sz * cx
    if not grad:
        return f, None, None, None
    return f, cx * cy - sz * sx, cy * cz - sx * sy, cz * cx - sy * sz


def _schwarz_p(x, y, z, grad=True):
    if not grad:
        return np.cos(x) + np.cos(y) + np.cos(z), None, None, None
    sx, sy, sz, cx, cy, cz = _trig(x, y, z)
    return cx + cy + cz, -sx, -sy, -sz


def _schwarz_d(x, y, z, grad=True):
    sx, sy, sz, cx, cy, cz = _trig(x, y, z)
    f = sx * sy * sz + sx * cy * cz + cx * sy * cz + cx * cy * sz
    if not grad:
        return f, None, None, None
    fx = cx * sy * sz + cx * cy * cz - sx * sy * cz - sx * cy * sz
    fy = sx * cy * sz - sx * sy * cz + cx * cy * cz - cx * sy * sz
    fz = sx * sy * cz - sx * cy * sz - cx * sy * sz + cx * cy * cz
    return f, fx, fy, fz


def _neovius(x, y, z, grad=True):
    sx, sy, sz, cx, cy, cz = _trig(x, y, z)
    f = 3.0 * (cx + cy + cz) + 4.0 * cx * cy * cz
    if not grad:
        return f, None, None, None
    return (f, -3.0 * sx - 4.0 * sx * cy * cz, -3.0 * sy - 4.0 * cx * sy * cz,
            -3.0 * sz - 4.0 * cx * cy * sz)


def _iwp(x, y, z, grad=True):
    sx, sy, sz, cx, cy, cz = _trig(x, y, z)
    s2x, s2y, s2z = 2.0 * sx * cx, 2.0 * sy * cy, 2.0 * sz * cz
    c2x, c2y, c2z = cx * cx - sx * sx, cy * cy - sy * sy, cz * cz - sz * sz
    f = 2.0 * (cx * cy + cy * cz + cz * cx) - (c2x + c2y + c2z)
    if not grad:
        return f, None, None, None
    fx = -2.0 * sx * (cy + cz) + 2.0 * s2x
    fy = -2.0 * sy * (cx + cz) + 2.0 * s2y
    fz = -2.0 * sz * (cx + cy) + 2.0 * s2z
    return f, fx, fy, fz


def _fischer_koch_s(x, y, z, grad=True):
    sx, sy, sz, cx, cy, cz = _trig(x, y, z)
    s2x, s2y, s2z = 2.0 * sx * cx, 2.0 * sy * cy, 2.0 * sz * cz
    c2x, c2y, c2z = cx * cx - sx * sx, cy * cy - sy * sy, cz * cz - sz * sz
    f = c2x * sy * cz + c2y * sz * cx + c2z * sx * cy
    if not grad:
        return f, None, None, None
    fx = -2.0 * s2x * sy * cz - c2y * sz * sx + c2z * cx * cy
    fy = c2x * cy * cz - 2.0 * s2y * sz * cx - c2z * sx * sy
    fz = -c2x * sy * sz + c2y * cz * cx - 2.0 * s2z * sx * cy
    return f, fx, fy, fz


# id: (label, function, typical amplitude used to normalise to about +-1)
FIELDS = {
    "GYROID": ("Gyroid", _gyroid, 1.5),
    "SCHWARZ_P": ("Schwarz P", _schwarz_p, 3.0),
    "SCHWARZ_D": ("Schwarz D (Diamond)", _schwarz_d, 1.5),
    "NEOVIUS": ("Neovius", _neovius, 10.0),
    "IWP": ("Schoen I-WP", _iwp, 4.5),
    "FK_S": ("Fischer-Koch S", _fischer_koch_s, 1.5),
}


def field_items():
    return [(k, v[0], "") for k, v in FIELDS.items()]


# ----------------------------------------------------------------------------
# Genome: random sum of cosines with integer wave vectors (stays periodic)
# ----------------------------------------------------------------------------

def make_genome(seed, terms=4, max_freq=1):
    rng = np.random.default_rng(int(seed))
    g = []
    while len(g) < terms:
        h = rng.integers(-max_freq, max_freq + 1, size=3)
        if not h.any():
            continue
        amp = rng.uniform(0.3, 1.0) * rng.choice([-1.0, 1.0])
        phase = rng.uniform(0.0, TWO_PI)
        g.append((int(h[0]), int(h[1]), int(h[2]), float(amp), float(phase)))
    return g


def genome_field(x, y, z, genome, grad=True):
    """Value and gradient (with respect to x, y, z) of the genome."""
    n = math.sqrt(max(len(genome), 1))
    if not grad:
        out = np.zeros_like(x)
        for h, k, l, a, ph in genome:
            out += a * np.cos(h * x + k * y + l * z + ph)
        return out / n, None, None, None
    out = np.zeros_like(x)
    gx = np.zeros_like(x)
    gy = np.zeros_like(x)
    gz = np.zeros_like(x)
    for h, k, l, a, ph in genome:
        arg = h * x + k * y + l * z + ph
        out += a * np.cos(arg)
        s = a * np.sin(arg)
        if h:
            gx -= h * s
        if k:
            gy -= k * s
        if l:
            gz -= l * s
    return out / n, gx / n, gy / n, gz / n


DEFAULTS = dict(
    kind="GYROID", kind_b="SCHWARZ_D", mix=0.0,
    cells=(2, 2, 2), res=16, cell_size=1.0,
    mode="SHEET", thickness=0.35, level=0.0, invert=False,
    twist=0.0, taper=0.0, bend=0.0,
    warp=0.0, warp_freq=1.5, warp_seed=1,
    uniform=False, genome_amount=0.0, genome_seed=1, genome_terms=4, genome_freq=1,
    smooth=2, clip="BOX", edge=2.0,
)


def complete(p):
    q = dict(DEFAULTS)
    q.update(p)
    return q


def _smin(a, b, k):
    """Smooth minimum and the weight of a in its gradient."""
    m = np.minimum(a, b) - k * np.log1p(np.exp(-np.abs(a - b) / k))
    wa = 0.5 * (1.0 - np.tanh((a - b) / (2.0 * k)))     # = 1 / (1 + e^((a-b)/k))
    return m, wa


def edge_radius(p, g0=None):
    """Radius of the rounded cut edges, in cell units ("Edge rounding" is
    given in mesh steps; 1.7 matches the look of the earlier versions).
    It never exceeds a fraction of the object and of the field's own swing
    (about 1/g0 cells), or a low Detail would round the whole shape away."""
    q = complete(p)
    r = 1.7 * max(float(q["edge"]), 0.15) / max(4, int(q["res"]))
    r = min(r, 0.3 * min(max(1, int(c)) for c in q["cells"]) / 2.0)
    if g0 is not None:
        r = min(r, 1.0 / g0)
    return r


class Field:
    """The two smooth functions of one parameter set, with gradients."""

    def __init__(self, p):
        q = complete(p)
        self.p = q
        self.cells = tuple(max(1, int(c)) for c in q["cells"])
        self.ext = tuple(c / 2.0 for c in self.cells)
        self.res = max(4, int(q["res"]))
        self.fa = FIELDS[q["kind"]]
        self.fb = FIELDS[q["kind_b"]] if q["mix"] > 1e-9 else None
        self.genome = None
        if q["genome_amount"] > 1e-9:
            self.genome = make_genome(q["genome_seed"], q["genome_terms"],
                                      q["genome_freq"])
        rng = np.random.default_rng(int(q["warp_seed"]))
        self.warp_ph = rng.uniform(0, TWO_PI, size=(3, 3))
        self.sign = -1.0 if (q["mode"] == "SOLID" and q["invert"]) else 1.0
        self.uniform = bool(q["uniform"]) and q["mode"] == "SHEET"
        # typical gradient of the field: turns field units into cell units
        ex, ey, ez = self.ext
        pts = np.random.default_rng(7).uniform(-1, 1, size=(4000, 3))
        pts *= np.array([ex, ey, ez])
        _, g = self.field(pts[:, 0], pts[:, 1], pts[:, 2])
        self.g0 = max(float(np.median(np.sqrt((g * g).sum(axis=0)))), 1e-3)
        # rounding of the box / cylinder edges
        self.k_clip = min(0.6 * edge_radius(q), 0.12 * min(self.ext))

    # -- space deformation with Jacobian -------------------------------------
    def _deform(self, u, v, w, grad=True):
        """Deformed coordinates and the Jacobian J[i][j] = d out_i / d in_j
        (None stands for the identity, to skip work when nothing is set or
        when grad is False)."""
        if not grad:
            return self._deform_only(u, v, w) + (None,)
        p = self.p
        ex, _, ez = self.ext
        h = max(ez, 1e-6)
        one = np.ones_like(u)
        zero = np.zeros_like(u)
        J = None

        def mul(A, B):           # A @ B for 3x3 lists of arrays
            if A is None:
                return B
            return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]
                     for j in range(3)] for i in range(3)]

        if abs(p["taper"]) > 1e-9:
            s_raw = 1.0 + p["taper"] * (w / h)
            s = np.clip(s_raw, 0.15, None)
            ds = np.where(s_raw > 0.15, p["taper"] / h, 0.0)
            inv = 1.0 / s
            A = [[inv, zero, -u * inv * inv * ds],
                 [zero, inv, -v * inv * inv * ds],
                 [zero, zero, one]]
            u, v = u * inv, v * inv
            J = mul(A, J) if J is not None else A
        if abs(p["twist"]) > 1e-9:
            a = p["twist"] * (w / h)
            c, s_ = np.cos(a), np.sin(a)
            da = p["twist"] / h
            nu, nv = u * c - v * s_, u * s_ + v * c
            A = [[c, -s_, -nv * da],
                 [s_, c, nu * da],
                 [zero, zero, one]]
            u, v = nu, nv
            J = mul(A, J) if J is not None else A
        if abs(p["bend"]) > 1e-9:
            A = [[one, zero, 2.0 * p["bend"] * w / (h * h) * ex],
                 [zero, one, zero],
                 [zero, zero, one]]
            u = u + p["bend"] * (w / h) ** 2 * ex
            J = mul(A, J) if J is not None else A
        if p["warp"] > 1e-9:
            f = p["warp_freq"]
            ph = self.warp_ph
            k = p["warp"] / 3.0
            a00, a01, a02 = f * v + ph[0, 0], f * w + ph[0, 1], f * u + ph[0, 2]
            a10, a11, a12 = f * w + ph[1, 0], f * u + ph[1, 1], f * v + ph[1, 2]
            a20, a21, a22 = f * u + ph[2, 0], f * v + ph[2, 1], f * w + ph[2, 2]
            kf = k * f
            A = [[1.0 + kf * np.cos(a02), kf * np.cos(a00), kf * np.cos(a01)],
                 [kf * np.cos(a11), 1.0 + kf * np.cos(a12), kf * np.cos(a10)],
                 [kf * np.cos(a20), kf * np.cos(a21), 1.0 + kf * np.cos(a22)]]
            du = np.sin(a00) + np.sin(a01) + np.sin(a02)
            dv = np.sin(a10) + np.sin(a11) + np.sin(a12)
            dw = np.sin(a20) + np.sin(a21) + np.sin(a22)
            u, v, w = u + k * du, v + k * dv, w + k * dw
            J = mul(A, J) if J is not None else A
        return u, v, w, J

    def _deform_only(self, u, v, w):
        p = self.p
        ex, _, ez = self.ext
        h = max(ez, 1e-6)
        if abs(p["taper"]) > 1e-9:
            s = np.clip(1.0 + p["taper"] * (w / h), 0.15, None)
            u, v = u / s, v / s
        if abs(p["twist"]) > 1e-9:
            a = p["twist"] * (w / h)
            c, s_ = np.cos(a), np.sin(a)
            u, v = u * c - v * s_, u * s_ + v * c
        if abs(p["bend"]) > 1e-9:
            u = u + p["bend"] * (w / h) ** 2 * ex
        if p["warp"] > 1e-9:
            f = p["warp_freq"]
            ph = self.warp_ph
            k = p["warp"] / 3.0
            du = np.sin(f * v + ph[0, 0]) + np.sin(f * w + ph[0, 1]) + np.sin(f * u + ph[0, 2])
            dv = np.sin(f * w + ph[1, 0]) + np.sin(f * u + ph[1, 1]) + np.sin(f * v + ph[1, 2])
            dw = np.sin(f * u + ph[2, 0]) + np.sin(f * v + ph[2, 1]) + np.sin(f * w + ph[2, 2])
            u, v, w = u + k * du, v + k * dv, w + k * dw
        return u, v, w

    # -- the TPMS field --------------------------------------------------------
    def field(self, u, v, w, grad=True):
        """Field value (about -1..1) and its gradient (3, N) in cell units
        (None when grad is False)."""
        p = self.p
        ud, vd, wd, J = self._deform(u, v, w, grad)
        X, Y, Z = TWO_PI * ud, TWO_PI * vd, TWO_PI * wd
        _, fa, amp_a = self.fa
        if not grad:
            f = fa(X, Y, Z, False)[0] / amp_a
            if self.fb is not None:
                _, fb, amp_b = self.fb
                f = (1.0 - p["mix"]) * f + p["mix"] * fb(X, Y, Z, False)[0] / amp_b
            if self.genome is not None:
                a = p["genome_amount"]
                f = (1.0 - a) * f + a * genome_field(X, Y, Z, self.genome, False)[0]
            return f, None
        f, fx, fy, fz = fa(X, Y, Z)
        f, fx, fy, fz = f / amp_a, fx / amp_a, fy / amp_a, fz / amp_a
        if self.fb is not None:
            _, fb, amp_b = self.fb
            m = p["mix"]
            g, gx, gy, gz = fb(X, Y, Z)
            f = (1.0 - m) * f + m * g / amp_b
            fx = (1.0 - m) * fx + m * gx / amp_b
            fy = (1.0 - m) * fy + m * gy / amp_b
            fz = (1.0 - m) * fz + m * gz / amp_b
        if self.genome is not None:
            a = p["genome_amount"]
            g, gx, gy, gz = genome_field(X, Y, Z, self.genome)
            f = (1.0 - a) * f + a * g
            fx = (1.0 - a) * fx + a * gx
            fy = (1.0 - a) * fy + a * gy
            fz = (1.0 - a) * fz + a * gz
        fx, fy, fz = TWO_PI * fx, TWO_PI * fy, TWO_PI * fz
        if J is not None:     # gradient in the undeformed space: J^T grad
            fx, fy, fz = (J[0][0] * fx + J[1][0] * fy + J[2][0] * fz,
                          J[0][1] * fx + J[1][1] * fy + J[2][1] * fz,
                          J[0][2] * fx + J[1][2] * fy + J[2][2] * fz)
        return f, np.stack([fx, fy, fz])

    def sigma(self, u, v, w, grad=True):
        """Signed field in cell units: 0 on the mid surface (Level).

        With Uniform wall the field is divided by the length of its own
        gradient, so it measures the true distance from the mid surface and
        the wall keeps the same thickness where the space is stretched.
        The divisor is smoothed near the flat spots of the field (where the
        gradient vanishes), and its own gradient is taken into account
        through the change of the field gradient along the normal.
        """
        if not (grad or self.uniform):
            f, _ = self.field(u, v, w, False)
            return (f - self.p["level"]) * self.sign / self.g0, None
        f, g = self.field(u, v, w)
        s = (f - self.p["level"]) * self.sign
        g = g * self.sign
        if not self.uniform:
            return s / self.g0, g / self.g0
        gl = np.sqrt((g * g).sum(axis=0))
        c = 0.3 * self.g0
        d = np.sqrt(gl * gl + c * c)
        if not grad:
            return s / d, None
        # d(|grad s|)/dx = H n, with n the unit normal: from two gradients
        n = g / np.maximum(gl, 1e-12)
        e = 1e-4
        _, gp = self.field(u + e * n[0], v + e * n[1], w + e * n[2])
        _, gm = self.field(u - e * n[0], v - e * n[1], w - e * n[2])
        Hn = (gp - gm) * (self.sign / (2.0 * e))
        dd = (gl / d) * Hn
        return s / d, g / d - (s / (d * d)) * dd

    # -- the cut ---------------------------------------------------------------
    def beta(self, u, v, w):
        """> 0 inside the clipping shape, 0 on its boundary, with gradient."""
        nx, ny, nz = self.ext
        shape = self.p["clip"]
        k = self.k_clip
        if shape == "BOX":
            # rounded box: the edges and corners are smoothed like the faces
            ax, ay, az = nx - np.abs(u), ny - np.abs(v), nz - np.abs(w)
            m1, w1 = _smin(ax, ay, k)
            m, w2 = _smin(m1, az, k)
            g = np.stack([-np.sign(u) * w1 * w2,
                          -np.sign(v) * (1.0 - w1) * w2,
                          -np.sign(w) * (1.0 - w2)])
            return m, g
        mn = min(nx, ny, nz)
        a, b, c = u / nx, v / ny, w / nz
        if shape == "SPHERE":
            r = np.maximum(np.sqrt(a * a + b * b + c * c), 1e-9)
            g = -mn * np.stack([a / (nx * r), b / (ny * r), c / (nz * r)])
            return (1.0 - r) * mn, g
        # CYLINDER along Z, with rounded rims (smooth maximum)
        rr = np.maximum(np.sqrt(a * a + b * b), 1e-9)
        ac = np.abs(c)
        m, wr = _smin(-rr * mn, -ac * mn, k)       # -max(...)
        g = mn * np.stack([-wr * a / (nx * rr), -wr * b / (ny * rr),
                           -(1.0 - wr) * np.sign(c) / nz])
        return mn + m, g


def estimate_samples(p):
    q = complete(p)
    res = max(4, int(q["res"]))
    n = 1
    for c in q["cells"]:
        n *= (max(1, int(c)) * res + 8)
    return n


def auto_res(p, max_samples=150_000):
    """Reduce the detail until the grid fits the given sample budget."""
    q = complete(p)
    while q["res"] > 4 and estimate_samples(q) > max_samples:
        q["res"] -= 1
    return q["res"]
