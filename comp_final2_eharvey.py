"""
Binary black hole animation: inspiral, merger and ringdown.

Physics
-------
The orbit shrinks and circularizes through gravitational-wave emission,
following the Peters (1964) equations for da/dt and de/dt. Integrating them
gives the coalescence time T of the binary. The --merge / --no-merge switch
picks the initial separation so that:

    --merge      T = 1 Hubble time        (coalesces within a Hubble time)
    --no-merge   T = 10 Hubble times      (does not; see --nomerge-factor)

and the animation covers one Hubble time (default 14 Gyr).

Numerical methods (numpy-only)
----------------------------------
* Peters ODE        RK4 for e(a); remaining time by a cumulative trapezoid
                    rule accumulated from the end (keeps full precision).
* Kepler's equation vectorized Newton iteration.
* Interpolation     --interp linear | cubic | pchip | hermite
                    cubic = natural cubic spline (tridiagonal solve),
                    pchip = monotone cubic Hermite (Fritsch-Carlson),
                    hermite = cubic Hermite using the integrator's own
                    derivatives (dense output) when available.
* Numerical gravity --method nbody
                    Direct-summation Newtonian gravity for the two bodies
                    plus the 2.5PN radiation-reaction force (Kidder 1995),
                    integrated with --integrator euler | leapfrog | rk4 |
                    rk45 (adaptive Dormand-Prince, controlled by --tol).
                      merging:  the orbit-averaged inspiral hands over to
                                the N-body integrator at --handoff (units
                                of GM/c^2) and the plunge is integrated.
                      --no-merge: the whole orbit is integrated, with the
                                radiation reaction boosted so that one
                                Hubble time passes during the animation.
* --benchmark       prints accuracy tables for the integrators and the
                    interpolation methods, then exits.

What is schematic
-----------------
* Time is compressed (logarithmically while merging) so you can watch both
  14 Gyr of slow shrinking and the last milliseconds. The readout on screen
  shows the true values.
* Orbital phase advances at a visual "chirp" rate; the camera zooms as the
  orbit shrinks (see --zoom).
* The ringdown is artistic, not numerical relativity. The 2.5PN force has
  no ISCO, so the N-body plunge is stopped at 3 GM/c^2 and handed to the
  merger scene.

Examples:
    python binary_black_hole.py                          # merging system
    python binary_black_hole.py --no-merge               # stays apart
    python binary_black_hole.py --method nbody           # integrated plunge
    python binary_black_hole.py --no-merge --method nbody --integrator euler
    python binary_black_hole.py --benchmark
    python binary_black_hole.py --save merger.gif
"""

import argparse
import sys
from types import SimpleNamespace

import numpy as np

# ----------------------------- Constants (SI) --------------------------
G = 6.67430e-11
C = 2.99792458e8
MSUN = 1.98847e30
AU = 1.495978707e11
YEAR = 3.15576e7
GYR = 1e9 * YEAR

PLUNGE_SECONDS = 1.2      # animation seconds for the analytic plunge
RINGDOWN_SECONDS = 4.0    # animation seconds for the post-merger scene
RING_LIFETIME = 1.4       # animation seconds a gravitational-wave ring lives
RING_POOL = 48            # max rings drawn at once
TRAIL_SUB = 6             # sub-samples per frame, for smooth trails
CONTACT_RG = 3.0          # N-body plunge stops at this separation (GM/c^2)


# ----------------------------- CLI ------------------------------------
def positive_float(text):
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0 (got {text})")
    return value


def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0 (got {text})")
    return value


def eccentricity(text):
    value = float(text)
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError(f"must be in [0, 1) (got {text})")
    return value


def unit_interval(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"must be in [0, 1] (got {text})")
    return value


def greater_than_one(text):
    value = float(text)
    if value <= 1:
        raise argparse.ArgumentTypeError(f"must be > 1 (got {text})")
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Animate a binary black hole inspiral and (optionally) "
                    "merger.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    phys = p.add_argument_group("physical parameters")
    phys.add_argument("--m1", type=positive_float, default=30.0,
                      help="mass of black hole 1 (solar masses)")
    phys.add_argument("--m2", type=positive_float, default=20.0,
                      help="mass of black hole 2 (solar masses)")
    phys.add_argument("-e", "--ecc", type=eccentricity, default=0.3,
                      help="initial orbital eccentricity")
    phys.add_argument("--merge", action=argparse.BooleanOptionalAction,
                      default=True,
                      help="--merge: pick the initial separation so the pair "
                           "coalesces within a Hubble time; --no-merge: pick "
                           "it so it does not")
    phys.add_argument("--hubble-time", type=positive_float, default=14.0,
                      metavar="GYR", help="Hubble time (Gyr)")
    phys.add_argument("--nomerge-factor", type=greater_than_one, default=10.0,
                      metavar="X",
                      help="with --no-merge, coalescence time = X Hubble times")
    phys.add_argument("-a", "--a0", type=positive_float, default=None,
                      metavar="AU",
                      help="initial semi-major axis in AU; overrides the "
                           "separation chosen by --merge/--no-merge (the "
                           "physics then decides whether it merges)")
    phys.add_argument("--tilt", type=float, default=25.0,
                      help="rotation of the orbit in the plane (degrees)")

    num = p.add_argument_group("numerical methods")
    num.add_argument("--method", choices=["analytic", "nbody"],
                     default="analytic",
                     help="analytic: Peters equations + Kepler's equation; "
                          "nbody: direct numerical integration of the "
                          "two-body equations of motion (plunge when "
                          "merging, whole orbit with --no-merge)")
    num.add_argument("--integrator",
                     choices=["euler", "leapfrog", "rk4", "rk45"],
                     default="rk45", help="N-body time integrator")
    num.add_argument("--steps-per-orbit", type=positive_int, default=200,
                     metavar="N",
                     help="fixed-step integrators: steps per local orbital "
                          "period")
    num.add_argument("--tol", type=positive_float, default=1e-9,
                     help="rk45 relative error tolerance")
    num.add_argument("--interp",
                     choices=["linear", "cubic", "pchip", "hermite"],
                     default="pchip",
                     help="interpolation for table lookups, sub-frame trail "
                          "positions and integrator dense output")
    num.add_argument("--handoff", type=positive_float, default=15.0,
                     metavar="RG",
                     help="with --method nbody and a merger, the separation "
                          "(in GM/c^2) where direct integration takes over "
                          "from the orbit-averaged inspiral")
    num.add_argument("--benchmark", action="store_true",
                     help="print integrator and interpolation accuracy "
                          "tables, then exit")

    anim = p.add_argument_group("animation")
    anim.add_argument("-P", "--period", type=positive_float, default=6.0,
                      help="visual orbital period at the start (animation s)")
    anim.add_argument("--duration", type=positive_float, default=20.0,
                      help="animation seconds covering the Hubble time "
                           "(before the plunge and ringdown)")
    anim.add_argument("--zoom", type=unit_interval, default=0.9,
                      help="camera zoom as the orbit shrinks: 0 = fixed "
                           "camera, 1 = camera tracks the orbit exactly")
    anim.add_argument("--fps", type=positive_int, default=30,
                      help="frames per second")
    anim.add_argument("--trail", type=int, default=120,
                      help="trail length in frames (0 disables trails)")
    anim.add_argument("--size", type=positive_float, default=7.0,
                      help="figure size in inches (square)")
    anim.add_argument("--stars", type=int, default=150,
                      help="number of background stars")
    anim.add_argument("--seed", type=int, default=42,
                      help="random seed for the background starfield")
    anim.add_argument("--title", default="Binary Black Hole System",
                      help="figure title")

    out = p.add_argument_group("output")
    out.add_argument("--save", nargs="?", const="binary_black_hole.gif",
                     metavar="FILE",
                     help="save to FILE (.gif, or .mp4 with ffmpeg) instead "
                          "of opening a window")
    out.add_argument("--dpi", type=positive_int, default=100,
                     help="resolution when saving")
    out.add_argument("--show", action="store_true",
                     help="also open a window when using --save")

    return p.parse_args(argv)


# ----------------------------- Interpolation --------------------------
def _columns(y):
    y = np.asarray(y, dtype=float)
    return y.reshape(len(y), -1), y.shape


def spline_eval(xq, x, yc):
    """Natural cubic spline through (x, yc); yc has shape (n, m)."""
    n = len(x)
    h = np.diff(x)
    M = np.zeros_like(yc)                       # second derivatives
    if n > 2:
        rhs = 6 * ((yc[2:] - yc[1:-1]) / h[1:, None]
                   - (yc[1:-1] - yc[:-2]) / h[:-1, None])
        sub, diag, sup = h[:-1], 2 * (h[:-1] + h[1:]), h[1:]
        m = n - 2
        c = np.zeros(m)
        d = np.zeros_like(rhs)
        c[0] = sup[0] / diag[0]
        d[0] = rhs[0] / diag[0]
        for j in range(1, m):                   # Thomas algorithm, forward
            den = diag[j] - sub[j] * c[j - 1]
            c[j] = sup[j] / den
            d[j] = (rhs[j] - sub[j] * d[j - 1]) / den
        sol = np.zeros_like(rhs)
        sol[-1] = d[-1]
        for j in range(m - 2, -1, -1):          # back substitution
            sol[j] = d[j] - c[j] * sol[j + 1]
        M[1:-1] = sol
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, n - 2)
    hi = h[i][:, None]
    t = (xq - x[i])[:, None]
    b = (yc[i + 1] - yc[i]) / hi - hi * (2 * M[i] + M[i + 1]) / 6
    return (yc[i] + b * t + 0.5 * M[i] * t**2
            + (M[i + 1] - M[i]) / (6 * hi) * t**3)


def _pchip_end(h0, h1, d0, d1):
    d = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if np.sign(d) != np.sign(d0):
        return 0.0
    if np.sign(d0) != np.sign(d1) and abs(d) > 3 * abs(d0):
        return 3 * d0
    return d


def pchip_slopes(x, y):
    """Fritsch-Carlson monotone derivative estimates for 1-D data."""
    h = np.diff(x)
    delta = np.diff(y) / h
    d = np.zeros(len(x))
    if len(x) == 2:
        d[:] = delta[0]
        return d
    w1 = 2 * h[1:] + h[:-1]
    w2 = h[1:] + 2 * h[:-1]
    with np.errstate(all="ignore"):
        hm = (w1 + w2) / (w1 / delta[:-1] + w2 / delta[1:])
    d[1:-1] = np.where(delta[:-1] * delta[1:] > 0, hm, 0.0)
    d[0] = _pchip_end(h[0], h[1], delta[0], delta[1])
    d[-1] = _pchip_end(h[-1], h[-2], delta[-1], delta[-2])
    return d


def hermite_eval(xq, x, y, d):
    """Cubic Hermite interpolation given values y and slopes d (both (n, m))."""
    i = np.clip(np.searchsorted(x, xq, side="right") - 1, 0, len(x) - 2)
    h = (x[i + 1] - x[i])[:, None]
    t = ((xq - x[i])[:, None]) / h
    t2, t3 = t * t, t * t * t
    return ((2 * t3 - 3 * t2 + 1) * y[i] + (t3 - 2 * t2 + t) * h * d[i]
            + (-2 * t3 + 3 * t2) * y[i + 1] + (t3 - t2) * h * d[i + 1])


def interpolate(xq, x, y, kind="pchip", deriv=None):
    """Interpolate y(x) at xq (x strictly increasing; y may be 2-D).

    kind: linear | cubic (natural spline) | pchip (monotone) | hermite.
    'hermite' uses `deriv` (dy/dx at the nodes) if given, otherwise finite
    differences; the other kinds ignore `deriv`.
    """
    x = np.asarray(x, dtype=float)
    xq = np.clip(np.atleast_1d(np.asarray(xq, dtype=float)), x[0], x[-1])
    yc, shape = _columns(y)
    if kind == "linear":
        out = np.column_stack([np.interp(xq, x, yc[:, j])
                               for j in range(yc.shape[1])])
    elif kind == "cubic":
        out = spline_eval(xq, x, yc)
    elif kind == "pchip":
        d = np.column_stack([pchip_slopes(x, yc[:, j])
                             for j in range(yc.shape[1])])
        out = hermite_eval(xq, x, yc, d)
    elif kind == "hermite":
        d = (np.gradient(yc, x, axis=0) if deriv is None
             else _columns(deriv)[0])
        out = hermite_eval(xq, x, yc, d)
    else:
        raise ValueError(f"unknown interpolation kind {kind!r}")
    return out.reshape((len(xq),) + shape[1:])


# ----------------------------- Peters inspiral ------------------------
def peters_F(e):
    return 1 + (73 / 24) * e**2 + (37 / 96) * e**4


def de_ds(e):
    """de/ds with s = ln(a0/a); s grows as the orbit shrinks (Peters 1964)."""
    return (-(19 / 12) * e * (1 - e**2) * (1 + (121 / 304) * e**2)
            / peters_F(e))


def inspiral_table(a0, e0, m1, m2, a_stop, n=4000):
    """Integrate the Peters equations from a0 down to a_stop (metres, kg).

    Returns arrays (s, a, e, tau) where tau is the time remaining until
    coalescence in seconds. tau is accumulated from the END of the inspiral
    so it keeps full relative precision even when it is 20 orders of
    magnitude smaller than the total.
    """
    beta = G**3 * m1 * m2 * (m1 + m2) / C**5
    s = np.linspace(0.0, np.log(a0 / a_stop), n + 1)
    h = s[1] - s[0]

    e = np.empty(n + 1)
    e[0] = e0
    for i in range(n):                     # RK4 for the autonomous e(s) ODE
        k1 = de_ds(e[i])
        k2 = de_ds(e[i] + 0.5 * h * k1)
        k3 = de_ds(e[i] + 0.5 * h * k2)
        k4 = de_ds(e[i] + h * k3)
        e[i + 1] = e[i] + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    e = np.clip(e, 0.0, None)

    a = a0 * np.exp(-s)
    f = a**4 * (1 - e**2) ** 3.5 / (12.8 * beta * peters_F(e))   # |dtau/ds|

    tau_tail = a_stop**4 / (51.2 * beta)   # circular-orbit time left at a_stop
    seg = 0.5 * (f[1:] + f[:-1]) * h
    tau = np.empty(n + 1)
    tau[-1] = tau_tail
    tau[:-1] = tau_tail + np.cumsum(seg[::-1])[::-1]
    return s, a, e, tau


def solve_a0(target_T, e0, m1, m2, a_stop, iters=6):
    """Find the initial semi-major axis whose coalescence time is target_T."""
    beta = G**3 * m1 * m2 * (m1 + m2) / C**5
    a0 = (target_T * 51.2 * beta) ** 0.25          # circular-orbit guess
    for _ in range(iters):
        T = inspiral_table(a0, e0, m1, m2, a_stop)[3][0]
        a0 *= (target_T / T) ** 0.25               # T scales as a0^4
    return a0


# ----------------------------- Kepler geometry ------------------------
def kepler_E(M, e):
    """Vectorised Newton solve of M = E - e sin E."""
    M = np.mod(M, 2 * np.pi)
    E = np.where(e < 0.8, M, np.pi)
    for _ in range(60):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def relative_orbit(M, a, e, tilt):
    """Position of body 2 relative to body 1 (focus at the origin)."""
    E = kepler_E(M, e)
    x = a * (np.cos(E) - e)
    y = a * np.sqrt(1 - e**2) * np.sin(E)
    c, s = np.cos(tilt), np.sin(tilt)
    return np.column_stack([c * x - s * y, s * x + c * y])


def kepler_dense(M, a, e, tilt, kind, log_a=False):
    """Relative positions at TRAIL_SUB x the frame rate, from per-frame
    mean anomaly M, semi-major axis a and eccentricity e (interpolated)."""
    n = len(M)
    frame = np.arange(n, dtype=float)
    dense = np.linspace(0, n - 1, (n - 1) * TRAIL_SUB + 1)
    Md = interpolate(dense, frame, M, kind)
    if log_a:
        ad = np.exp(interpolate(dense, frame, np.log(a), kind))
    else:
        ad = np.maximum(interpolate(dense, frame, a, kind), 0.0)
    ed = np.clip(interpolate(dense, frame, e, kind), 0.0, 0.999999)
    return relative_orbit(Md, ad, ed, tilt)


# ----------------------------- Numerical gravity ----------------------
# Units for everything below: G = c = (total mass) = 1, so lengths are in
# GM/c^2 and times in GM/c^3.
def newtonian_acc(pos, mass):
    """Direct-summation Newtonian gravity (G = 1) for N bodies.

    pos: (N, 2) positions, mass: (N,) masses. Returns (N, 2) accelerations.
    """
    d = pos[None, :, :] - pos[:, None, :]          # d[i, j] = r_j - r_i
    r2 = (d**2).sum(-1)
    np.fill_diagonal(r2, np.inf)                   # no self-force
    return (mass[None, :, None] * d / (r2**1.5)[..., None]).sum(axis=1)


def radiation_reaction(pos, vel, mass):
    """2.5PN radiation-reaction acceleration of the relative orbit.

    Harmonic-gauge expression from Kidder (1995); its orbit average gives
    the Peters da/dt and de/dt.
    """
    M = mass.sum()
    eta = mass[0] * mass[1] / M**2
    r_vec = pos[1] - pos[0]
    v_vec = vel[1] - vel[0]
    r = float(np.hypot(*r_vec))
    n = r_vec / r
    v2 = float(v_vec @ v_vec)
    rdot = float(n @ v_vec)
    return (8 / 5) * eta * M**2 / r**3 * (
        rdot * n * (3 * v2 + (17 / 3) * M / r) - v_vec * (v2 + 3 * M / r))


def make_rhs(mass, kappa):
    """Right-hand side dy/dt for y = [pos1, pos2, vel1, vel2] (8 numbers).

    kappa scales the radiation-reaction force (0 = pure Newtonian gravity).
    The returned function counts its calls in rhs.count[0]; rhs.plain is the
    same function without the counter.
    """
    mass = np.asarray(mass, dtype=float)
    msum = mass.sum()
    counter = [0]

    def plain(y):
        pos = y[:4].reshape(2, 2)
        vel = y[4:].reshape(2, 2)
        acc = newtonian_acc(pos, mass)
        if kappa:
            a_rr = kappa * radiation_reaction(pos, vel, mass)
            acc[0] -= (mass[1] / msum) * a_rr      # relative accel = a2 - a1
            acc[1] += (mass[0] / msum) * a_rr
        return np.concatenate([vel.ravel(), acc.ravel()])

    def rhs(y):
        counter[0] += 1
        return plain(y)

    rhs.plain = plain
    rhs.count = counter
    return rhs


def two_body_state(r_vec, v_vec, m1f, m2f):
    """State vector in the centre-of-mass frame from relative r and v."""
    r_vec, v_vec = np.asarray(r_vec, float), np.asarray(v_vec, float)
    return np.concatenate([-m2f * r_vec, m1f * r_vec,
                           -m2f * v_vec, m1f * v_vec])


# ---- time steppers ----
def step_euler(rhs, y, dt):
    return y + dt * rhs(y)


def step_leapfrog(rhs, y, dt):
    """Kick-drift-kick. The velocity-dependent radiation-reaction force is
    evaluated with the half-step velocity, which costs some accuracy."""
    pos, vel = y[:4], y[4:]
    vh = vel + 0.5 * dt * rhs(y)[4:]
    pos = pos + dt * vh
    vel = vh + 0.5 * dt * rhs(np.concatenate([pos, vh]))[4:]
    return np.concatenate([pos, vel])


def step_rk4(rhs, y, dt):
    k1 = rhs(y)
    k2 = rhs(y + 0.5 * dt * k1)
    k3 = rhs(y + 0.5 * dt * k2)
    k4 = rhs(y + dt * k3)
    return y + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


STEPPERS = {"euler": step_euler, "leapfrog": step_leapfrog, "rk4": step_rk4}

# Dormand-Prince 5(4) tableau
_DP_A = [
    [],
    [1 / 5],
    [3 / 40, 9 / 40],
    [44 / 45, -56 / 15, 32 / 9],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
    [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
]
_DP_B5 = _DP_A[6] + [0]
_DP_B4 = [5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200,
          187 / 2100, 1 / 40]


def rk45_step(rhs, y, h, k1):
    """One Dormand-Prince step. Returns (5th-order y, 4th-order y, f(y5))."""
    k = [k1]
    for row in _DP_A[1:]:
        k.append(rhs(y + h * sum(a * kj for a, kj in zip(row, k))))
    y5 = y + h * sum(b * kj for b, kj in zip(_DP_B5, k))
    y4 = y + h * sum(b * kj for b, kj in zip(_DP_B4, k))
    return y5, y4, k[6]                      # k[6] = f(y5): FSAL


def integrate(rhs, y0, method, t_max, r_stop=None, steps_per_orbit=200,
              tol=1e-9, max_steps=500000):
    """Integrate until t_max or until the separation drops to r_stop.

    Fixed-step methods use dt = (local orbital period) / steps_per_orbit,
    which shrinks automatically at periapsis and during the plunge. rk45
    chooses its own step from the error estimate (tolerance tol), capped at
    1/20 of the local orbital period so dense output stays accurate.

    Returns (t, Y, info) with Y of shape (n, 8).
    """
    def sep(y):
        return float(np.hypot(y[2] - y[0], y[3] - y[1]))

    y = np.array(y0, dtype=float)
    t = 0.0
    ts, Ys = [0.0], [y.copy()]
    reached = False
    r0 = sep(y)
    if method == "rk45":
        v0 = float(np.hypot(y[6] - y[4], y[7] - y[5]))
        atol = tol * np.array([r0] * 4 + [v0] * 4)
        h = 2 * np.pi * r0**1.5 / 100
        k1 = rhs(y)
    for _ in range(max_steps):
        r = sep(y)
        if r_stop is not None and r <= r_stop:
            reached = True
            break
        if t >= t_max:
            break
        period = 2 * np.pi * r**1.5
        if method == "rk45":
            h = min(h, period / 20, t_max - t)
            y5, y4, k7 = rk45_step(rhs, y, h, k1)
            sc = atol + tol * np.maximum(np.abs(y), np.abs(y5))
            err = max(float(np.max(np.abs(y5 - y4) / sc)), 1e-10)
            if err <= 1.0:
                t += h
                y, k1 = y5, k7
                ts.append(t)
                Ys.append(y.copy())
            h *= min(5.0, max(0.2, 0.9 * err**-0.2))
        else:
            dt = min(period / steps_per_orbit, t_max - t)
            y = STEPPERS[method](rhs, y, dt)
            t += dt
            ts.append(t)
            Ys.append(y.copy())
        if not np.all(np.isfinite(y)):
            ts.pop()
            Ys.pop()
            break
    return np.array(ts), np.array(Ys), {"reached": reached}


def osculating_elements(Y):
    """Semi-major axis and eccentricity of the relative orbit (GM = 1)."""
    rel = Y[:, 2:4] - Y[:, 0:2]
    vel = Y[:, 6:8] - Y[:, 4:6]
    r = np.hypot(rel[:, 0], rel[:, 1])
    v2 = (vel**2).sum(1)
    inv_a = 2 / r - v2
    a = np.where(inv_a > 0, 1 / np.where(inv_a > 0, inv_a, 1.0), r)
    evec = (v2 - 1 / r)[:, None] * rel - (rel * vel).sum(1)[:, None] * vel
    return r, a, np.hypot(evec[:, 0], evec[:, 1])


# ----------------------------- Timeline chunks ------------------------
def _analytic_main(c):
    if c.merges:
        tau_k = c.T * (c.tau_tab[-1] / c.T) ** c.u    # log-spaced to merger
        elapsed_k = c.T - tau_k
    else:
        elapsed_k = c.u * c.t_hub
        tau_k = c.T - elapsed_k
    s_k = interpolate(-np.log(tau_k), -np.log(c.tau_tab), c.s_tab, c.kind)
    a_k = c.a0 * np.exp(-s_k)
    e_k = np.clip(interpolate(s_k, c.s_tab, c.e_tab, c.kind), 0.0, None)

    # Visual chirp: omega_vis = omega0 * (a0/a)^p, reaching omega_end at a_stop
    p = np.log(c.omega_end / c.omega0) / np.log(c.a0 / c.a_stop)
    omega_k = c.omega0 * (c.a0 / a_k) ** p
    M_k = 2 * np.pi * (np.cumsum(omega_k) - omega_k[0]) / c.fps

    rel_d = kepler_dense(M_k, a_k / AU, e_k, c.tilt, c.kind, log_a=True)
    ap0 = c.a0 * (1 + c.args.ecc)
    L_k = 1.15 * ap0 * (a_k * (1 + e_k) / ap0) ** c.args.zoom / AU
    prog = np.log(c.a0 / a_k) / np.log(c.a0 / c.a_stop)
    return dict(d1=-c.m2f * rel_d, d2=c.m1f * rel_d, sep=a_k, ecc=e_k,
                tau=tau_k, elapsed=elapsed_k, L=L_k,
                phase=np.zeros(len(M_k), int), phi=M_k,
                amp=0.06 + 0.5 * prog**2)


def _nbody_main(c):
    """No-merge case: integrate the whole orbit with boosted radiation
    reaction so that one Hubble time elapses during the animation."""
    args = c.args
    a0n = c.a0 / c.rg
    e0 = args.ecc
    t_end = (args.duration / args.period) * 2 * np.pi * a0n**1.5
    kappa = c.t_hub / (t_end * c.rg / C)
    rp = a0n * (1 - e0)
    vp = np.sqrt((1 + e0) / rp)
    cs, sn = np.cos(c.tilt), np.sin(c.tilt)
    y0 = two_body_state([rp * cs, rp * sn], [-vp * sn, vp * cs],
                        c.m1f, c.m2f)

    rhs = make_rhs([c.m1f, c.m2f], kappa)
    ts, Ys, _ = integrate(rhs, y0, args.integrator, t_end, None,
                          args.steps_per_orbit, args.tol)
    n_evals = rhs.count[0]
    F = np.array([rhs.plain(y) for y in Ys])

    n = c.n_main
    t_dense = np.linspace(0, t_end, (n - 1) * TRAIL_SUB + 1)
    Yd = interpolate(t_dense, ts, Ys, c.kind, deriv=F)
    Yf = Yd[::TRAIL_SUB]

    r, a_osc, e_osc = osculating_elements(Yf)
    rel = Yf[:, 2:4] - Yf[:, 0:2]
    phi = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0])) - c.tilt
    a_k = a_osc * c.rg
    elapsed_k = c.u * c.t_hub
    ap0 = c.a0 * (1 + e0)
    L_k = 1.15 * ap0 * (a_k * (1 + e_osc) / ap0) ** args.zoom / AU
    prog = np.clip(np.log(c.a0 / a_k) / np.log(c.a0 / c.a_stop), 0, 1)

    s_end = interpolate(-np.log([c.T - c.t_hub]), -np.log(c.tau_tab),
                        c.s_tab, c.kind)[0]
    c.info.append(
        f"N-body ({args.integrator}): {len(ts) - 1} steps, {n_evals} force "
        f"evaluations; radiation reaction boosted x{kappa:.3g} so one "
        f"Hubble time passes in the animation")
    c.info.append(
        f"  osculating a shrinks by {1 - a_osc[-1] / a_osc[0]:.2%} "
        f"(Peters table predicts {1 - np.exp(-s_end):.2%})")
    scale = c.rg / AU
    return dict(d1=Yd[:, 0:2] * scale, d2=Yd[:, 2:4] * scale, sep=r * c.rg,
                ecc=e_osc, tau=c.T - elapsed_k, elapsed=elapsed_k, L=L_k,
                phase=np.zeros(n, int), phi=phi, amp=0.06 + 0.5 * prog**2)


def _analytic_plunge(c, prev):
    n_p = max(2, int(round(PLUNGE_SECONDS * c.fps)))
    uj = np.arange(1, n_p + 1) / n_p
    r_j = c.a_stop * (1 - uj) ** 1.5
    omega_j = c.omega_end * (1 + 1.3 * uj**2)
    M_j = prev["phi"][-1] + 2 * np.pi * np.cumsum(omega_j) / c.fps
    # interpolate including the last inspiral frame for continuity
    Mp = np.concatenate([[prev["phi"][-1]], M_j])
    ap = np.concatenate([[prev["sep"][-1]], r_j]) / AU
    ep = np.concatenate([[prev["ecc"][-1]], np.zeros(n_p)])
    rel_d = kepler_dense(Mp, ap, ep, c.tilt, c.kind)[1:]
    tau_j = c.tau_tab[-1] * (1 - uj)
    return dict(d1=-c.m2f * rel_d, d2=c.m1f * rel_d, sep=r_j,
                ecc=np.zeros(n_p), tau=tau_j, elapsed=c.T - tau_j,
                L=np.full(n_p, prev["L"][-1]), phase=np.ones(n_p, int),
                phi=M_j, amp=np.full(n_p, 0.6))


def _nbody_plunge(c, prev):
    """Directly integrate the plunge: Newtonian gravity + 2.5PN reaction."""
    args = c.args
    h0 = c.a_stop / c.rg
    phi0 = prev["phi"][-1] + c.tilt
    cs, sn = np.cos(phi0), np.sin(phi0)
    v0 = np.sqrt(1 / h0)                       # circular-orbit speed
    y0 = two_body_state([h0 * cs, h0 * sn], [-v0 * sn, v0 * cs],
                        c.m1f, c.m2f)
    eta = c.m1f * c.m2f
    t_peters = (5 / 256) * h0**4 / eta         # coalescence time from h0

    rhs = make_rhs([c.m1f, c.m2f], 1.0)
    ts, Ys, st = integrate(rhs, y0, args.integrator, 4 * t_peters,
                           CONTACT_RG, args.steps_per_orbit, args.tol)
    n_evals = rhs.count[0]
    F = np.array([rhs.plain(y) for y in Ys])
    if len(ts) < 3:
        raise SystemExit("error: the N-body integration failed immediately; "
                         "try --integrator rk45 or more --steps-per-orbit.")

    rel = Ys[:, 2:4] - Ys[:, 0:2]
    r = np.hypot(rel[:, 0], rel[:, 1])
    phi = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
    phi = np.maximum.accumulate(phi) + 1e-13 * np.arange(len(phi))

    # Phase-locked frame sampling: the visual angular speed follows a chirp
    # law, and we look up the integrator's solution at the matching phase.
    q = (np.log(2.3) / np.log(h0 / r[-1])) if h0 > 1.01 * r[-1] else 0.0
    phi_f = phi[-1]
    ph, phis = phi[0], []
    while ph < phi_f and len(phis) < 400000:
        r_here = np.interp(ph, phi, r)
        ph += 2 * np.pi * c.omega_end * (h0 / r_here) ** q / (c.fps * TRAIL_SUB)
        phis.append(min(ph, phi_f))
    n_p = max(2, -(-len(phis) // TRAIL_SUB))
    phis = np.array(phis + [phi_f] * (n_p * TRAIL_SUB - len(phis)))
    t_d = np.interp(phis, phi, ts)
    Yd = interpolate(t_d, ts, Ys, c.kind, deriv=F)

    sel = slice(TRAIL_SUB - 1, None, TRAIL_SUB)       # frame-rate samples
    r_f, _, e_f = osculating_elements(Yd[sel])
    tau_f = (ts[-1] - t_d[sel]) * c.rg / C
    scale = c.rg / AU
    c.info.append(
        f"N-body plunge ({args.integrator}): {len(ts) - 1} steps, {n_evals} "
        f"force evaluations, {h0:g} -> {r[-1]:.2f} GM/c^2 in "
        f"{(phi[-1] - phi[0]) / (2 * np.pi):.1f} orbits "
        f"({ts[-1] * c.rg / C * 1e3:.0f} ms of real time)")
    if not st["reached"]:
        c.info.append("  warning: the integrator did not reach contact "
                      "(numerical error); the merger is forced")
    return dict(d1=Yd[:, 0:2] * scale, d2=Yd[:, 2:4] * scale, sep=r_f * c.rg,
                ecc=np.clip(e_f, 0, 1), tau=tau_f, elapsed=c.T - tau_f,
                L=np.full(n_p, prev["L"][-1]), phase=np.ones(n_p, int),
                phi=phis[sel] - c.tilt, amp=np.full(n_p, 0.6))


def _ringdown(c, prev):
    n_r = max(2, int(round(RINGDOWN_SECONDS * c.fps)))
    zeros = np.zeros((n_r * TRAIL_SUB, 2))
    return dict(d1=zeros, d2=zeros.copy(), sep=np.zeros(n_r),
                ecc=np.zeros(n_r), tau=np.zeros(n_r),
                elapsed=np.full(n_r, c.T), L=np.full(n_r, prev["L"][-1]),
                phase=np.full(n_r, 2), phi=np.full(n_r, prev["phi"][-1]),
                amp=np.zeros(n_r))


# ----------------------------- Timeline -------------------------------
def build_timeline(args):
    """Precompute everything for every frame."""
    fps = args.fps
    m1, m2 = args.m1 * MSUN, args.m2 * MSUN
    mtot = m1 + m2
    rg = G * mtot / C**2                     # gravitational radius GM/c^2
    t_hub = args.hubble_time * GYR
    nbody = args.method == "nbody"
    if nbody and args.handoff < 5:
        raise SystemExit("error: --handoff must be at least 5 (GM/c^2).")
    handoff = args.handoff * rg

    # ---- initial separation, and whether the pair merges ----------------
    if args.a0 is None:
        merges = args.merge
        a_stop = handoff if (nbody and merges) else 10 * rg
        target = t_hub if merges else args.nomerge_factor * t_hub
        a0 = solve_a0(target, args.ecc, m1, m2, a_stop)
    else:
        a0 = args.a0 * AU
        if a0 <= 15 * rg:
            raise SystemExit("error: initial separation is too close to "
                             "merger for these masses; use a larger --a0.")
        T_probe = inspiral_table(a0, args.ecc, m1, m2, 10 * rg)[3][0]
        merges = bool(T_probe <= t_hub)
        a_stop = handoff if (nbody and merges) else 10 * rg
    if a0 <= 1.5 * a_stop:
        raise SystemExit("error: initial separation is too close to the "
                         "hand-off radius; use a larger --a0 or a smaller "
                         "--handoff.")

    s_tab, a_tab, e_tab, tau_tab = inspiral_table(a0, args.ecc, m1, m2,
                                                  a_stop)
    n_main = max(2, int(round(args.duration * fps)))
    omega0 = 1.0 / args.period
    ctx = SimpleNamespace(
        args=args, fps=fps, m1f=m1 / mtot, m2f=m2 / mtot, rg=rg,
        tilt=np.radians(args.tilt), a0=a0, a_stop=a_stop, T=tau_tab[0],
        t_hub=t_hub, s_tab=s_tab, e_tab=e_tab, tau_tab=tau_tab,
        omega0=omega0, omega_end=max(min(3.0, 0.1 * fps), omega0),
        n_main=n_main, u=np.arange(n_main) / (n_main - 1), kind=args.interp,
        merges=merges, info=[])

    main = _nbody_main(ctx) if (nbody and not merges) else _analytic_main(ctx)
    chunks = [main]
    if merges:
        plunge = (_nbody_plunge if nbody else _analytic_plunge)(ctx, main)
        chunks += [plunge, _ringdown(ctx, plunge)]

    def cat(key, parts=chunks):
        return np.concatenate([ch[key] for ch in parts])

    n_total = sum(len(ch["sep"]) for ch in chunks)
    pos1_d, pos2_d = cat("d1"), cat("d2")
    assert len(pos1_d) == (n_total - 1) * TRAIL_SUB + 1, "dense size mismatch"

    # Gravitational-wave rings: one per half orbit (twice per orbit)
    live = chunks[:2] if merges else chunks
    phi_cat, amp_cat = cat("phi", live), cat("amp", live)
    count = np.floor(phi_cat / np.pi).astype(int)
    emit = list(np.nonzero(np.diff(count) > 0)[0] + 1)
    emit_amp = [amp_cat[i] for i in emit]
    n_live = len(phi_cat)
    if merges:
        step = max(1, int(0.12 * fps))
        for jr in range(0, int(1.6 * fps), step):
            emit.append(n_live + jr)
            emit_amp.append(0.9 * np.exp(-jr / (0.7 * fps)))

    eta = ctx.m1f * ctx.m2f
    e_rad = 0.2 * eta * (args.m1 + args.m2)   # rough fit: ~5% for equal masses
    return SimpleNamespace(
        n_total=n_total, rd0=n_live, merges=merges, a0=a0, T=ctx.T,
        pos1_d=pos1_d, pos2_d=pos2_d, sep=cat("sep"), ecc=cat("ecc"),
        tau=cat("tau"), elapsed=cat("elapsed"), L=cat("L"),
        phase=cat("phase"), emit_frame=np.array(emit, int),
        emit_amp=np.array(emit_amp, float), t_hub=t_hub,
        m_final=args.m1 + args.m2 - e_rad, e_rad=e_rad, info=ctx.info,
    )


# ----------------------------- Formatting -----------------------------
def fmt_time(t):
    units = (("Gyr", 1e9 * YEAR), ("Myr", 1e6 * YEAR), ("kyr", 1e3 * YEAR),
             ("yr", YEAR), ("days", 86400.0), ("hr", 3600.0), ("min", 60.0),
             ("s", 1.0), ("ms", 1e-3), ("us", 1e-6))
    if t <= 0:
        return "0 s"
    for name, size in units:
        if t >= size:
            return f"{t / size:.3g} {name}"
    return f"{t / 1e-6:.3g} us"


def fmt_sep(r):
    if r >= 0.01 * AU:
        return f"{r / AU:.3g} AU"
    return f"{r / 1e3:.3g} km"


# ----------------------------- Animation ------------------------------
def build_animation(args, tl):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.patches import Circle

    fps = args.fps
    mtot = args.m1 + args.m2
    ring_frames = max(2, int(RING_LIFETIME * fps))
    unit = lambda m: max(0.012, 0.04 * np.sqrt(2 * m / mtot))
    size1, size2, size_rem = unit(args.m1), unit(args.m2), unit(tl.m_final)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(args.size, args.size))
    fig.patch.set_facecolor("#02030a")
    ax.set_facecolor("#02030a")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_autoscale_on(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(args.title, color="white", pad=12)

    # Background stars live in screen coordinates so the zoom doesn't move them
    if args.stars > 0:
        rng = np.random.default_rng(args.seed)
        ax.scatter(rng.uniform(0, 1, args.stars), rng.uniform(0, 1, args.stars),
                   s=rng.uniform(0.2, 2.5, args.stars), color="white",
                   alpha=0.5, transform=ax.transAxes, zorder=0)

    def make_bh(color):
        halo = Circle((0, 0), 1, fc=color, ec="none", alpha=0.13, zorder=2)
        ring = Circle((0, 0), 1, fc="none", ec=color, lw=1.2, alpha=0.6,
                      zorder=3)
        disk = Circle((0, 0), 1, fc="black", ec=color, lw=1.6, zorder=4)
        for patch in (halo, ring, disk):
            ax.add_patch(patch)
        return halo, ring, disk

    bh1 = make_bh("#ffb347")
    bh2 = make_bh("#6fa8ff")
    rem = make_bh("#ffe9a8")
    flash = Circle((0, 0), 1, fc="white", ec="none", zorder=6, visible=False)
    ax.add_patch(flash)
    pool = [Circle((0, 0), 1, fc="none", ec="#8ab8ff", lw=1.1, alpha=0,
                   visible=False, zorder=1) for _ in range(RING_POOL)]
    for patch in pool:
        ax.add_patch(patch)

    trail1, = ax.plot([], [], color="#ffb347", lw=1.4, alpha=0.55, zorder=1)
    trail2, = ax.plot([], [], color="#6fa8ff", lw=1.4, alpha=0.55, zorder=1)

    info = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top",
                   family="monospace", fontsize=9, color="white", alpha=0.85)
    if tl.merges:
        verdict = (f"coalescence {fmt_time(tl.T)} <= Hubble time "
                   f"{args.hubble_time:g} Gyr: MERGES")
    else:
        verdict = (f"coalescence {fmt_time(tl.T)} > Hubble time "
                   f"{args.hubble_time:g} Gyr: does NOT merge")
    ax.text(0.5, 0.025, verdict, transform=ax.transAxes, ha="center",
            fontsize=9, color="#ffd27f" if tl.merges else "#9ec5ff",
            alpha=0.9)

    nbody_label = f"N-body, {args.integrator}"
    avg_label = "Peters + Kepler"

    def place(group, center, r):
        for patch, scale in zip(group, (2.6, 1.55, 1.0)):
            patch.center = (float(center[0]), float(center[1]))
            patch.set_radius(r * scale)

    def show(group, visible):
        for patch in group:
            patch.set_visible(visible)

    def update(k):
        L = tl.L[k]
        ax.set_xlim(-L, L)
        ax.set_ylim(-L, L)
        ph = tl.phase[k]

        if ph < 2:
            place(bh1, tl.pos1_d[k * TRAIL_SUB], L * size1)
            place(bh2, tl.pos2_d[k * TRAIL_SUB], L * size2)
            show(bh1, True)
            show(bh2, True)
            show(rem, False)
        else:
            show(bh1, False)
            show(bh2, False)
            grow = 0.7 + 0.3 * (1 - np.exp(-(k - tl.rd0) / (0.15 * fps)))
            place(rem, (0, 0), L * size_rem * grow)
            show(rem, True)

        if args.trail > 0:
            lo = max(0, k - args.trail + 1) * TRAIL_SUB
            hi = k * TRAIL_SUB + 1
            trail1.set_data(tl.pos1_d[lo:hi, 0], tl.pos1_d[lo:hi, 1])
            trail2.set_data(tl.pos2_d[lo:hi, 0], tl.pos2_d[lo:hi, 1])
            fade = 1.0 if ph < 2 else max(0.0, 1 - (k - tl.rd0) / (0.5 * fps))
            trail1.set_alpha(0.55 * fade)
            trail2.set_alpha(0.55 * fade)

        # Gravitational-wave rings (stateless: derived from emission frames)
        lo_i = np.searchsorted(tl.emit_frame, k - ring_frames + 1, "left")
        hi_i = np.searchsorted(tl.emit_frame, k, "right")
        active = range(max(lo_i, hi_i - RING_POOL), hi_i)
        for slot, ci in enumerate(active):
            frac = (k - tl.emit_frame[ci]) / ring_frames
            patch = pool[slot]
            patch.center = (0.0, 0.0)
            patch.set_radius(L * (0.06 + 1.5 * frac))
            patch.set_alpha(float(min(1.0, tl.emit_amp[ci] * (1 - frac) ** 2)))
            patch.set_visible(True)
        for patch in pool[len(active):]:
            patch.set_visible(False)

        # Merger flash
        if ph == 2 and (k - tl.rd0) < 0.6 * fps:
            fa = (k - tl.rd0) / (0.6 * fps)
            flash.center = (0.0, 0.0)
            flash.set_radius(L * (0.04 + 0.9 * np.sqrt(fa)))
            flash.set_alpha(float(0.8 * (1 - fa) ** 2.5))
            flash.set_visible(True)
        else:
            flash.set_visible(False)

        if ph < 2:
            use_nbody = args.method == "nbody" and (ph == 1 or not tl.merges)
            lines = [
                f"m1 = {args.m1:g} Msun   m2 = {args.m2:g} Msun",
                f"separation   {fmt_sep(tl.sep[k])}",
                f"eccentricity {tl.ecc[k]:.3f}",
                f"elapsed      {fmt_time(tl.elapsed[k])} / "
                f"{args.hubble_time:g} Gyr",
                f"to merger    {fmt_time(tl.tau[k])}",
                f"dynamics     {nbody_label if use_nbody else avg_label}",
            ]
        else:
            lines = [
                "MERGER",
                f"remnant mass {tl.m_final:.3g} Msun",
                f"radiated     ~{tl.e_rad:.2g} Msun c^2 (GWs)",
            ]
        info.set_text("\n".join(lines))

    anim = FuncAnimation(fig, update, frames=tl.n_total,
                         interval=1000 / fps, blit=False, repeat=True)
    return fig, anim, update


# ----------------------------- Benchmark ------------------------------
def run_benchmark(args):
    """Accuracy tables for the integrators and the interpolation methods."""
    m1f = args.m1 / (args.m1 + args.m2)
    m2f = 1 - m1f
    e = args.ecc
    n_orb = 10
    t_end = 2 * np.pi * n_orb
    rp = 1 - e
    y0 = two_body_state([rp, 0.0], [0.0, np.sqrt((1 + e) / rp)], m1f, m2f)
    exact = relative_orbit(np.array([t_end]), 1.0, e, 0.0)[0]

    print(f"Numerical gravity: Newtonian two-body orbit, e = {e:g}, "
          f"{n_orb} orbits, radiation reaction off")
    print(f"{'integrator':<10} {'setting':<20} {'max |dE/E|':>11} "
          f"{'final pos err':>14} {'force evals':>12}")
    cases = [("euler", 200, None), ("euler", 2000, None),
             ("leapfrog", 50, None), ("leapfrog", 200, None),
             ("rk4", 50, None), ("rk4", 200, None),
             ("rk45", None, 1e-6), ("rk45", None, 1e-9),
             ("rk45", None, 1e-12)]
    for method, spo, tol in cases:
        rhs = make_rhs([m1f, m2f], 0.0)
        ts, Ys, _ = integrate(rhs, y0, method, t_end, None,
                              spo or 200, tol or 1e-9)
        r = np.hypot(Ys[:, 2] - Ys[:, 0], Ys[:, 3] - Ys[:, 1])
        v2 = (Ys[:, 6:8] - Ys[:, 4:6]) ** 2
        eps = 0.5 * v2.sum(1) - 1 / r
        dE = np.max(np.abs(eps - eps[0])) / abs(eps[0])
        err = np.hypot(*(Ys[-1, 2:4] - Ys[-1, 0:2] - exact))
        setting = f"{spo} steps/orbit" if spo else f"tol = {tol:g}"
        print(f"{method:<10} {setting:<20} {dE:>11.2e} {err:>14.2e} "
              f"{rhs.count[0]:>12d}")

    print()
    print("Interpolation: rebuild one Kepler orbit from 12 samples "
          f"(e = {e:g}); max position error / a")
    nodes = np.linspace(0, 2 * np.pi, 13)
    fine = np.linspace(0, 2 * np.pi, 721)

    def orbit(M):
        E = kepler_E(M, e)
        Edot = 1 / (1 - e * np.cos(E))
        b = np.sqrt(1 - e**2)
        pos = np.column_stack([np.cos(E) - e, b * np.sin(E)])
        vel = np.column_stack([-np.sin(E) * Edot, b * np.cos(E) * Edot])
        return pos, vel

    pos_n, vel_n = orbit(nodes)
    pos_f, _ = orbit(fine)
    rows = [("linear", "linear", None), ("cubic", "cubic spline", None),
            ("pchip", "pchip", None),
            ("hermite", "hermite (finite diff)", None),
            ("hermite", "hermite (exact velocity)", vel_n)]
    for kind, label, deriv in rows:
        approx = interpolate(fine, nodes, pos_n, kind, deriv=deriv)
        print(f"  {label:<26} {np.max(np.hypot(*(approx - pos_f).T)):.2e}")


# ----------------------------- Main -----------------------------------
def main(argv=None):
    args = parse_args(argv)
    if args.benchmark:
        run_benchmark(args)
        return

    tl = build_timeline(args)

    print(f"m1 = {args.m1:g} Msun, m2 = {args.m2:g} Msun, "
          f"initial e = {args.ecc:g}")
    print(f"initial semi-major axis : {tl.a0 / AU:.4g} AU")
    print(f"coalescence time (Peters): {tl.T / GYR:.4g} Gyr   "
          f"(Hubble time {args.hubble_time:g} Gyr)")
    print("-> " + ("merges within a Hubble time" if tl.merges
                   else "does NOT merge within a Hubble time"))
    for line in tl.info:
        print(line)

    if args.save and not args.show:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, anim, _ = build_animation(args, tl)

    if args.save:
        if args.save.lower().endswith((".mp4", ".mov", ".mkv")):
            from matplotlib.animation import FFMpegWriter
            writer = FFMpegWriter(fps=args.fps)
        else:
            writer = "pillow"
        print(f"Rendering {tl.n_total} frames to {args.save} ...")
        anim.save(args.save, writer=writer, fps=args.fps, dpi=args.dpi)
        print("Done.")

    if not args.save or args.show:
        plt.show()


if __name__ == "__main__":
    sys.exit(main())