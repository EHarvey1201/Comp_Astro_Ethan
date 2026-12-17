#!/usr/bin/env python3
"""
Exercise 8.8 - Space Garbage

A ball bearing orbits the midpoint of a thin rod of mass M and length L,
in the plane perpendicular to the rod. In units where G = 1 the equations
of motion are

    d2x/dt2 = -G M x / (r^2 sqrt(r^2 + L^2/4))
    d2y/dt2 = -G M y / (r^2 sqrt(r^2 + L^2/4))

with r = sqrt(x^2 + y^2).

Written as four first-order equations for (x, y, vx, vy):

    dx/dt  = vx
    dy/dt  = vy
    dvx/dt = -G M x / (r^2 sqrt(r^2 + L^2/4))
    dvy/dt = -G M y / (r^2 sqrt(r^2 + L^2/4))

Solved with a fixed-step fourth-order Runge-Kutta method.

Example:
    python space_garbage.py
    python space_garbage.py --M 10 --L 2 --tend 10 --steps 10000 --output orbit.png
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt


def parse_args():
    p = argparse.ArgumentParser(
        description="Orbit of a ball bearing around a heavy rod (Space Garbage)."
    )
    # Physical parameters
    p.add_argument("-G", "--G", type=float, default=1.0,
                   help="gravitational constant (default: 1)")
    p.add_argument("-M", "--M", type=float, default=10.0,
                   help="mass of the rod (default: 10)")
    p.add_argument("-L", "--L", type=float, default=2.0,
                   help="length of the rod (default: 2)")
    # Initial conditions
    p.add_argument("--x0", type=float, default=1.0,
                   help="initial x position (default: 1)")
    p.add_argument("--y0", type=float, default=0.0,
                   help="initial y position (default: 0)")
    p.add_argument("--vx0", type=float, default=0.0,
                   help="initial x velocity (default: 0)")
    p.add_argument("--vy0", type=float, default=1.0,
                   help="initial y velocity (default: 1)")
    # Time grid
    p.add_argument("--t0", type=float, default=0.0,
                   help="start time (default: 0)")
    p.add_argument("--tend", type=float, default=10.0,
                   help="end time (default: 10)")
    p.add_argument("-N", "--steps", type=int, default=10000,
                   help="number of RK4 steps (default: 10000)")
    # Output
    p.add_argument("-o", "--output", type=str, default=None,
                   help="save the plot to this file (e.g. orbit.png)")
    p.add_argument("--no-show", action="store_true",
                   help="do not open a plot window")
    return p.parse_args()


def make_rhs(G, M, L):
    """Return f(r, t) giving d/dt of the state vector (x, y, vx, vy)."""
    def f(state, t):
        x, y, vx, vy = state
        r2 = x * x + y * y
        k = -G * M / (r2 * np.sqrt(r2 + 0.25 * L * L))
        return np.array([vx, vy, k * x, k * y])
    return f


def rk4(f, state0, t0, tend, n):
    """Fixed-step fourth-order Runge-Kutta. Returns t array and states array."""
    h = (tend - t0) / n
    t = np.linspace(t0, tend, n + 1)
    states = np.empty((n + 1, len(state0)))
    states[0] = state0
    s = np.array(state0, dtype=float)
    for i in range(n):
        ti = t[i]
        k1 = h * f(s, ti)
        k2 = h * f(s + 0.5 * k1, ti + 0.5 * h)
        k3 = h * f(s + 0.5 * k2, ti + 0.5 * h)
        k4 = h * f(s + k3, ti + h)
        s = s + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        states[i + 1] = s
    return t, states


def main():
    args = parse_args()

    if args.steps <= 0:
        raise SystemExit("--steps must be a positive integer")
    if args.tend <= args.t0:
        raise SystemExit("--tend must be greater than --t0")
    if args.x0 == 0 and args.y0 == 0:
        raise SystemExit("initial position cannot be the origin (force is singular)")

    f = make_rhs(args.G, args.M, args.L)
    state0 = [args.x0, args.y0, args.vx0, args.vy0]
    t, sol = rk4(f, state0, args.t0, args.tend, args.steps)
    x, y = sol[:, 0], sol[:, 1]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(x, y, lw=1.2)
    ax.plot(x[0], y[0], "go", label="start")
    ax.plot(0, 0, "k+", ms=12, label="rod midpoint")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"Ball bearing orbit (M={args.M:g}, L={args.L:g}, "
                 f"t = {args.t0:g} to {args.tend:g})")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if args.output:
        fig.savefig(args.output, dpi=150)
        print(f"Saved plot to {args.output}")
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
