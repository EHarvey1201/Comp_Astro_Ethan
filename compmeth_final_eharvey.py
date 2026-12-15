#!/usr/bin/env python3

#Binary star system animation.

#Two stars orbit their common center of mass (barycenter) on Keplerian
#ellipses. Positions come from solving Kepler's equation, so the stars
#speed up near periapsis and slow down near apoapsis, like real ones.


import argparse
import sys
import numpy as np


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


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Animate a binary star system on Keplerian orbits.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    phys = p.add_argument_group("physical parameters")
    phys.add_argument("--m1", type=positive_float, default=2.0,
                      help="mass of star 1 (solar masses)")
    phys.add_argument("--m2", type=positive_float, default=1.0,
                      help="mass of star 2 (solar masses)")
    phys.add_argument("-a", "--semi-major-axis", dest="a",
                      type=positive_float, default=4.0,
                      help="semi-major axis of the relative orbit (AU)")
    phys.add_argument("-e", "--ecc", type=eccentricity, default=0.5,
                      help="orbital eccentricity (0 = circle, <1 = ellipse)")
    phys.add_argument("--tilt", type=float, default=25.0,
                      help="rotation of the orbit in the plane (degrees)")

    anim = p.add_argument_group("animation")
    anim.add_argument("-P", "--period", type=positive_float, default=6.0,
                      help="orbital period in animation seconds")
    anim.add_argument("--orbits", type=positive_float, default=2.0,
                      help="number of orbits to render before looping")
    anim.add_argument("--fps", type=positive_int, default=30,
                      help="frames per second")
    anim.add_argument("--trail", type=int, default=150,
                      help="trail length in frames (0 disables trails)")
    anim.add_argument("--size", type=positive_float, default=7.0,
                      help="figure size in inches (square)")
    anim.add_argument("--stars", type=int, default=150,
                      help="number of background stars")
    anim.add_argument("--seed", type=int, default=42,
                      help="random seed for the background starfield")
    anim.add_argument("--title", default="Binary Star System",
                      help="figure title")

    out = p.add_argument_group("output")
    out.add_argument("--save", nargs="?", const="binary_star.gif",
                     metavar="FILE",
                     help="save to FILE (.gif, or .mp4 with ffmpeg) instead "
                          "of opening a window; defaults to binary_star.gif")
    out.add_argument("--dpi", type=positive_int, default=100,
                     help="resolution when saving")
    out.add_argument("--show", action="store_true",
                     help="also open a window when using --save")

    return p.parse_args(argv)


# ----------------------------- Orbit math -----------------------------
def solve_kepler(M, e, tol=1e-10):
    "Solve M = E - e*sin(E) for E using Newtons method."
    E = M if e < 0.8 else np.pi
    for _ in range(50):
        dE = (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
        E -= dE
        if abs(dE) < tol:
            break
    return E


def star_positions(t, args):
    "Return (pos1, pos2) in the barycentric frame at time t."
    M = 2 * np.pi * (t / args.period)             # mean anomaly
    E = solve_kepler(M % (2 * np.pi), args.ecc)   # eccentric anomaly

    # Relative position of star 2 w.r.t. star 1 (orbit focus at origin)
    x = args.a * (np.cos(E) - args.ecc)
    y = args.a * np.sqrt(1 - args.ecc**2) * np.sin(E)

    tilt = np.radians(args.tilt)
    c, s = np.cos(tilt), np.sin(tilt)
    rel = np.array([c * x - s * y, s * x + c * y])

    total = args.m1 + args.m2
    pos1 = -(args.m2 / total) * rel
    pos2 = (args.m1 / total) * rel
    return pos1, pos2


# ----------------------------- Animation ------------------------------
def build_animation(args):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(args.size, args.size))
    fig.patch.set_facecolor("#05060f")
    ax.set_facecolor("#05060f")

    lim = args.a * (1 + args.ecc) * 1.1
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(args.title, color="white", pad=12)

    # Background starfield
    if args.stars > 0:
        rng = np.random.default_rng(args.seed)
        ax.scatter(rng.uniform(-lim, lim, args.stars),
                   rng.uniform(-lim, lim, args.stars),
                   s=rng.uniform(0.2, 2.5, args.stars),
                   color="white", alpha=0.6, zorder=0)

    # Star sizes scale loosely with mass (marker area in points^2)
    size1 = 350 * args.m1 ** 0.8
    size2 = 350 * args.m2 ** 0.8

    glow1 = ax.scatter([], [], s=size1 * 4, color="#ffb347", alpha=0.15, zorder=2)
    glow2 = ax.scatter([], [], s=size2 * 4, color="#6fa8ff", alpha=0.15, zorder=2)
    star1 = ax.scatter([], [], s=size1, color="#ffd27f", edgecolor="#fff2cc",
                       linewidth=1, zorder=3)
    star2 = ax.scatter([], [], s=size2, color="#9ec5ff", edgecolor="#e6f0ff",
                       linewidth=1, zorder=3)

    trail1, = ax.plot([], [], color="#ffb347", lw=1.5, alpha=0.6, zorder=1)
    trail2, = ax.plot([], [], color="#6fa8ff", lw=1.5, alpha=0.6, zorder=1)

    # Center of mass marker
    ax.plot(0, 0, marker="+", color="white", ms=10, alpha=0.7, zorder=1)
    ax.text(0.02 * lim, -0.05 * lim, "center of mass",
            color="white", alpha=0.5, fontsize=8)

    hist1, hist2 = [], []

    def update(frame):
        t = frame / args.fps
        p1, p2 = star_positions(t, args)

        if args.trail > 0:
            hist1.append(p1)
            hist2.append(p2)
            del hist1[:-args.trail]
            del hist2[:-args.trail]
            h1, h2 = np.array(hist1), np.array(hist2)
            trail1.set_data(h1[:, 0], h1[:, 1])
            trail2.set_data(h2[:, 0], h2[:, 1])

        for artist, p in ((star1, p1), (glow1, p1), (star2, p2), (glow2, p2)):
            artist.set_offsets([p])
        return trail1, trail2, star1, star2, glow1, glow2

    n_frames = max(1, int(args.period * args.fps * args.orbits))
    anim = FuncAnimation(fig, update, frames=n_frames,
                         interval=1000 / args.fps, blit=False, repeat=True)
    return fig, anim


def main(argv=None):
    args = parse_args(argv)

    # Saving without a window should work on machines with no display.
    if args.save and not args.show:
        import matplotlib
        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    fig, anim = build_animation(args)

    if args.save:
        if args.save.lower().endswith((".mp4", ".mov", ".mkv")):
            from matplotlib.animation import FFMpegWriter
            writer = FFMpegWriter(fps=args.fps)
        else:
            writer = "pillow"
        print(f"Rendering to {args.save} ...")
        anim.save(args.save, writer=writer, fps=args.fps, dpi=args.dpi)
        print("Done.")

    if not args.save or args.show:
        plt.show()


if __name__ == "__main__":
    sys.exit(main())
