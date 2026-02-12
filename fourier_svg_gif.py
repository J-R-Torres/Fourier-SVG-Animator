import os
import random
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from colour import Color
from PIL import Image
from svgpathtools import svg2paths


# -----------------------------
# Configuration
# -----------------------------

SVG_FILE = "examples/example.svg"
NUM_POINTS = 35000
ITERATIONS = 60
DESIRED_DURATION_SECONDS = 4.0
INIT_N_TERMS = 2
DOWNSIZE_LARGER_ISLANDS = 5
WARNING_THRESHOLD = 50

LINE_WIDTH = 4
IMG_SIZE = 8
DPI = 120

KEEP_FRAMES = False
RANDOM_SEED = None  # set int for reproducible colors


# -----------------------------
# Utilities
# -----------------------------

def random_hex_color() -> str:
    return f"#{random.randint(0, 0xFFFFFF):06x}"


def build_color_gradients(iterations: int) -> List[str]:
    half = max(1, iterations // 2)

    c1, c2 = Color(random_hex_color()), Color(random_hex_color())
    c3, c4 = Color(random_hex_color()), Color(random_hex_color())

    grad1 = list(c1.range_to(c2, half)) + list(c2.range_to(c1, half + 1))
    grad2 = list(c3.range_to(c4, half)) + list(c4.range_to(c3, half + 1))

    return [c.hex_l for c in grad2[:iterations]]


# -----------------------------
# SVG Sampling
# -----------------------------

def sample_paths_from_svg(
    svg_file: str,
    num_points: int,
    init_terms: int,
    downsize: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[int]]:
    """
    Sample normalized points from each SVG path and compute initial Fourier terms per path.
    """
    paths, _ = svg2paths(svg_file)

    seg_counts = [len(p) for p in paths]
    minimum = min(seg_counts)

    init_terms_per_path = []
    for i, segs in enumerate(seg_counts):
        val = int(init_terms * (segs / minimum)) - downsize
        n = max(1, val)
        init_terms_per_path.append(n)
        if n > WARNING_THRESHOLD:
            print(f"Warning: path {i} uses {n} Fourier terms")

    sampled = []
    xs_all, ys_all = [], []

    tvals = np.linspace(0, 1, num_points)

    for p in paths:
        pts = [p.point(t) for t in tvals]
        x = np.array([pt.real for pt in pts])
        y = np.array([pt.imag for pt in pts])
        xs_all.append(x)
        ys_all.append(y)

    x_center = np.mean(np.concatenate(xs_all))
    y_center = np.mean(np.concatenate(ys_all))
    scale = np.max(np.abs(np.concatenate(xs_all) - x_center))
    scale = max(scale, 1e-9)

    for x, y in zip(xs_all, ys_all):
        sampled.append(((x - x_center) / scale, (y - y_center) / scale))

    print("Total paths:", len(sampled))
    return sampled, init_terms_per_path


# -----------------------------
# Fourier
# -----------------------------

def compute_fourier_coeffs(
    n_terms: int, t: np.ndarray, x: np.ndarray, y: np.ndarray
):
    N = len(t)
    a0 = np.sum(x) / N
    b0 = np.sum(y) / N

    a = np.zeros(n_terms)
    b = np.zeros(n_terms)
    c = np.zeros(n_terms)
    d = np.zeros(n_terms)

    for k in range(1, n_terms + 1):
        a[k - 1] = np.sum(x * np.cos(k * t)) / N
        b[k - 1] = np.sum(x * np.sin(k * t)) / N
        c[k - 1] = np.sum(y * np.cos(k * t)) / N
        d[k - 1] = np.sum(y * np.sin(k * t)) / N

    return a0, b0, a, b, c, d


def reconstruct_shape(t, a0, b0, a, b, c, d):
    x = np.full_like(t, a0)
    y = np.full_like(t, b0)

    for k in range(1, len(a) + 1):
        x += a[k - 1] * np.cos(k * t) + b[k - 1] * np.sin(k * t)
        y += c[k - 1] * np.cos(k * t) + d[k - 1] * np.sin(k * t)

    return x, y


# -----------------------------
# Rendering
# -----------------------------

def render_frames(
    paths,
    terms_per_path,
    iterations,
    num_points,
    colors,
) -> List[str]:

    t = np.linspace(0, 2 * np.pi, num_points)
    filenames = []

    for i in range(iterations):
        fig, ax = plt.subplots(figsize=(IMG_SIZE, IMG_SIZE))

        for idx, (x, y) in enumerate(paths):
            if i > iterations / 2:
                terms_per_path[idx] = max(1, terms_per_path[idx] - 1)
            else:
                terms_per_path[idx] += 1

            coeffs = compute_fourier_coeffs(terms_per_path[idx], t, x, y)
            xa, ya = reconstruct_shape(t, *coeffs)

            fx = (xa.max() - xa.min()) / max(x.max() - x.min(), 1e-9)
            fy = (ya.max() - ya.min()) / max(y.max() - y.min(), 1e-9)

            dx = np.mean(x) - np.mean(xa / fx)
            dy = np.mean(y) - np.mean(ya / fy)

            ax.plot(
                xa / fx + dx,
                ya / fy + dy,
                color=colors[i],
                linewidth=LINE_WIDTH * 3,
                alpha=0.5,
                solid_capstyle="round",
            )
            ax.plot(
                xa / fx + dx,
                ya / fy + dy,
                color="white",
                linewidth=LINE_WIDTH,
                solid_capstyle="round",
            )

        ax.axis("off")
        ax.set_aspect("equal")
        fname = f"frame_{i:04d}.png"
        plt.savefig(fname, transparent=True, dpi=DPI)
        plt.close()
        filenames.append(fname)

        print(f"Rendered frame {i+1}/{iterations}")

    return filenames


def build_gif(frames: List[str], outname: str, duration_s: float):
    images = [Image.open(f) for f in frames]
    duration_ms = int(duration_s * 1000 / len(frames))

    images[0].save(
        outname,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        disposal=2,
    )


# -----------------------------
# Main
# -----------------------------

def main():
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)

    base = os.path.splitext(SVG_FILE)[0]
    colors = build_color_gradients(ITERATIONS)

    paths, terms = sample_paths_from_svg(
        SVG_FILE, NUM_POINTS, INIT_N_TERMS, DOWNSIZE_LARGER_ISLANDS
    )

    frames = render_frames(paths, terms, ITERATIONS, NUM_POINTS, colors)

    build_gif(frames, base + ".gif", DESIRED_DURATION_SECONDS)

    if not KEEP_FRAMES:
        for f in frames:
            os.remove(f)


if __name__ == "__main__":
    main()
