"""Shared by the figure scripts: file locations, plot style, loading, and the two-plane pressure figure."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "figures"
FIGURES.mkdir(exist_ok=True)

SERIES = {  # file name: label
    "500kHz_7.5pct_gelatin": "500 kHz, 7.5% gelatin",
    "850kHz_5pct_gelatin": "850 kHz, 5% gelatin",
    "850kHz_7.5pct_gelatin": "850 kHz, 7.5% gelatin",
    "850kHz_10pct_gelatin": "850 kHz, 10% gelatin",
}
VOXEL_MM = 2.0

matplotlib.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 9,
    "mathtext.fontset": "custom", "mathtext.it": "Arial:italic", "mathtext.rm": "Arial",
    "axes.linewidth": 0.8, "ps.fonttype": 42, "pdf.fonttype": 42,
})


def load(name):
    """Data and reconstruction results of one series (run recon_code/recon_all.py first)."""
    return np.load(ROOT / "data" / f"{name}.npz"), np.load(ROOT / "results" / f"{name}.npz")


# The four scans of every series are labelled in the paper by these nominal free-field intensities (W/cm^2).
NOMINAL_INTENSITY = (40, 70, 100, 130)


def scan_index(intensity):
    """Index of the scan labelled with this nominal free-field intensity (W/cm^2)."""
    return NOMINAL_INTENSITY.index(intensity)


def extent(n_across, n_down, centre_across, centre_down):
    """imshow extent in mm, with the origin at the centre voxel and the vertical axis pointing down."""
    return [(-centre_across - 0.5) * VOXEL_MM, (n_across - centre_across - 0.5) * VOXEL_MM,
            (n_down - centre_down - 0.5) * VOXEL_MM, (-centre_down - 0.5) * VOXEL_MM]


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    fig.savefig(FIGURES / f"{name}.eps")
    print("saved", FIGURES / f"{name}.png")


def pressure_planes(columns, name):
    """
    Reconstructed pressure in a transverse (x-y) plane above an x-z plane through the focus, one column per scan.
    columns: list of (series file name, free-field intensity, column title).
    """
    half_x, half_z, p_max = 7, 15, 2.0                        # voxels shown either side of the focus; MPa
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#d9d9d9")
    fig = plt.figure(figsize=(7.16, 4.35))
    grid = fig.add_gridspec(2, len(columns) + 1, width_ratios=[1] * len(columns) + [0.06], height_ratios=[2 * half_x + 1, 2 * half_z + 1],
                            left=0.07, right=0.925, top=0.84, bottom=0.1, wspace=0.12, hspace=0.16)
    for c, (series, intensity, title) in enumerate(columns):
        data, results = load(series)
        i = scan_index(intensity)
        x, y, z = results["peak"][i]
        pressure = np.where(results["mask"][i], results["pressure"][i], np.nan) / 1e6
        xs, ys, zs = slice(x - half_x, x + half_x + 1), slice(y - half_x, y + half_x + 1), slice(z - half_z, z + half_z + 1)
        style = dict(cmap=cmap, vmin=0, vmax=p_max, interpolation="nearest", aspect="equal")

        top = fig.add_subplot(grid[0, c])
        image = top.imshow(pressure[xs, ys, z].T, extent=extent(2 * half_x + 1, 2 * half_x + 1, half_x, half_x), **style)
        top.set_xticks([-10, 0, 10], labels=[])
        top.set_yticks([-10, 0, 10])
        top.set_title(f"{title}\nexpected {results['expected_pressure'][i] / 1e6:.2f} MPa\nreconstructed {results['focal_pressure'][i] / 1e6:.2f} MPa",
                      fontsize=8, linespacing=1.25)

        bottom = fig.add_subplot(grid[1, c])
        bottom.imshow(pressure[xs, y, zs].T, extent=extent(2 * half_x + 1, 2 * half_z + 1, half_x, half_z), **style)
        bottom.set_xticks([-10, 0, 10])
        bottom.set_yticks([-20, 0, 20])
        bottom.set_xlabel("x (mm)", labelpad=1)

        for ax, label in ((top, "y (mm)"), (bottom, "z (mm)")):
            ax.tick_params(length=2, pad=2, labelsize=8)
            if c == 0:
                ax.set_ylabel(label, labelpad=1)
            else:
                ax.set_yticklabels([])
    colorbar = fig.colorbar(image, cax=fig.add_subplot(grid[:, -1]))
    colorbar.set_label("Reconstructed pressure (MPa)")
    save(fig, name)
