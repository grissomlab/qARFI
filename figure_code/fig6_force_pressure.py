"""Figure 6: measured displacement, reconstructed force density and pressure, with transverse profiles (850 kHz, 10% gelatin, 130 W/cm^2)."""

import matplotlib.pyplot as plt
import numpy as np

from common import VOXEL_MM, extent, load, save, scan_index

HALF_X, HALF_Z = 28, 46                       # mm shown either side of the focus

data, results = load("850kHz_10pct_gelatin")
i = scan_index(130)
mask = results["mask"][i]
x, y, z = results["peak"][i]
nx, ny, nz = mask.shape
position = (np.arange(nx) - x) * VOXEL_MM

displacement = data["displacement"][i, 4:].mean(axis=0) * 1e6       # um, mean of the last three MEG delays
force = results["force_density"][i]                                   # N/m^3
pressure = results["pressure"][i] / 1e6                               # MPa
force_max = np.ceil(force[x, y, z] / 1000) * 1000
maps = [  # map, title, unit, colormap, color limits
    (displacement, "Measured displacement", "Displacement (µm)", "viridis", (0, np.ceil(displacement[x, y, z]))),
    (force, "Reconstructed force density", "Force density (N/m$^3$)", "RdBu_r", (-force_max, force_max)),
    (pressure, "Reconstructed pressure", "Pressure (MPa)", "magma", (0, np.ceil(pressure[x, y, z] * 5) / 5)),
]

fig = plt.figure(figsize=(11.0, 6.8))
grid = fig.add_gridspec(2, 3, height_ratios=[1.45, 1], left=0.07, right=0.95, top=0.94, bottom=0.08, wspace=0.55, hspace=0.3)
for column, (volume, title, unit, cmap, limits) in enumerate(maps):
    cmap = plt.get_cmap(cmap).copy()
    cmap.set_bad("#d9d9d9")
    ax = fig.add_subplot(grid[0, column])
    image = ax.imshow(np.where(mask[:, y], volume[:, y], np.nan).T, extent=extent(nx, nz, x, z), vmin=limits[0], vmax=limits[1],
                      cmap=cmap, interpolation="nearest", aspect="equal")
    ax.set(xlim=(-HALF_X, HALF_X), ylim=(HALF_Z, -HALF_Z), xticks=[-20, 0, 20], xlabel="x (mm)", ylabel="z (mm)")
    ax.set_title(title, fontsize=9.5)
    ax.text(-0.3, 1.04, "ABC"[column], transform=ax.transAxes, fontsize=10, fontweight="bold")
    fig.colorbar(image, ax=ax, fraction=0.06, pad=0.05).set_label(unit)

    ax = fig.add_subplot(grid[1, column])
    shown = mask[:, y, z] & (np.abs(position) <= HALF_X)
    ax.plot(position[shown], volume[:, y, z][shown], color="#0072B2", lw=1.3)
    ax.axhline(0, color="#888888", lw=0.6)
    ax.set(xlim=(-HALF_X, HALF_X), xticks=[-20, -10, 0, 10, 20], xlabel="x (mm)", ylabel=unit)
    ax.set_title("Transverse profile", fontsize=9.5)
    ax.text(-0.2, 1.05, "DEF"[column], transform=ax.transAxes, fontsize=10, fontweight="bold")
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
save(fig, "fig6_force_pressure")
