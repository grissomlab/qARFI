"""Figure 4: displacement maps at the seven MEG delays, 130 W/cm^2, 7.5% gelatin, at (A) 500 kHz and (B) 850 kHz."""

import matplotlib.pyplot as plt
import numpy as np

from common import extent, load, save, scan_index

HALF_X, HALF_Z = 28, 46                       # mm shown either side of the focus
WIDTH, HEIGHT = 10.4, 8.0                     # inches
PANEL = 0.108                                 # panel width, as a fraction of the figure width
GAP, LEFT = 0.006, 0.115

fig = plt.figure(figsize=(WIDTH, HEIGHT))
for series, label, letter, top in (("500kHz_7.5pct_gelatin", "500 kHz", "A", 0.95), ("850kHz_7.5pct_gelatin", "850 kHz", "B", 0.46)):
    data, results = load(series)
    i = scan_index(130)
    mask = results["mask"][i]
    x, y, z = results["peak"][i]
    displacement = np.where(mask, data["displacement"][i] * 1e6, np.nan)          # um, (delay, x, y, z)
    v_max = np.ceil(np.nanmax(displacement[:, x - 2 : x + 3, y - 2 : y + 3, z - 5 : z + 6]))
    nx, ny, nz = mask.shape

    height_xy = PANEL * WIDTH / HEIGHT
    height_xz = height_xy * HALF_Z / HALF_X
    bottom_xy = top - height_xy
    bottom_xz = bottom_xy - GAP * WIDTH / HEIGHT - height_xz
    style = dict(vmin=0, vmax=v_max, cmap="viridis", interpolation="nearest", aspect="equal")
    for delay in range(7):
        left = LEFT + delay * (PANEL + GAP)
        xy = fig.add_axes([left, bottom_xy, PANEL, height_xy])
        xz = fig.add_axes([left, bottom_xz, PANEL, height_xz])
        image = xy.imshow(displacement[delay, :, :, z].T, extent=extent(nx, ny, x, y), **style)
        xz.imshow(displacement[delay, :, y, :].T, extent=extent(nx, nz, x, z), **style)
        xy.set(xlim=(-HALF_X, HALF_X), ylim=(HALF_X, -HALF_X), xticks=[], yticks=[-20, 0, 20])
        xz.set(xlim=(-HALF_X, HALF_X), ylim=(HALF_Z, -HALF_Z), xticks=[-20, 0, 20], yticks=[-40, -20, 0, 20, 40])
        xy.set_title(f"{delay} ms", fontsize=11)
        if delay == 0:
            xy.set_ylabel("y (mm)", fontsize=11)
            xz.set_ylabel("z (mm)", fontsize=11)
        else:
            xy.set_yticklabels([])
            xz.set_yticklabels([])
        if delay == 3:
            xz.set_xlabel("x (mm)", fontsize=11)
        for ax in (xy, xz):
            ax.set_facecolor("0.85")
            ax.tick_params(labelsize=9, length=2.5)
    colorbar = fig.colorbar(image, cax=fig.add_axes([LEFT + 7 * (PANEL + GAP) + 0.004, bottom_xz, 0.012, top - bottom_xz]))
    colorbar.set_label("Displacement (µm)", fontsize=11)
    fig.text(0.012, top + 0.028, letter, fontsize=14, fontweight="bold")
    fig.text(0.04, top + 0.028, label, fontsize=12)
save(fig, "fig4_displacement_delays")
