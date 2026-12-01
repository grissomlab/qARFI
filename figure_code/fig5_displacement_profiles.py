"""Figure 5: normalized transverse displacement profiles through the focus at each MEG delay (850 kHz, 100 W/cm^2)."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from common import VOXEL_MM, load, save, scan_index

colors = [plt.cm.viridis(v) for v in np.linspace(0.0, 0.92, 7)]
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), sharey=True)
for ax, series, label, letter in zip(axes, ("850kHz_5pct_gelatin", "850kHz_7.5pct_gelatin", "850kHz_10pct_gelatin"), ("5% gelatin", "7.5% gelatin", "10% gelatin"), "ABC"):
    data, results = load(series)
    i = scan_index(100)
    x, y, z = results["peak"][i]
    position = (np.arange(data["displacement"].shape[2]) - x) * VOXEL_MM
    shown = results["mask"][i][:, y, z] & (np.abs(position) <= 24)
    for delay in range(7):
        profile = data["displacement"][i, delay, :, y, z][shown]
        ax.plot(position[shown], profile / np.abs(profile).max(), color=colors[delay], lw=1.2)
    ax.set_title(letter, fontsize=10, fontweight="bold", loc="left")
    ax.set_title(label, fontsize=9.5)
    ax.set(xlabel="x (mm)", xlim=(-25, 25), xticks=[-20, -10, 0, 10, 20])
    ax.grid(axis="y", color="#dddddd", lw=0.5)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set(ylabel="Normalized displacement", ylim=(-0.4, 1.05))
fig.tight_layout(rect=(0, 0, 0.9, 1), w_pad=1.5)
fig.legend(handles=[Line2D([], [], color=colors[d], lw=1.2, label=f"{d} ms") for d in range(7)], title="MEG delay",
           loc="center left", bbox_to_anchor=(0.905, 0.55), frameon=False, fontsize=8.5, title_fontsize=8.5)
save(fig, "fig5_displacement_profiles")
