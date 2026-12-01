"""Figure 9: (a) focal displacement, (b) reconstructed vs expected intensity, (c) reconstructed vs expected pressure, (d) shear elasticity."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from common import NOMINAL_INTENSITY, SERIES, load, save

STYLE = dict(zip(SERIES, (("#CC79A7", "D"), ("#0072B2", "o"), ("#D55E00", "s"), ("#009E73", "^"))))    # color, marker
MARKER = dict(ms=5.5, mec="white", mew=0.6)
IDENTITY = dict(color="#444444", lw=1.0, ls=(0, (4, 2)))
INTENSITY_LIMITS, PRESSURE_LIMITS = (0, 120), (0.6, 2.0)

fig, (ax_displacement, ax_intensity, ax_pressure, ax_elasticity) = plt.subplots(1, 4, figsize=(13.4, 3.6))
for series, (color, marker) in STYLE.items():
    data, results = load(series)
    free_field = NOMINAL_INTENSITY                                                 # W/cm^2
    impedance = data["density"] * data["sound_speed"]
    reconstructed, expected = results["focal_pressure"], results["expected_pressure"]     # Pa
    to_intensity = lambda pressure: pressure**2 / (2 * impedance) / 1e4               # W/cm^2

    ax_displacement.plot(free_field, results["focal_displacement"] * 1e6, marker=marker, color=color, lw=1.2, **MARKER)
    ax_elasticity.plot(free_field, results["shear_elasticity"], marker=marker, color=color, lw=1.2, **MARKER)
    ax_intensity.plot(to_intensity(expected), to_intensity(reconstructed), marker=marker, color=color, ls="none", **MARKER)
    ax_pressure.plot(expected / 1e6, reconstructed / 1e6, marker=marker, color=color, ls="none", **MARKER)

for ax, limits in ((ax_intensity, INTENSITY_LIMITS), (ax_pressure, PRESSURE_LIMITS)):
    ax.plot(limits, limits, zorder=0, **IDENTITY)
    ax.set(xlim=limits, ylim=limits, aspect="equal")
    ax.grid(color="#dddddd", lw=0.5)
for ax in (ax_displacement, ax_elasticity):
    ax.set(xticks=NOMINAL_INTENSITY, xlim=(30, 140), xlabel="Nominal free-field intensity, $I_{SPPA}$ (W/cm$^2$)")
    ax.set_ylim(0, None)
    ax.grid(axis="y", color="#dddddd", lw=0.5)
ax_displacement.set_ylabel("Peak displacement (µm)")
ax_elasticity.set_ylabel("Shear elasticity (Pa)")
ax_intensity.set(xticks=range(0, 121, 20), yticks=range(0, 121, 20), xlabel="Expected intensity (W/cm$^2$)", ylabel="Reconstructed intensity (W/cm$^2$)")
pressure_ticks = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]
ax_pressure.set(xticks=pressure_ticks, yticks=pressure_ticks, xlabel="Expected pressure (MPa)", ylabel="Reconstructed pressure (MPa)")
for ax, letter in zip(fig.axes, "abcd"):
    ax.set_title(letter, fontsize=10, fontweight="bold", loc="left")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)

handles = [Line2D([], [], color=color, marker=marker, lw=1.2, label=SERIES[series], **MARKER) for series, (color, marker) in STYLE.items()]
handles.append(Line2D([], [], label="Identity", **IDENTITY))
fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=8.5, columnspacing=1.8, handlelength=2.6)
fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.0)
save(fig, "fig9_results_summary")
