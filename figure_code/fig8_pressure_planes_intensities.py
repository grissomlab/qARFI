"""Figure 8: reconstructed pressure maps at 850 kHz in the 5% gelatin phantom at the four free-field intensities."""

from common import pressure_planes

pressure_planes([("850kHz_5pct_gelatin", intensity, f"{intensity} W/cm$^2$") for intensity in (40, 70, 100, 130)], "fig8_pressure_planes_intensities")
