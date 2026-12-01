"""Figure 7: reconstructed pressure maps at 130 W/cm^2 for each transducer and phantom."""

from common import SERIES, pressure_planes

pressure_planes([(series, 130, label) for series, label in SERIES.items()], "fig7_pressure_planes_phantoms")
