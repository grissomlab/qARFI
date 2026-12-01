"""
Reconstruct every scan in ../data and compare the focal pressure with the expected pressure.

Each data file holds the four scans (free-field intensities) of one transducer and phantom.
Results are printed and saved to ../results, where the figure scripts read them.

    python recon_all.py
"""

from pathlib import Path

import numpy as np

import qarfi

ROOT = Path(__file__).resolve().parent.parent
SERIES = ["500kHz_7.5pct_gelatin", "850kHz_5pct_gelatin", "850kHz_7.5pct_gelatin", "850kHz_10pct_gelatin"]


def expected_pressure(data):
    """Focal pressure (Pa) expected from the free-field intensity, derated by the phantom's attenuation."""
    intensity = data["free_field_intensity"] * 1e4                                   # W/m^2
    free_field = np.sqrt(2 * intensity * data["density"] * data["sound_speed"])
    return free_field * np.exp(-data["attenuation"] * data["focal_length"])


(ROOT / "results").mkdir(exist_ok=True)
for name in SERIES:
    data = np.load(ROOT / "data" / f"{name}.npz")
    tissue_mask = qarfi.tissue_mask(data["magnitude"])
    scans = [
        qarfi.reconstruct(
            displacement, tissue_mask, data["voxel_size"], data["meg_delays"], data["meg_duration"],
            data["density"], data["sound_speed"], data["attenuation"],
        )
        for displacement in data["displacement"]
    ]
    results = {key: np.array([scan[key] for scan in scans]) for key in scans[0]}
    results["expected_pressure"] = expected_pressure(data)
    np.savez(ROOT / "results" / f"{name}.npz", **results)

    print(f"\n{name}")
    print("  intensity   shear speed   elasticity   reconstructed   expected   ratio")
    print("   (W/cm2)       (m/s)         (Pa)          (MPa)         (MPa)")
    for i, intensity in enumerate(data["free_field_intensity"]):
        p, e = results["focal_pressure"][i] / 1e6, results["expected_pressure"][i] / 1e6
        print(f"  {intensity:7.1f} {results['shear_wave_speed'][i]:13.3f} {results['shear_elasticity'][i]:12.0f} {p:14.2f} {e:13.2f} {p / e:8.2f}")
