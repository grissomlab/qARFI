# qARFI: pressure reconstruction from MR-ARFI

Code and data for the phantom experiments reported in "Pressure Reconstruction from Magnetic Resonance-Acoustic Radiation Force Imaging" (quantitative MR-ARFI or qARFI).

    data/          displacement maps and magnitude images, with one file for each transducer frequency and phantom
    recon_code/    qarfi.py (the reconstruction) and recon_all.py (runs the reconstruction on every data file)
    figure_code/   one script per Results figure

## Running

Requires Python 3 with numpy, scipy and matplotlib.

    cd recon_code
    python recon_all.py                  # prints a table per data file and writes ../results/*.npz

    cd ../figure_code
    python fig9_results_summary.py       # each script writes a .png and .eps to ../figures

## Data files

Each `.npz` file holds the four scans (free-field intensities) of one transducer and phantom.

| Array | Units | Shape | |
|---|---|---|---|
| `displacement` | m | (scan, MEG delay, x, y, z) | z-displacement maps; z is along the ultrasound beam |
| `magnitude` | a.u. | (scan, MEG delay, x, y, z) | magnitude images, used to mask the phantom |
| `free_field_intensity` | W/cm^2 | (scan,) | free-field spatial-peak pulse-average intensity. At 850 kHz these are the nominal 40, 70, 100 and 130 W/cm^2 multiplied by 1.327, the correction from the assumed amplifier gain (53 dB) to the fitted one (54.23 dB) |
| `meg_delays` | s | (MEG delay,) | delay of each motion-encoding gradient after the start of the ultrasound pulse |
| `meg_duration`, `voxel_size` | s, m | scalar | |
| `frequency`, `gelatin_percent` | Hz, % W/V | scalar | |
| `density`, `sound_speed`, `attenuation` | kg/m^3, m/s, Np/m | scalar | measured phantom properties |
| `focal_length` | m | scalar | path length through the phantom to the focus |

## Results files

`recon_all.py` writes one file per data file to `results/`, with one entry per scan: `mask`, `shear_wave_speed` (m/s),
`shear_elasticity` (Pa), `force_density` (N/m^3), `pressure` (Pa), `peak` (voxel of the focal pressure),
`focal_pressure` (Pa), `focal_displacement` (m) and `expected_pressure` (Pa).
