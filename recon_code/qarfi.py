"""
Quantitative MR-ARFI (qARFI): reconstruct maps of focal intensity and pressure from multi-delay
MR-ARFI displacement maps.

One qARFI scan is a set of z-displacement maps u_z(delay, x, y, z), measured with a short
motion-encoding gradient (MEG) at several delays after the start of the ultrasound pulse. The
steps are

    1. mask the phantom and find the focus                       tissue_mask, find_focus, focus_mask
    2. fit the shear wave speed c_s, yielding mu = rho c_s^2     fit_shear_wave_speed
    3. radiation force density: f_z = -mu Laplacian(u_z)         force_density
    4. pressure: p = sqrt(rho c^2 f_z / alpha)                   reconstruct

All quantities are in SI units. Array axes are (x, y, z) with z along the ultrasound beam.
"""

import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter

LATE_DELAYS = slice(4, 7)       # the last three MEG delays, for the force calculation
FOCUS_MARGIN = 4                # voxels, the focus is searched for at least this far inside the phantom
MASK_DIAMETER = 56e-3           # m, cylinder around the beam axis
FIT_WINDOW = (20e-3, 26e-3)     # m, transverse window of the shear fit: 1 inside, tapering to 0
FIT_MIN_FREQUENCY = 40.0        # 1/m, lowest transverse spatial frequency fitted (0.04 /mm)
FIT_START_FREQUENCY = 150.0     # 1/m, highest frequency of the first fit (0.15 /mm)
FIT_MAX_OSCILLATION = 90.0      # Hz, components oscillating faster than this are not fitted
SPEED_GRID = np.linspace(0.35, 1.8, 117)                  # m/s, candidate shear wave speeds
RADIAL_LOWPASS = (150.0, 450.0)                           # 1/m, pass and stop spatial frequencies
AXIAL_LOWPASS = (40.0, 80.0)                              # 1/m, the same along z only
PEAK_SEARCH = (3, 3, 5)                                   # voxels either side of the focus


def tissue_mask(magnitudes):
    """Voxels brighter than 20% of each scan's median magnitude, at every delay of every scan."""
    return np.all([(m > 0.2 * np.median(m)).all(axis=0) for m in magnitudes], axis=0)


def find_focus(displacement, tissue):
    """Voxel (x, y, z) with the largest smoothed displacement, averaged over the MEG delays."""
    mean = gaussian_filter(displacement.mean(axis=0) * tissue, 1.0)
    interior = binary_erosion(tissue, iterations=FOCUS_MARGIN)      # the phantom's edge voxels are noisy
    return np.unravel_index(np.argmax(np.where(interior, mean, -np.inf)), tissue.shape)


def focus_mask(tissue, focus, voxel):
    """The tissue mask restricted to a cylinder around the beam axis."""
    x, y = np.ogrid[: tissue.shape[0], : tissue.shape[1]]
    disk = np.hypot(x - focus[0], y - focus[1]) * voxel <= MASK_DIAMETER / 2
    return tissue & disk[:, :, None]


def raised_cosine(f, f_pass, f_stop):
    """1 below f_pass, 0 above f_stop, half a cosine in between."""
    return 0.5 * (1 + np.cos(np.pi * np.clip((f - f_pass) / (f_stop - f_pass), 0, 1)))


def spatial_frequencies(shape, voxel):
    """Spatial frequency (cycles/m) along each axis, shaped to broadcast against an array of `shape`."""
    return np.meshgrid(*[np.fft.fftfreq(n, voxel) for n in shape], indexing="ij", sparse=True)


def fit_shear_wave_speed(u, focus, voxel, delays, meg_duration):
    """
    Shear wave speed from the growth of the transverse spatial frequency components of u_z.

    A component with transverse wavenumber k responds to a force switched on at t = 0 like an undamped
    oscillator of angular frequency w = c_s k. Averaged over a MEG that starts at delay t_i, it is
        u(k, t_i) = s(k) h_i,    h_i = 1 - [sin(w (t_i + T)) - sin(w t_i)] / (w T),
    where s(k) is its unknown equilibrium displacement and T the MEG duration. For each candidate c_s the
    best s(k) is projected out, and the remaining misfit is summed over the fitted components and over
    the axial slices, weighted by each slice's squared focal displacement. The lowest misfit gives c_s.
    The fitted band extends up to the spatial frequency that oscillates at FIT_MAX_OSCILLATION, which
    depends on c_s, so the fit is repeated until c_s stops changing.
    """
    fx, fy, _ = focus

    # weight of each axial slice: its squared focal displacement at the late delays
    late = gaussian_filter(u[LATE_DELAYS].mean(axis=0), (1.0, 1.0, 1.5))
    amplitude = np.clip(late[fx - 2 : fx + 3, fy - 2 : fy + 3].max(axis=(0, 1)), 0, None)
    weights = (amplitude / amplitude.max()) ** 2

    # 2D Fourier transform of each windowed slice
    x, y = np.ogrid[: u.shape[1], : u.shape[2]]
    radius = np.hypot(x - fx, y - fy) * voxel
    spectrum = np.fft.fft2(u * raised_cosine(radius, *FIT_WINDOW)[None, :, :, None], axes=(1, 2))
    kx, ky = spatial_frequencies(u.shape[1:3], voxel)
    frequency = np.hypot(kx, ky)                              # cycles/m
    t = np.asarray(delays)[:, None]

    def fit(max_frequency):
        band = (frequency >= FIT_MIN_FREQUENCY) & (frequency <= max_frequency)
        data = spectrum[:, band, :]                           # (delay, component, slice)
        k = 2 * np.pi * frequency[band]
        energy = np.sum(np.abs(data) ** 2, axis=(0, 1))       # per slice
        loss = []
        for speed in SPEED_GRID:
            w = speed * k[None]
            h = 1 - (np.sin(w * (t + meg_duration)) - np.sin(w * t)) / (w * meg_duration)
            explained = np.abs(np.einsum("ik,ikz->kz", h, data)) ** 2 / np.sum(h**2, axis=0)[:, None]
            loss.append(np.sum(weights * (energy - explained.sum(axis=0))))
        i = int(np.argmin(loss))
        a, b, c = loss[i - 1 : i + 2]                         # parabola through the minimum
        return SPEED_GRID[i] + 0.5 * (a - c) / (a - 2 * b + c) * (SPEED_GRID[1] - SPEED_GRID[0])

    speed = fit(FIT_START_FREQUENCY)
    while True:
        new_speed = fit(FIT_MAX_OSCILLATION / speed)
        if abs(new_speed - speed) < 1e-4:
            return new_speed
        speed = 0.5 * (speed + new_speed)


def force_density(u, shear_elasticity, voxel):
    """f_z = -mu Laplacian(u_z), from the low-pass filtered mean of the late-delay displacement maps."""
    kx, ky, kz = spatial_frequencies(u.shape[1:], voxel)
    lowpass = raised_cosine(np.sqrt(kx**2 + ky**2 + kz**2), *RADIAL_LOWPASS) * raised_cosine(np.abs(kz), *AXIAL_LOWPASS)
    laplacian = -((2 * np.pi) ** 2) * (kx**2 + ky**2 + kz**2)
    spectrum = np.fft.fftn(u[LATE_DELAYS].mean(axis=0))
    return -shear_elasticity * np.fft.ifftn(laplacian * lowpass * spectrum).real


def find_peak(force, focus):
    """Voxel of the largest lightly smoothed force within a small box around the focus."""
    box = tuple(slice(c - r, c + r + 1) for c, r in zip(focus, PEAK_SEARCH))
    smoothed = gaussian_filter(force, 0.5)[box]
    offset = np.unravel_index(np.argmax(smoothed), smoothed.shape)
    return tuple(int(b.start + o) for b, o in zip(box, offset))


def reconstruct(displacement, tissue, voxel, delays, meg_duration, density, sound_speed, attenuation):
    """
    Reconstruct a peak pressure map and focal pressure from a qARFI scan.

    displacement: u_z in m, (delay, x, y, z).  tissue: boolean (x, y, z), from tissue_mask.
    voxel: m.  delays, meg_duration: s.  density: kg/m^3.  sound_speed: m/s.  attenuation: Np/m.
    """
    focus = find_focus(displacement, tissue)
    mask = focus_mask(tissue, focus, voxel)
    u = displacement * mask

    shear_wave_speed = fit_shear_wave_speed(u, focus, voxel, delays, meg_duration)
    shear_elasticity = density * shear_wave_speed**2

    force = force_density(u, shear_elasticity, voxel)
    pressure = np.sqrt(density * sound_speed**2 * np.abs(force) / attenuation)
    peak = find_peak(force, focus)

    return dict(
        mask=mask,
        shear_wave_speed=shear_wave_speed,          # m/s
        shear_elasticity=shear_elasticity,          # Pa
        force_density=force,                        # N/m^3
        pressure=pressure,                          # Pa
        peak=peak,                                  # voxel (x, y, z) of the focal pressure
        focal_pressure=pressure[peak],              # Pa
        focal_displacement=displacement[(slice(None), *peak)].max(),   # m, largest over the MEG delays
    )
