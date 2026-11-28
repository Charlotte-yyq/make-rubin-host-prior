"""Artefact rejection for Euclid VIS stamps.  Pure numpy and scipy.

**The flag dictionary.**  ``VIS_FLAGS`` is ESA's own, from the "VIS Flags
Documentation" (2024-04-10) linked on the DR1 data-product pages; the MER
mosaic page says its flags are the input exposures' flags, propagated.  That
document warns that it may lag the code, so the dictionary was checked against
tile 102024491: every bit set in the samples read is one it names, and a bit
it does not name ends a run (``unknown_bits``) rather than being ignored.

**What the planes mean on a mosaic is not what they mean on an exposure.**
The flags are combined with OR (``COMBINET = 'OR'`` in the flag file's
header): a mosaic pixel carries a flag if *any* input exposure had it, whether
or not that exposure's pixel survived into the stack.  Measured on 384 px
blocks of that tile:

    COSMIC       14-30% of every block.  A hit in one exposure of four, which
                 the median then rejected.  Not a defect of the mosaic.
    HOT, COLD,   0.5%, 0.1%, 5%, 6-10%.  Detector properties, likewise seen
    QUADEDGE,    through the OR.
    STITCHBLOCK
    OBJECTS      12-95%.  Detected sources: the targets.
    STARSIGNAL   0.01% of a clean field, 16% around a 14 mag star, 48% around
                 a 12 mag one.  The halo and spikes of every Gaia star, from
                 a model PSF; a measure of how much of the stamp a star owns.
    SAT          none in a clean field or on a 17.5 mag star, 0.35% for a 14
                 mag star, 2.1% for a 12 mag one.  A star saturates in every
                 exposure, so this plane survives the OR meaning what it says.
    OVRCOL       the bleed trail; follows SAT.
    INVALID      never set, although the exposure-level documentation makes it
                 the union of the bad planes.  Do not rely on it.

So the planes worth a tolerance are ``SAT``, ``OVRCOL`` and ``GHOST``, and the
rest are recorded per stamp so a later cut can be made from the manifest.

**No-data is exact.**  Where no exposure contributed, the RMS map holds 1e16
and the image holds 0.0 -- pixel for pixel, on every sample read (424 of 424).
Two populations: lone pixels that took a cosmic ray in every exposure, about
one per 384 px block of ordinary sky, and the cores of saturated stars.  Small
holes are filled from their neighbours (``fill_small_holes``); what is left is
a saturated core and is gated at zero by default.

**The RMS map overstates the pixel scatter**, by about 1.45: the empirical sky
standard deviation is 0.64-0.72 of the map's median, and neighbouring pixels
correlate at 0.25-0.35, both from the bilinear resampling onto the 0.1 arcsec
grid.  ``sky_noise`` is the map's median regardless, as it is for Rubin, and
the loader's measured ``pooled_noise_ratio`` absorbs the difference.
"""

from __future__ import annotations

import numpy as np

from ..rubin.quality import (centre_brightness, count_peaks, plane_fraction,
                             variance_step)

#: VIS flag name -> bit number.
VIS_FLAGS: dict[str, int] = {
    "INVALID": 0,
    "HOT": 1,
    "COLD": 2,
    "SAT": 3,
    "COSMIC": 4,
    "GHOST": 5,
    "QUADEDGE": 6,
    "BAD_COLUMN": 7,
    "BAD_CLUSTER": 8,
    "CR_REGION": 9,
    "OVRCOL": 12,
    "CHARINJ": 15,
    "SATXTALKGHOST": 17,
    "STARSIGNAL": 18,
    "ADCMAX": 21,
    "NO_DATA": 22,
    "STITCHBLOCK": 23,
    "OBJECTS": 24,
}

#: Every bit the dictionary names.
KNOWN_BITS: int = sum(1 << b for b in VIS_FLAGS.values())

#: Marks the targets; a tolerance on it rejects every stamp with a galaxy in it.
NEVER_GATE: tuple[str, ...] = ("OBJECTS",)

#: The RMS map's value where no exposure contributed is 1e16.
NO_DATA_RMS: float = 1e15


def unknown_bits(flags: np.ndarray) -> int:
    """OR of every bit set in ``flags`` that ``VIS_FLAGS`` does not name."""
    return int(np.bitwise_or.reduce(np.asarray(flags).ravel()
                                    .astype(np.int64))) & ~KNOWN_BITS


def no_data_mask(image: np.ndarray, rms: np.ndarray) -> np.ndarray:
    """Pixels no exposure contributed to."""
    with np.errstate(invalid="ignore"):
        return (~np.isfinite(rms) | (rms <= 0) | (rms >= NO_DATA_RMS)
                | ~np.isfinite(image))


def fill_small_holes(image: np.ndarray, no_data: np.ndarray,
                     max_pixels: int) -> tuple[np.ndarray, np.ndarray]:
    """Fill no-data holes of at most ``max_pixels`` connected pixels.

    Returns ``(filled image, mask of the pixels that were filled)``.  A filled
    pixel is the mean of its valid 8-neighbours, taken ring by ring so a hole
    two pixels wide is filled from outside in.  Holes are 8-connected: two
    pixels touching at a corner are one hole.  Larger holes are returned as
    they came -- zeros -- for the gate to count.
    """
    from scipy import ndimage

    filled = np.zeros(no_data.shape, dtype=bool)
    if max_pixels <= 0 or not no_data.any():
        return image, filled
    eight = np.ones((3, 3))
    labels, n = ndimage.label(no_data, structure=eight)
    small = np.bincount(labels.ravel(), minlength=n + 1) <= max_pixels
    small[0] = False
    todo = small[labels]
    if not todo.any():
        return image, filled
    out = np.array(image, dtype=np.float32, copy=True)
    valid = ~no_data
    ring = eight.copy()
    ring[1, 1] = 0.0
    while todo.any():
        weight = ndimage.convolve(valid.astype(np.float32), ring, mode="constant")
        ready = todo & (weight > 0)
        if not ready.any():      # a hole with no valid pixel anywhere near it
            break
        total = ndimage.convolve(np.where(valid, out, 0.0).astype(np.float32),
                                 ring, mode="constant")
        out[ready] = total[ready] / weight[ready]
        valid |= ready
        filled |= ready
        todo &= ~ready
    return out, filled


def gate(
    image: np.ndarray,
    rms: np.ndarray,
    flags: np.ndarray,
    *,
    frac_tol: dict[str, float],
    inner_frac_tol: dict[str, float],
    inner_fraction: float,
    fill_holes_up_to: int,
    max_no_data: float,
    max_inner_no_data: float,
    max_variance_step: float | None,
    min_centre_sigma: float | None,
    max_peaks: int | None,
) -> tuple[np.ndarray, list[str], dict[str, float]]:
    """Return ``(image, rejection_reasons, diagnostics)``.

    ``image`` and ``rms`` are in nJy.  The image comes back with its small
    holes filled, which is the one thing this does to a pixel.  Empty reasons
    means accept.  None of the tolerances have defaults: they come from
    ``EuclidPatchCuts.gate_kwargs``, the only place that says what a cut is.

    Diagnostics are returned whether or not the stamp passes, and cover every
    plane in ``VIS_FLAGS``, gated or not.  Two of them are named for the
    loader, whose manifest cuts read ``diag_frac_SATURATED`` and
    ``diag_frac_INTERPOLATED``: the first is the ``SAT`` plane's fraction and
    the second the fraction of pixels filled here, which is what interpolation
    means on this side.
    """
    wanted = set(frac_tol) | set(inner_frac_tol)
    missing = sorted(wanted - set(VIS_FLAGS))
    if missing:
        raise ValueError(
            f"{missing} are not VIS flag names; choose from {sorted(VIS_FLAGS)}")
    never = sorted(wanted & set(NEVER_GATE))
    if never:
        raise ValueError(f"refusing to gate on {never}: these mark real sources")
    stray = unknown_bits(flags)
    if stray:
        raise ValueError(
            f"the flag map sets bit(s) {[b for b in range(63) if stray >> b & 1]} "
            f"that VIS_FLAGS does not name. The dictionary is from ESA's VIS "
            f"flag document of 2024-04-10 and the pipeline has moved on; find "
            f"the current definitions and update euclid/quality.py before "
            f"trusting any plane.")

    reasons: list[str] = []
    diag: dict[str, float] = {}

    no_data = no_data_mask(image, rms)
    image, filled = fill_small_holes(image, no_data, fill_holes_up_to)
    no_data = no_data & ~filled
    diag["n_filled"] = float(filled.sum())
    diag["frac_INTERPOLATED"] = float(filled.mean())

    frac_no_data = float(no_data.mean())
    diag["frac_no_data"] = frac_no_data
    if frac_no_data > max_no_data:
        reasons.append(f"no_data:{frac_no_data:.5f}>{max_no_data}")

    h, w = flags.shape
    ih, iw = max(int(h * inner_fraction), 1), max(int(w * inner_fraction), 1)
    y0, x0 = (h - ih) // 2, (w - iw) // 2
    inner = (slice(y0, y0 + ih), slice(x0, x0 + iw))
    inner_no_data = float(no_data[inner].mean())
    diag["inner_frac_no_data"] = inner_no_data
    if inner_no_data > max_inner_no_data:
        reasons.append(f"inner_no_data:{inner_no_data:.5f}>{max_inner_no_data}")

    valid = rms[~no_data & ~filled]
    sky_noise = float(np.median(valid)) if valid.size else float("nan")
    diag["sky_noise"] = sky_noise

    # The dither pattern leaves strips covered by fewer exposures, and the RMS
    # map is where that shows.  inf where there is no data, which is what
    # ``variance_step`` expects of a pixel to leave out.
    variance = np.where(no_data | filled, np.inf, rms.astype(np.float64) ** 2)
    step = variance_step(variance, image)
    diag["variance_step"] = step
    if (max_variance_step is not None and np.isfinite(step)
            and step > max_variance_step):
        reasons.append(f"variance_step:{step:.2f}>{max_variance_step}")

    diag["centre_sigma"] = centre_brightness(image, sky_noise)
    if (min_centre_sigma is not None and np.isfinite(diag["centre_sigma"])
            and diag["centre_sigma"] < min_centre_sigma):
        reasons.append(f"empty_centre:{diag['centre_sigma']:.2f}<{min_centre_sigma}")

    diag["n_peaks"] = float(count_peaks(image, sky_noise))
    if (max_peaks is not None and diag["n_peaks"] >= 0
            and diag["n_peaks"] > max_peaks):
        reasons.append(f"crowded:{int(diag['n_peaks'])}>{max_peaks}")

    for plane in VIS_FLAGS:
        diag[f"frac_{plane}"] = plane_fraction(flags, VIS_FLAGS, plane)
    diag["frac_SATURATED"] = diag["frac_SAT"]
    for plane, tol in sorted(frac_tol.items()):
        if diag[f"frac_{plane}"] > tol:
            reasons.append(f"{plane}:{diag[f'frac_{plane}']:.5f}>{tol}")
    for plane, tol in sorted(inner_frac_tol.items()):
        f = plane_fraction(flags[inner], VIS_FLAGS, plane)
        diag[f"inner_frac_{plane}"] = f
        if f > tol:
            reasons.append(f"inner_{plane}:{f:.5f}>{tol}")

    return image, reasons, diag
