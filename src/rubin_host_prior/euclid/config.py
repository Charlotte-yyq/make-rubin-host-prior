"""How a Euclid extraction run is configured: all of it, from one YAML file.

    $EDITOR euclid_extraction.yaml
    python scripts/extract_euclid_patches.py --config euclid_extraction.yaml

The same rules as ``selection.py``, which describes the Rubin run: the script
has no defaults of its own, a key the file does not recognise is an error, and
each cut is defined once -- the host cuts are compiled into the ADQL, the patch
cuts are handed to ``euclid.quality.gate``.

**Where this differs from Rubin, and why.**

*Magnitude and size are VIS quantities.*  ``max_mag`` is I_E from the VIS
Sersic fit (``flux_vis_sersic``) and the size is that fit's half-light radius
(``sersic_sersic_vis_radius``, arcsec).  At 0.1 arcsec pixels a 1 arcsec galaxy
is 10 px in radius, which is already larger on the grid than a 2 arcsec host in
pooled Rubin pixels.

*There is no surface-brightness cut.*  Nothing asked for one; the centre check
in the gate is what catches a fit with no galaxy under it.

*Star rejection starts in the catalogue.*  ``det_quality_flag`` says whether
MER found the source saturated or inside a bright-star mask.  Measured on tile
102024491 at I_E < 20, r_eff > 1 arcsec: 339 candidates, 34 of them carrying
one of those two bits, and the five brightest "galaxies" all saturated stars.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field
from pathlib import Path

from ..selection import Run, _build

#: m_AB = -2.5 log10(flux / uJy) + 23.9, which is what the MER catalogue stores.
UJY_ZEROPOINT = 23.9

#: ``det_quality_flag`` bits, from the MER final catalogue description.
QUALITY_BITS: dict[str, int] = {
    "bad_pixels": 1,          # contaminated by bad pixels
    "blended": 2,
    "saturated": 4,
    "border": 8,              # too close to the tile border
    "vis_star_mask": 128,     # inside a VIS bright-star mask
    "nir_star_mask": 256,
    "within_extended": 512,   # inside the footprint of a larger object
    "deblend_skipped": 1024,
}


def mag_to_ujy(mag: float) -> float:
    return float(10 ** ((UJY_ZEROPOINT - mag) / 2.5))


@dataclass
class EuclidHostCuts:
    """Which catalogue rows may become hosts."""

    #: I_E limits, from the VIS Sersic flux.
    max_mag: float = 20.0
    #: Nominal; the saturation bit below is the real bright limit.
    min_mag: float = 10.0

    #: VIS Sersic half-light radius, arcsec.
    min_reff_arcsec: float = 1.0
    max_reff_arcsec: float = 50.0

    #: DR1 fits run to n = 8 and pile up at the ceiling; None for no cut.
    max_sersic_index: float | None = 5.5

    #: MER's own probability that the detection is not real.  0.7 rather than
    #: ``spurious_flag`` (which is 0.5): the DR1 MER paper and IRSA's tutorial
    #: both call the flag too aggressive.
    max_spurious_prob: float | None = 0.7
    #: Star-galaxy separation.  **A missing value passes**: ``point_like_prob``
    #: is NULL for a fifth of the bright extended sources (71 of 339 on the
    #: tile above, most of them unflagged galaxies), so requiring a value
    #: would drop real hosts.  Stars that arrive that way are what
    #: ``reject_quality`` and the gate are for.
    max_point_like_prob: float | None = 0.5

    #: ``det_quality_flag`` bits that disqualify a host, by name; see
    #: ``QUALITY_BITS``.  ``within_extended`` is a clump of a larger galaxy
    #: catalogued as its own source: centring a stamp on it is centring on the
    #: wrong thing.
    reject_quality: tuple[str, ...] = (
        "saturated", "border", "vis_star_mask", "within_extended")

    #: Collapse hosts closer than this, arcsec.  Tiles overlap and each has its
    #: own catalogue, so a galaxy in an overlap can be listed under two ids.
    dedupe_radius_arcsec: float = 0.5

    def __post_init__(self) -> None:
        self.reject_quality = tuple(self.reject_quality)
        unknown = [n for n in self.reject_quality if n not in QUALITY_BITS]
        if unknown:
            raise ValueError(
                f"reject_quality has unknown name(s) {unknown}; choose from "
                f"{sorted(QUALITY_BITS)}")

    @property
    def flux_range_ujy(self) -> tuple[float, float]:
        """(faint, bright) in uJy, the catalogue's unit."""
        return mag_to_ujy(self.max_mag), mag_to_ujy(self.min_mag)

    @property
    def quality_mask(self) -> int:
        bits = 0
        for name in self.reject_quality:
            bits |= QUALITY_BITS[name]
        return bits

    def describe(self) -> str:
        lo, hi = self.flux_range_ujy
        return "\n".join([
            f"  I_E {self.min_mag:.1f}-{self.max_mag:.1f}"
            f"   (VIS Sersic flux {lo:.1f}-{hi:.0f} uJy)",
            f"  size {self.min_reff_arcsec:.1f}-{self.max_reff_arcsec:.1f}\""
            f" (VIS Sersic half-light radius)",
            f"  rejecting det_quality_flag: {', '.join(self.reject_quality) or 'nothing'}",
        ])


@dataclass
class EuclidPatchCuts:
    """Which stamps survive, given the pixels.

    Plane names are the VIS flag names, as ESA documents them
    (``euclid.quality.VIS_FLAGS``).  A name that is not one of them is an
    error.  Tolerances are fractions of the stamp and of its central region;
    a plane left out is recorded and not gated.

    **Only gate on planes that mark a defect in the mosaic.**  The mosaic's
    flags are the OR over every input exposure, so ``COSMIC`` is set on 14-30%
    of all pixels -- wherever any one exposure took a hit that the stack then
    rejected -- and a tolerance on it keeps nothing.  ``SAT`` and ``OVRCOL``
    are the planes that follow a saturated star, because a star saturates in
    every exposure.
    """

    #: Fraction of the whole stamp, per plane.  Measured on 384 px blocks of
    #: tile 102024491: a 12 mag star sets SAT on 2.1% and a 14 mag star on
    #: 0.35%, a 17.5 mag star (which looks like a star and nothing worse) on
    #: none.  0.0005 of a 512 px stamp is 131 pixels.
    max_plane_fraction: dict[str, float] = field(default_factory=lambda: {
        "SAT": 0.0005,
        "OVRCOL": 0.0005,
        "GHOST": 0.01,
    })
    #: Same, over the central region.
    max_inner_plane_fraction: dict[str, float] = field(default_factory=lambda: {
        "SAT": 0.0,
        "OVRCOL": 0.0,
        "GHOST": 0.0,
    })
    #: Linear fraction of the stamp treated as "inner".
    inner_fraction: float = 0.34

    #: A no-data hole of at most this many connected pixels is filled with the
    #: mean of its valid neighbours; a larger one is left and counted.  Unlike
    #: DP2 the mosaic says exactly where its holes are -- the RMS map holds
    #: 1e16 and the image an exact zero -- and they come in two kinds: single
    #: pixels where every exposure took a cosmic ray, about one per 384 px
    #: block, and the cores of saturated stars, 77 px at 14 mag and 345 px at
    #: 12.  Filling the first kind is what lets ``max_no_data`` stay at zero
    #: and mean "no saturated core".  0 fills nothing.
    fill_holes_up_to: int = 4
    #: No-data pixels left after the fill, as a fraction of the stamp.
    max_no_data: float = 0.0
    max_inner_no_data: float = 0.0

    #: Ratio of the highest to the lowest block variance floor, from the RMS
    #: map.  The dither pattern leaves strips covered by fewer exposures;
    #: typical values on tile 102024491 are 1.1-1.6.  None records it only.
    max_variance_step: float | None = None

    #: Is there a host in the middle at all?  Median of the central 16 px
    #: (1.6 arcsec), in units of the sky noise.
    min_centre_sigma: float | None = 2.0
    #: Distinct peaks in the stamp.  **Off**, because the counter was tuned on
    #: Rubin pixels and does not transfer: at 0.1 arcsec a smooth 15 mag
    #: galaxy counts 1211 (its own Poisson noise, three pixels apart), against
    #: 71 for an ordinary field and 285 around a 12 mag star.  Recorded as
    #: ``diag_n_peaks`` either way.
    max_peaks: int | None = None

    def gate_kwargs(self) -> dict:
        """As ``euclid.quality.gate`` takes them; it has no defaults."""
        return {
            "frac_tol": dict(self.max_plane_fraction),
            "inner_frac_tol": dict(self.max_inner_plane_fraction),
            "inner_fraction": self.inner_fraction,
            "fill_holes_up_to": self.fill_holes_up_to,
            "max_no_data": self.max_no_data,
            "max_inner_no_data": self.max_inner_no_data,
            "max_variance_step": self.max_variance_step,
            "min_centre_sigma": self.min_centre_sigma,
            "max_peaks": self.max_peaks,
        }


@dataclass
class Tiles:
    """Which mosaics to draw from, and where they are kept while in use."""

    #: Explicit tile indices, walked in this order.  null draws from every
    #: tile of the survey (inside the cone below, if one is given) in an order
    #: shuffled by ``run.seed``.
    indices: tuple[int, ...] | None = None
    #: Restrict to tiles whose centre lies in this cone.  All three or none.
    ra: float | None = None
    dec: float | None = None
    radius_deg: float | None = None
    #: Where the mosaics are downloaded.  null means ``$PSCRATCH/euclid_tiles``
    #: and an error if ``PSCRATCH`` is not set: a VIS tile is three 1.47 GB
    #: files and there is no sensible place to guess.
    cache_dir: str | None = None
    #: Leave the files there after the tile is done.
    keep: bool = False

    def __post_init__(self) -> None:
        if self.indices is not None:
            self.indices = tuple(int(t) for t in self.indices)
        cone = (self.ra, self.dec, self.radius_deg)
        if any(v is None for v in cone) and not all(v is None for v in cone):
            raise ValueError(
                f"tiles.ra, tiles.dec and tiles.radius_deg go together; got {cone}")

    def resolved_cache_dir(self) -> Path:
        if self.cache_dir is not None:
            return Path(os.path.expandvars(self.cache_dir)).expanduser()
        scratch = os.environ.get("PSCRATCH")
        if not scratch:
            raise RuntimeError(
                "tiles.cache_dir is null and $PSCRATCH is not set, so there is "
                "nowhere to put the mosaics (4.4 GB per wide tile). Set "
                "tiles.cache_dir in the config.")
        return Path(scratch) / "euclid_tiles"


@dataclass
class EuclidStamps:
    #: Mosaic pixels (0.1 arcsec) per side.
    native_size: int = 512
    patches_per_shard: int = 1024


@dataclass
class EuclidExtractionConfig:
    """One Euclid run, described completely."""

    out: str = "data/euclid_hosts"
    #: ``wide`` (about 1,900 deg^2 at survey depth, 32' tiles) or ``deep``
    #: (the deep fields, 17' tiles).  See ``euclid.archive.SURVEYS``.
    survey: str = "wide"
    tiles: Tiles = field(default_factory=Tiles)
    stamps: EuclidStamps = field(default_factory=EuclidStamps)
    run: Run = field(default_factory=Run)
    hosts: EuclidHostCuts = field(default_factory=EuclidHostCuts)
    patches: EuclidPatchCuts = field(default_factory=EuclidPatchCuts)

    _SECTIONS = {"tiles": Tiles, "stamps": EuclidStamps, "run": Run,
                 "hosts": EuclidHostCuts, "patches": EuclidPatchCuts}

    def __post_init__(self) -> None:
        from .archive import SURVEYS

        if self.survey not in SURVEYS:
            raise ValueError(
                f"survey must be one of {sorted(SURVEYS)}, got {self.survey!r}")

    @classmethod
    def load(cls, path: str | Path) -> "EuclidExtractionConfig":
        import yaml

        raw = yaml.safe_load(Path(path).read_text()) or {}
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(
                f"{path} has unknown key(s) {sorted(unknown)}; it may have "
                f"{sorted(known)}")
        sections = {name: _build(kind, raw.get(name) or {})
                    for name, kind in cls._SECTIONS.items()}
        scalars = {k: raw[k] for k in ("out", "survey") if k in raw}
        return cls(**scalars, **sections)

    def describe(self) -> str:
        t = self.tiles
        where = (f"tiles {list(t.indices)}" if t.indices is not None
                 else "every tile" if t.radius_deg is None
                 else f"tiles within {t.radius_deg} deg of ({t.ra}, {t.dec})")
        return (f"Euclid DR1 {self.survey} survey, VIS, {where}\n"
                f"host cuts:\n{self.hosts.describe()}")
