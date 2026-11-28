"""Euclid extraction: the tile-major walk end to end, on a tile made here.

No network.  The archive is three functions -- which tiles exist, which hosts
a tile holds, fetch its files -- and the walk is tested with those replaced by
a small mosaic written to disk in the real layout: ADU/s with ``MAGZERO``, an
RMS map holding 1e16 where there is no data, OR-combined VIS flags.  The HTTP
pieces are tested against fake sessions, since what they get wrong (a short
transfer, a job that errors) does not show up in a happy-path run.
"""

import json

import numpy as np
import pytest

from rubin_host_prior.config import BANDS, Config
from rubin_host_prior.data import ShardSet
from rubin_host_prior.data.dataset import usable_rows
from rubin_host_prior.euclid import archive
from rubin_host_prior.euclid.config import (EuclidExtractionConfig,
                                            EuclidHostCuts, EuclidPatchCuts,
                                            EuclidStamps, Tiles)
from rubin_host_prior.euclid.extract import Tile, extract_patches
from rubin_host_prior.euclid.quality import (VIS_FLAGS, fill_small_holes, gate,
                                             unknown_bits)
from rubin_host_prior.selection import Run

fits = pytest.importorskip("astropy.io.fits")
pd = pytest.importorskip("pandas")
pytest.importorskip("scipy")

SIDE = 900
SIZE = 128
MAGZERO = 24.5
TO_NJY = 10 ** ((31.4 - MAGZERO) / 2.5)
SKY = 0.004                      # ADU/s per pixel, as on a real wide tile
TILE = 102000001
CRVAL = (60.0, -45.0)
SCALE = 0.1 / 3600.0


def _bit(name):
    return 1 << VIS_FLAGS[name]


def _header():
    h = fits.Header()
    h["CTYPE1"], h["CTYPE2"] = "RA---TAN", "DEC--TAN"
    h["CUNIT1"], h["CUNIT2"] = "deg", "deg"
    h["CRVAL1"], h["CRVAL2"] = CRVAL
    h["CRPIX1"], h["CRPIX2"] = SIDE / 2, SIDE / 2
    h["CD1_1"], h["CD1_2"], h["CD2_1"], h["CD2_2"] = -SCALE, 0.0, 0.0, SCALE
    h["MAGZERO"] = MAGZERO
    h["BUNIT"] = "ADU/s"
    h["RESAMPT1"] = "BILINEAR"
    return h


def _sky(x, y):
    """Sky position of 0-based pixel (x, y), through the same header."""
    from astropy.wcs import WCS

    ra, dec = WCS(_header()).all_pix2world(x, y, 0)
    return float(ra), float(dec)


#: Hosts by 0-based pixel centre.  The last three are there to be rejected.
GOOD = [(200, 200), (450, 300), (300, 650), (700, 500)]
SATURATED = (600, 750)
EDGE = (30, 450)
LONE_HOLE = (205, 230)           # inside the first good host's stamp


def _write_tile(directory, rng):
    yy, xx = np.mgrid[:SIDE, :SIDE]
    image = rng.normal(0.0, SKY, (SIDE, SIDE))
    for x, y in GOOD + [SATURATED, EDGE]:
        image += 2.0 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 6.0 ** 2))
    rms = np.full((SIDE, SIDE), SKY)
    flags = np.zeros((SIDE, SIDE), dtype=np.int32)
    flags[rng.random((SIDE, SIDE)) < 0.2] |= _bit("COSMIC")
    flags[image > 5 * SKY] |= _bit("OBJECTS")

    # A saturated star beside one host: a flagged core with no data in it.
    sx, sy = SATURATED[0] + 30, SATURATED[1]
    core = (xx - sx) ** 2 + (yy - sy) ** 2 < 7 ** 2
    flags[core] |= _bit("SAT")
    hole = (xx - sx) ** 2 + (yy - sy) ** 2 < 4 ** 2
    image[hole], rms[hole] = 0.0, 1e16
    # And a lone pixel that took a cosmic ray in every exposure.
    image[LONE_HOLE[1], LONE_HOLE[0]] = 0.0
    rms[LONE_HOLE[1], LONE_HOLE[0]] = 1e16

    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for plane, data in (("image", image.astype(">f4")), ("rms", rms.astype(">f4")),
                        ("flag", flags)):
        paths[plane] = directory / f"{plane}.fits"
        fits.PrimaryHDU(data, header=_header()).writeto(paths[plane])
    return paths, image


def _hosts(points, first_id=1):
    rows = []
    for k, (x, y) in enumerate(points):
        ra, dec = _sky(x, y)
        rows.append({"object_id": first_id + k, "right_ascension": ra,
                     "declination": dec, "tile_index": TILE,
                     "flux_vis_sersic": 100.0, "point_like_prob": 0.0,
                     "det_quality_flag": 0})
    return pd.DataFrame(rows)


@pytest.fixture
def fake_archive(tmp_path, monkeypatch):
    """The three archive calls, answered from a tile written under tmp_path."""
    rng = np.random.default_rng(3)
    cache = tmp_path / "cache"
    state = {"hosts": _hosts(GOOD + [SATURATED, EDGE]), "downloads": 0,
             "cache": cache, "tiles": [TILE]}

    def tile_table(survey, session=None):
        return pd.DataFrame([{"tile_index": t, "ra": CRVAL[0], "dec": CRVAL[1],
                              "release_name": "DR1_R2", "zero_point": MAGZERO,
                              "image_file": "image.fits", "rms_file": "rms.fits",
                              "flag_file": "flag.fits"} for t in state["tiles"]])

    def fetch_tile(row, cache_dir, session=None):
        state["downloads"] += 1
        paths, state["image"] = _write_tile(
            cache_dir / str(int(row["tile_index"])), rng)
        return paths

    monkeypatch.setattr(archive, "tile_table", tile_table)
    monkeypatch.setattr(archive, "tile_hosts",
                        lambda tile, survey, cuts, session=None: state["hosts"])
    monkeypatch.setattr(archive, "fetch_tile", fetch_tile)
    monkeypatch.setattr(archive, "new_session", lambda: None)
    return state


def _config(tmp_path, state, **tiles):
    return EuclidExtractionConfig(
        out=str(tmp_path / "out"),
        tiles=Tiles(cache_dir=str(state["cache"]), **tiles),
        stamps=EuclidStamps(native_size=SIZE, patches_per_shard=3),
        run=Run(n_stamps=None, seed=0),
    )


# -- the walk ---------------------------------------------------------------


def test_the_walk_writes_centred_stamps_in_njy(tmp_path, fake_archive):
    summary = extract_patches(_config(tmp_path, fake_archive))

    assert summary["counts"]["stamps_accepted"] == len(GOOD)
    shards = ShardSet.from_dir(tmp_path / "out" / "shards")
    assert len(shards) == len(GOOD)
    assert shards.bands == ("vis",)
    assert shards.band_counts()["vis"] == len(GOOD)
    assert set(shards.meta["band_idx"]) == {BANDS.index("vis")}
    assert set(shards.meta["tract"]) == {TILE}
    np.testing.assert_allclose(shards.meta["pixel_scale"], 0.1, rtol=1e-4)
    # The RMS map's median, converted with the image's own zero point.
    np.testing.assert_allclose(shards.meta["sky_noise"], SKY * TO_NJY, rtol=1e-5)

    images = shards.load()
    for k in range(len(shards)):
        # The stamp is the tile's pixels at the recorded origin, times the
        # zero-point factor and nothing else.
        y0, x0 = int(shards.meta["y0"][k]), int(shards.meta["x0"][k])
        expected = fake_archive["image"][y0:y0 + SIZE, x0:x0 + SIZE] * TO_NJY
        same = expected != 0                 # the filled hole is the exception
        np.testing.assert_allclose(images[k][same], expected[same], rtol=1e-5)
        # And the host is in the middle of it.
        peak = np.unravel_index(np.argmax(images[k]), images[k].shape)
        assert abs(peak[0] - SIZE // 2) <= 2 and abs(peak[1] - SIZE // 2) <= 2


def test_every_attempt_is_in_the_manifest_with_its_reason(tmp_path, fake_archive):
    extract_patches(_config(tmp_path, fake_archive))
    man = pd.read_parquet(tmp_path / "out" / "manifest.parquet")

    assert len(man) == len(GOOD) + 2
    by_id = man.set_index("host_id")
    saturated, edge = len(GOOD) + 1, len(GOOD) + 2
    assert by_id.loc[edge, "reasons"] == "off_the_tile"
    reasons = by_id.loc[saturated, "reasons"]
    assert "SAT:" in reasons and "no_data:" in reasons
    assert (by_id.loc[list(range(1, len(GOOD) + 1)), "status"] == "accepted").all()
    # The OR-combined cosmic-ray plane is recorded and is not a reason.
    assert (man["diag_frac_COSMIC"].dropna() > 0.1).all()
    assert not man["reasons"].fillna("").str.contains("COSMIC").any()


def test_a_lone_hole_is_filled_and_a_saturated_core_is_not(tmp_path, fake_archive):
    extract_patches(_config(tmp_path, fake_archive))
    man = pd.read_parquet(tmp_path / "out" / "manifest.parquet").set_index("host_id")

    assert man.loc[1, "diag_n_filled"] == 1
    assert man.loc[1, "diag_frac_no_data"] == 0
    assert man.loc[len(GOOD) + 1, "diag_frac_no_data"] > 0
    images = ShardSet.from_dir(tmp_path / "out" / "shards").load()
    assert not (images == 0).any()


def test_the_loader_reads_the_set_with_its_manifest_cuts_on(tmp_path, fake_archive):
    """``usable_rows`` joins the manifest on (host_id, band name) and reads the
    saturation and interpolation fractions under Rubin's column names."""
    extract_patches(_config(tmp_path, fake_archive))
    shards = ShardSet.from_dir(tmp_path / "out" / "shards")
    config = Config()
    assert config.patch.max_frac_saturated is not None
    # One filled pixel of 128^2 is over the loader's interpolation limit at
    # this stamp size; lift it so the test is about the join.
    config.patch.max_frac_interpolated = 1.0
    assert len(usable_rows(shards, config)) == len(GOOD)


def test_the_tile_is_deleted_unless_kept(tmp_path, fake_archive):
    extract_patches(_config(tmp_path, fake_archive))
    assert not (fake_archive["cache"] / str(TILE)).exists()

    config = _config(tmp_path, fake_archive, keep=True)
    config.out = str(tmp_path / "kept")
    extract_patches(config)
    assert (fake_archive["cache"] / str(TILE) / "image.fits").exists()


def test_the_walk_stops_at_the_target_and_skips_empty_tiles(tmp_path, fake_archive):
    config = _config(tmp_path, fake_archive)
    config.run.n_stamps = 2
    assert extract_patches(config)["counts"]["stamps_accepted"] == 2

    fake_archive["hosts"] = fake_archive["hosts"].iloc[:0]
    fake_archive["downloads"] = 0
    config.out = str(tmp_path / "empty")
    summary = extract_patches(config)
    assert fake_archive["downloads"] == 0
    assert summary["counts"]["tiles_downloaded"] == 0


def test_a_host_in_two_tiles_is_cut_once(tmp_path, fake_archive):
    """Tiles overlap and each has its own catalogue, so a galaxy in the overlap
    is listed by both.  Here the second tile lists nothing else, and so is
    never downloaded."""
    fake_archive["tiles"] = [TILE, TILE + 1]
    fake_archive["hosts"] = _hosts(GOOD[:2])
    summary = extract_patches(_config(tmp_path, fake_archive))
    assert summary["counts"]["stamps_accepted"] == 2
    assert summary["counts"]["hosts_dropped_as_duplicates"] == 2
    assert fake_archive["downloads"] == 1


def test_positions_that_miss_their_galaxies_end_the_run(tmp_path, fake_archive):
    """A wrong pixel convention cuts sky without raising anything."""
    rng = np.random.default_rng(0)
    empty = [(int(x), int(y)) for x, y in rng.integers(100, 180, (25, 2))
             if (x - 200) ** 2 + (y - 200) ** 2 > 40 ** 2]
    fake_archive["hosts"] = _hosts(empty)
    config = _config(tmp_path, fake_archive)
    config.hosts.dedupe_radius_arcsec = 0.0
    with pytest.raises(RuntimeError, match="empty centre"):
        extract_patches(config)


def test_an_explicit_tile_that_is_not_usable_is_refused(tmp_path, fake_archive):
    with pytest.raises(ValueError, match="not usable"):
        extract_patches(_config(tmp_path, fake_archive, indices=[999]))


def test_a_truncated_plane_is_refused(tmp_path):
    paths, _ = _write_tile(tmp_path / "t", np.random.default_rng(0))
    data = paths["rms"].read_bytes()
    paths["rms"].write_bytes(data[:len(data) // 2])
    with pytest.raises(RuntimeError, match="Delete it"):
        Tile(paths)


# -- the gate ---------------------------------------------------------------


def _cuts(**kw):
    """Explicit tolerances, so these tests say what they assume."""
    base = dict(max_plane_fraction={"SAT": 0.001}, max_inner_plane_fraction={},
                inner_fraction=0.34, fill_holes_up_to=4, max_no_data=0.0,
                max_inner_no_data=0.0, max_variance_step=None,
                min_centre_sigma=None, max_peaks=None)
    base.update(kw)
    return EuclidPatchCuts(**base).gate_kwargs()


def _stamp(rng, n=64):
    return (rng.normal(0, 1, (n, n)).astype(np.float32),
            np.ones((n, n), np.float32), np.zeros((n, n), np.int32))


def test_small_holes_are_filled_from_their_neighbours_and_large_ones_left():
    image = np.full((20, 20), 5.0, np.float32)
    hole = np.zeros((20, 20), bool)
    hole[3, 3] = True                     # one pixel
    hole[10:12, 10:12] = True             # four
    hole[15:18, 2:5] = True               # nine: over the limit
    image[hole] = 0.0
    out, filled = fill_small_holes(image, hole, 4)

    assert filled.sum() == 5
    np.testing.assert_allclose(out[3, 3], 5.0)
    np.testing.assert_allclose(out[10:12, 10:12], 5.0)
    assert (out[15:18, 2:5] == 0).all() and not filled[15:18, 2:5].any()
    assert image[3, 3] == 0               # the input is not modified
    # Off, it fills nothing.
    assert not fill_small_holes(image, hole, 0)[1].any()


def test_the_gate_counts_only_what_the_fill_left():
    image, rms, flags = _stamp(np.random.default_rng(0))
    rms[5, 5] = 1e16
    image[5, 5] = 0.0
    out, reasons, diag = gate(image, rms, flags, **_cuts())
    assert not reasons and diag["n_filled"] == 1 and out[5, 5] != 0
    assert diag["sky_noise"] == 1.0       # the 1e16 does not reach the median

    rms[20:30, 20:30] = 1e16
    _, reasons, diag = gate(image, rms, flags, **_cuts())
    assert any(r.startswith("no_data") for r in reasons)
    assert diag["frac_no_data"] == pytest.approx(100 / 64 ** 2)


def test_the_gate_applies_plane_tolerances_by_name():
    image, rms, flags = _stamp(np.random.default_rng(0))
    flags[:8, :8] |= _bit("SAT")
    flags[::2] |= _bit("COSMIC")
    _, reasons, diag = gate(image, rms, flags, **_cuts())
    assert [r.split(":")[0] for r in reasons] == ["SAT"]
    assert diag["frac_COSMIC"] == 0.5
    assert diag["frac_SATURATED"] == diag["frac_SAT"] == pytest.approx(64 / 64 ** 2)
    # Loosened, the same stamp passes.
    loose = _cuts(max_plane_fraction={"SAT": 0.5})
    assert not gate(image, rms, flags, **loose)[1]


def test_the_gate_refuses_names_and_bits_it_does_not_know():
    image, rms, flags = _stamp(np.random.default_rng(0))
    with pytest.raises(ValueError, match="not VIS flag names"):
        gate(image, rms, flags, **_cuts(max_plane_fraction={"SATURATED": 0.1}))
    with pytest.raises(ValueError, match="real sources"):
        gate(image, rms, flags, **_cuts(max_plane_fraction={"OBJECTS": 0.1}))
    flags[0, 0] = 1 << 27
    assert unknown_bits(flags) == 1 << 27
    with pytest.raises(ValueError, match=r"bit\(s\) \[27\]"):
        gate(image, rms, flags, **_cuts())


# -- the catalogue ----------------------------------------------------------


def test_the_host_cuts_reach_the_adql():
    cuts = EuclidHostCuts(max_mag=20.0, min_mag=12.0, min_reff_arcsec=1.5,
                          max_reff_arcsec=40.0, max_sersic_index=None,
                          max_spurious_prob=0.3)
    q = archive.host_adql(7, "deep", cuts)
    assert "dr1.mer_catalogue_deep_survey" in q and "dr1.mer_morphology_deep_survey" in q
    assert "c.tile_index = 7" in q
    assert "c.flux_vis_sersic >= 36.3078" in q          # 20.0 mag in uJy
    assert "m.sersic_sersic_vis_radius >= 1.5" in q
    assert "m.sersic_sersic_vis_radius <= 40" in q
    assert "c.spurious_prob <= 0.3" in q
    assert "sersic_sersic_vis_index <=" not in q


def test_a_missing_point_like_probability_passes_and_quality_bits_do_not():
    table = pd.DataFrame({
        "point_like_prob": [0.0, np.nan, 0.9, 0.0, 0.0],
        "det_quality_flag": [0, 2, 0, 4, 2 | 128],
    })
    cuts = EuclidHostCuts(max_point_like_prob=0.5,
                          reject_quality=("saturated", "vis_star_mask"))
    assert list(archive.select_hosts(table, cuts)["det_quality_flag"]) == [0, 2]
    with pytest.raises(ValueError, match="unknown name"):
        EuclidHostCuts(reject_quality=("satureted",))


def test_one_mosaic_per_tile_takes_the_latest_release_and_drops_the_ambiguous():
    table = pd.DataFrame({
        "tile_index":   [1, 1, 2, 3, 3, 3],
        "release_name": ["DR1_R1", "DR1_R2", "DR1_R1", "DR1_R2", "DR1_R2", "DR1_R1"],
        "image_file":   ["a", "b", "c", "d", "e", "f"],
    })
    kept = archive.one_mosaic_per_tile(table)
    assert list(kept["tile_index"]) == [1, 2]
    assert list(kept["image_file"]) == ["b", "c"]


def test_tiles_in_cone_measures_on_the_sphere():
    table = pd.DataFrame({"ra": [60.0, 61.0, 60.0], "dec": [-45.0, -45.0, -46.5]})
    # One degree of RA at dec -45 is 0.71 deg on the sky.
    assert len(archive.tiles_in_cone(table, 60.0, -45.0, 0.8)) == 2


# -- the wire ---------------------------------------------------------------


class _Response:
    def __init__(self, status=200, text="", headers=None, body=b""):
        self.status_code, self.text, self.headers = status, text, headers or {}
        self._body = body

    def raise_for_status(self):
        assert self.status_code == 200

    def iter_content(self, chunk):
        yield self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_run_adql_follows_the_job_to_its_result(monkeypatch):
    monkeypatch.setattr(archive, "_POLL_SECONDS", 0.0)
    phases = iter(["QUEUED", "EXECUTING", "COMPLETED"])

    class Session:
        def post(self, url, **kw):
            assert url.endswith("/async") and kw["data"]["FORMAT"] == "csv"
            return _Response(303, headers={"Location": "https://tap/job/1"})

        def get(self, url, **kw):
            if url.endswith("/phase"):
                return _Response(text=next(phases))
            assert url == "https://tap/job/1/results/result"
            return _Response(text="tile_index,n\n5,2\n")

    table = archive.run_adql("SELECT 1", session=Session())
    assert table.to_dict("list") == {"tile_index": [5], "n": [2]}


def test_run_adql_reports_a_failed_job(monkeypatch):
    class Session:
        def post(self, url, **kw):
            return _Response(303, headers={"Location": "https://tap/job/1"})

        def get(self, url, **kw):
            return _Response(text="ERROR" if url.endswith("/phase")
                             else "no such column")

    with pytest.raises(RuntimeError, match="no such column"):
        archive.run_adql("SELECT nope", session=Session())


def test_download_reuses_a_complete_file_and_refuses_a_short_transfer(tmp_path):
    class Session:
        def __init__(self, body, length):
            self.body, self.length, self.calls = body, length, 0

        def get(self, url, **kw):
            self.calls += 1
            return _Response(headers={"Content-Length": str(self.length)},
                             body=self.body)

    dest = tmp_path / "t" / "plane.fits"
    assert archive.download("https://x/plane.fits", dest,
                            Session(b"abcdef", 6)).read_bytes() == b"abcdef"
    # A complete copy is not rewritten.
    archive.download("https://x/plane.fits", dest, Session(b"zzzzzz", 6))
    assert dest.read_bytes() == b"abcdef"
    # A transfer that stops early is tried again, and if it keeps stopping
    # leaves nothing that looks like a file.
    short = tmp_path / "t" / "short.fits"
    session = Session(b"abc", 6)
    with pytest.raises(RuntimeError, match="cut short"):
        archive.download("https://x/short.fits", short, session)
    assert session.calls == archive._ATTEMPTS
    assert not short.exists() and not list(short.parent.glob("*.part"))


# -- the config -------------------------------------------------------------


def test_the_config_refuses_what_it_does_not_recognise(tmp_path, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_text("survey: wide\nhosts:\n  max_magnitude: 20\n")
    with pytest.raises(ValueError, match="max_magnitude"):
        EuclidExtractionConfig.load(path)
    path.write_text("survey: medium\n")
    with pytest.raises(ValueError, match="survey must be one of"):
        EuclidExtractionConfig.load(path)
    path.write_text("tiles:\n  ra: 60.0\n")
    with pytest.raises(ValueError, match="go together"):
        EuclidExtractionConfig.load(path)

    monkeypatch.delenv("PSCRATCH", raising=False)
    with pytest.raises(RuntimeError, match="PSCRATCH"):
        Tiles().resolved_cache_dir()
    monkeypatch.setenv("PSCRATCH", "/scratch/me")
    assert str(Tiles().resolved_cache_dir()) == "/scratch/me/euclid_tiles"


def test_the_shipped_config_loads():
    from pathlib import Path

    shipped = Path(__file__).resolve().parent.parent / "euclid_extraction.yaml"
    config = EuclidExtractionConfig.load(shipped)
    assert config.patches.gate_kwargs()
    assert json.dumps(config.describe())
