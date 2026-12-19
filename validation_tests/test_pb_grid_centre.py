import astropy.units as u
import numpy as np
import pytest
import torch
from astropy.coordinates import SkyCoord
from astropy.io import fits

from ivis.io import DataProcessor
from ivis.models.operators.beam import backward_beam

torch.set_num_threads(1)

TARGET_PIX = 7.0  # arcsec
PHASE_CENTRE_PIX = (230.0, 290.0)  # 0-based (x, y) on the target grid, away from its CRPIX


def write_beam(path, centre, pix_arcsec, n, crpix):
    """Gaussian primary beam (1 deg FWHM) with CRVAL at the phase centre."""
    yy, xx = np.mgrid[0:n, 0:n].astype(float)
    sigma = 3600.0 / 2.3548 / pix_arcsec
    pb = np.exp(-0.5 * (((xx - (crpix - 1)) / sigma) ** 2
                        + ((yy - (crpix - 1)) / sigma) ** 2)).astype(np.float32)
    hdr = fits.Header()
    hdr["CTYPE1"], hdr["CTYPE2"] = "RA---SIN", "DEC--SIN"
    hdr["CRVAL1"], hdr["CRVAL2"] = centre.ra.deg, centre.dec.deg
    hdr["CRPIX1"] = hdr["CRPIX2"] = crpix
    hdr["CDELT1"], hdr["CDELT2"] = -pix_arcsec / 3600.0, pix_arcsec / 3600.0
    fits.writeto(path, pb, hdr)


def peak(img):
    """Sub-pixel (x, y) of the maximum, 0-based, by a parabola in each axis."""
    iy, ix = np.unravel_index(np.argmax(img), img.shape)
    cx = img[iy, ix - 1:ix + 2]
    cy = img[iy - 1:iy + 2, ix]
    return [i + 0.5 * (c[0] - c[2]) / (c[0] - 2 * c[1] + c[2]) for i, c in ((ix, cx), (iy, cy))]


@pytest.mark.parametrize("beam_pix, beam_n, beam_crpix", [
    (4 * TARGET_PIX, 64, 32.5),  # beam regridded to the target pixel, even grid (256)
    (3 * TARGET_PIX, 65, 33.0),  # beam regridded to the target pixel, odd grid (195)
    (TARGET_PIX, 256, 129.0),    # beam already on the target pixel, its own CRPIX kept
])
def test_source_at_phase_centre_lands_on_phase_centre(tmp_path, beam_pix, beam_n, beam_crpix):
    beams, out = tmp_path / "beams", tmp_path / "out"
    beams.mkdir()
    out.mkdir()
    dp = DataProcessor(str(tmp_path), str(beams), str(tmp_path), str(out))
    hdr, wcs = dp.make_imaging_header(SkyCoord(75.0 * u.deg, -70.0 * u.deg),
                                      fov_deg=1.0, pix_arcsec=TARGET_PIX)
    shape = (hdr["NAXIS2"], hdr["NAXIS1"])
    xp, yp = PHASE_CENTRE_PIX
    write_beam(beams / "BEAM_000.fits", wcs.pixel_to_world(xp, yp), beam_pix, beam_n, beam_crpix)
    dp.compute_pb_and_grid(hdr, fitsname_pb="pb.fits", fitsname_grid="grid.fits")
    pb = np.asarray(fits.getdata(out / "pb.fits"), np.float32)[0]
    grid = np.asarray(fits.getdata(out / "grid.fits"), np.float32)[0]

    # A point source at the phase centre has visibility 1 at every (u, v).
    rng = np.random.default_rng(0)
    r = 1500.0 * np.sqrt(rng.random(5000))
    t = 2 * np.pi * rng.random(5000)
    uu, vv = (r * np.cos(t)).astype(np.float32), (r * np.sin(t)).astype(np.float32)
    vis = torch.ones(uu.size, dtype=torch.complex64)
    dirty = backward_beam(vis, pb, grid, uu, vv, np.zeros_like(uu), TARGET_PIX,
                          shape, "cpu", {}).real.numpy()

    x, y = peak(dirty)
    print(f"beam {beam_pix:g}\" n={beam_n} -> pb grid {pb.shape}: offset "
          f"dx={x - xp:+.3f} dy={y - yp:+.3f} target pixels")
    assert abs(x - xp) < 0.1 and abs(y - yp) < 0.1
