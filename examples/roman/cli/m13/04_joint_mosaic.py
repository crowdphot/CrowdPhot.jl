"""Mosaics of `crowdphot photometry joint`'s cell coadds: each band's coadds, cell by cell, reprojected onto one frame.

    python 04_joint_mosaic.py                        # every band, every coadd quantity the cells hold
    python 04_joint_mosaic.py --bands F146 F213      # some bands
    python 04_joint_mosaic.py --quantities data      # some quantities (the HDUs of each coadd_<band>.fits)
    # take results from another run folder, write the mosaics to another folder
    python 04_joint_mosaic.py --run other_run --out other_mosaic

Run it after `crowdphot photometry joint config.toml`, with coadd products in config.toml. Each cell's coadd covers
only the cell's core, so neighboring cells' coadds meet without overlapping. They are joined with `reproject_exact`,
which computes each output pixel from the exact overlap of the input pixels with it, and so needs no border around a
cell: interpolating methods (`reproject_interp`, `reproject_adaptive`) leave a seam a few pixels wide where cells
meet. The mosaic's frame is a tangent plane with north up, at the cells' pixel scale, covering every cell; a pixel's
value is the average of the cells' pixels it overlaps (with no resampling of scale, the value per pixel is kept). Cells
in different projection regions are joined the same way. A mosaic pixel that overlaps a cell's NaN pixel (one no image
covers) is NaN, so the flux of its other part is left out. Each band and quantity takes about 4 minutes on one core.

Only signal quantities (data, model, residual, background) are joined: averaging pixels doesn't propagate an
uncertainty (rms) or a count (weight, nimg). Needs numpy, astropy, and reproject. Writes <out>/coadd_<band>.fits (default
mosaic/), one HDU per quantity.
"""
import argparse
import glob
import os
import time

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from reproject import reproject_exact
from reproject.mosaicking import find_optimal_celestial_wcs, reproject_and_coadd

HERE = os.path.dirname(os.path.abspath(__file__))
# the coadd quantities averaging joins correctly; uncertainties and counts (rms, weight, nimg) need their own propagation
SIGNAL = ("data", "model", "residual", "background")


def cell_files(run, band):
    """Each cell's coadd file for `band`: a cell no image of the band reaches has none."""
    return sorted(glob.glob(os.path.join(run, "photometry", "joint", "cells", "*", f"coadd_{band}.fits")))


def mosaic(files, quantities):
    """The quantities of the cells' coadd files reprojected onto one frame: (header, {quantity: array})."""
    hdus = {q: [] for q in quantities}
    for f in files:
        with fits.open(f) as h:
            for q in quantities:
                hdus[q].append((h[q].data.astype(np.float64), WCS(h[q].header)))
    first = hdus[quantities[0]]
    scale = np.sqrt(abs(np.linalg.det(first[0][1].pixel_scale_matrix)))        # degrees per pixel
    wcs, shape = find_optimal_celestial_wcs(first, resolution=scale * u.deg)
    out = {}
    for q in quantities:
        t = time.time()
        out[q], footprint = reproject_and_coadd(hdus[q], wcs, shape_out=shape, reproject_function=reproject_exact, combine_function="mean")
        out[q][footprint == 0] = np.nan        # no cell's data there (reproject_and_coadd leaves 0)
        print(f"  {q}: {shape[0]} x {shape[1]} px in {time.time() - t:.0f} s")
    return wcs.to_header(), out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default=os.path.join(HERE, "run"), help="the run folder (config.toml's run_dir; default: run/)")
    p.add_argument("--out", default=os.path.join(HERE, "mosaic"), help="the folder to write the mosaics in (default: mosaic/)")
    p.add_argument("--bands", nargs="+", help="the bands (default: every band with a coadd)")
    p.add_argument("--quantities", nargs="+", help=f"the coadd quantities (default: those of {', '.join(SIGNAL)} in the files)")
    a = p.parse_args()
    found = sorted({os.path.basename(f)[len("coadd_"):-len(".fits")]
                   for f in glob.glob(os.path.join(a.run, "photometry", "joint", "cells", "*", "coadd_*.fits"))})
    if not found:
        raise SystemExit(f"no cell coadds under {a.run}: run `crowdphot photometry joint config.toml` with coadd products")
    os.makedirs(a.out, exist_ok=True)
    for band in a.bands or found:
        files = cell_files(a.run, band)
        if not files:
            print(f"{band}: no cell has a coadd in this band")
            continue
        with fits.open(files[0]) as h:
            quantities = [x.name.lower() for x in h if x.name.lower() in SIGNAL]
        if a.quantities:
            other = [q for q in a.quantities if q not in SIGNAL]
            if other:
                raise SystemExit(f"{', '.join(other)}: this script averages pixels, which joins signal but not uncertainties or counts; "
                                 f"choose from {', '.join(SIGNAL)}")
            quantities = a.quantities
        print(f"{band}: {len(files)} cells, {', '.join(quantities)}")
        header, arrays = mosaic(files, quantities)
        hl = fits.HDUList([fits.PrimaryHDU(arrays[quantities[0]].astype(np.float32), header=header)] +
                          [fits.ImageHDU(arrays[q].astype(np.float32), header=header) for q in quantities[1:]])
        for x, q in zip(hl, quantities):
            x.name = q
        path = os.path.join(a.out, f"coadd_{band}.fits")
        hl.writeto(path, overwrite=True)
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
