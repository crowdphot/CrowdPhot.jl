"""A DS9 region file of the Gaia stars `crowdphot query` downloaded, moved to the images' epoch, to overplot on the
images and the joint fit's coadds.

    python 00_gaia_regions.py                       # writes figures/gaia_dr4.reg
    python 00_gaia_regions.py --epoch 61315.5       # another epoch (MJD, UTC)
    python 00_gaia_regions.py --run other_run --out figures/other.reg

Run it after `crowdphot query config.toml`. It takes the Gaia stars with a parallax and a proper motion and carries
them from Gaia's epoch (DR4's J2017.5, or DR3's J2016.0) to the images' epoch by their proper motion: by default the middle of the images'
times, halfway between the earliest and the latest image's middle (each image's middle halfway between its
`meta.exposure.start_time` and `end_time`), the time `register` refers its positions to. Parallax is left out: it
moves these stars by a few mas at most, against 54 mas per pixel of the joint fit's coadds. Each star is a circle of
0.25 arcsec, green where Gaia's astrometric fit is good (RUWE < 1.4), red where it is not (a binary or a blend, whose
Gaia position can be off). With the joint fit's catalogs there, it also reports how far the Gaia stars are from the
nearest source in them. Needs numpy, pyarrow, asdf, and asdf-astropy, and scipy for that check.

In DS9, `-regions load all figures/gaia_dr4.reg` loads it into every frame (see README.md).
"""
import argparse
import glob
import os
import tomllib

import asdf
import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
def gaia_catalog(run):
    """`crowdphot query`'s Gaia catalog of config.toml's reference: (the reference's name, its path, its epoch as an MJD)."""
    with open(os.path.join(HERE, "config.toml"), "rb") as f:
        (kind,) = tomllib.load(f)["astrometry"]["reference"]
    path = os.path.join(run, "query", kind, "catalog.parquet")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: run `crowdphot query config.toml` first")
    year = (pq.read_schema(path).metadata or {}).get(b"epoch")             # the Julian year (TCB) of the positions
    if year is None:
        raise SystemExit(f"{path} does not give its epoch (an older crowdphot wrote it): delete its folder and run `crowdphot query config.toml` again")
    return kind, path, 51544.5 + (float(year) - 2000) * 365.25            # MJD 51544.5 is J2000.0



def image_names(path):
    """The images of an image list, by file name, in order."""
    with open(path) as f:
        return [s for s in (line.strip() for line in f) if s and not s.startswith("#")]


def images_epoch(names, data_dir):
    """Halfway between the earliest and the latest image's middle time (MJD, UTC), as `register` defines it."""
    mids = []
    for n in names:
        with asdf.open(os.path.join(data_dir, os.path.basename(n)), lazy_load=True) as af:
            e = af["roman"]["meta"]["exposure"]
            mids.append((e["start_time"].utc.mjd + e["end_time"].utc.mjd) / 2)
    return (min(mids) + max(mids)) / 2


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default=os.path.join(HERE, "run"), help="the run folder (config.toml's run_dir; default: run/)")
    p.add_argument("--out", help="the region file (default: figures/<reference>.reg, figures/gaia_dr4.reg for DR4)")
    p.add_argument("--epoch", type=float, help="the epoch to move the stars to (MJD, UTC; default: the images')")
    p.add_argument("--radius", type=float, default=0.25, help="each circle's radius (arcsec; default 0.25)")
    a = p.parse_args()

    kind, path, gaia_epoch = gaia_catalog(a.run)          # the epoch's TCB - UTC difference is far below what this draws
    a.out = a.out or os.path.join(HERE, "figures", f"{kind}.reg")
    t = pq.read_table(path,
                      columns=["source_id", "ra", "dec", "parallax", "pmra", "pmdec", "phot_g_mean_mag", "ruwe"])
    g = {c: t[c].to_numpy(zero_copy_only=False) for c in t.column_names}
    keep = np.isfinite(g["parallax"]) & np.isfinite(g["pmra"]) & np.isfinite(g["pmdec"])
    epoch = a.epoch if a.epoch is not None else images_epoch(image_names(os.path.join(HERE, "images.txt")), os.path.join(HERE, "data"))
    dt = (epoch - gaia_epoch) / 365.25                                        # years
    dec = g["dec"][keep] + g["pmdec"][keep] * dt / 3.6e6                          # mas/yr * yr -> deg
    ra = g["ra"][keep] + g["pmra"][keep] * dt / 3.6e6 / np.cos(np.radians(dec))  # pmra is pm_ra * cos(dec)
    ruwe = g["ruwe"][keep]; gmag = g["phot_g_mean_mag"][keep]; sid = g["source_id"][keep]

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        f.write(f"# Region file format: DS9\n# {kind} stars with parallax and proper motion, moved by their proper motion from "
                f"MJD {gaia_epoch:.3f} to MJD {epoch:.4f} ({dt:.3f} yr); green: RUWE < 1.4, red: RUWE >= 1.4\n")
        f.write('global color=green width=1 font="helvetica 9 normal roman" select=0 edit=0 move=0 delete=1 include=1 source=1\nfk5\n')
        for x, y, ru, gm, s in zip(ra, dec, ruwe, gmag, sid):
            color = "" if ru < 1.4 else " color=red"
            f.write(f'circle({x:.8f},{y:.8f},{a.radius}") # tag={{gaia}}{color} text={{}} {kind}={s} g={gm:.2f} ruwe={ru:.2f}\n')
    print(f"{keep.sum()} of {len(keep)} Gaia stars (with parallax and proper motion) moved {dt:.3f} yr to MJD {epoch:.4f}; "
          f"{int((ruwe >= 1.4).sum())} with RUWE >= 1.4; wrote {a.out}")

    # where the joint fit's catalog has them: the nearest source to each Gaia star with good astrometry
    files = sorted(glob.glob(os.path.join(a.run, "photometry", "joint", "cells", "*", "catalog.parquet")))
    if files:
        c = pq.ParquetDataset(files).read(columns=["ra", "dec"])
        cr, cd = c["ra"].to_numpy(), c["dec"].to_numpy()
        d0 = np.radians(np.median(cd))
        xyz = lambda r, d: np.c_[np.cos(np.radians(d)) * np.cos(np.radians(r)), np.cos(np.radians(d)) * np.sin(np.radians(r)), np.sin(np.radians(d))]
        from scipy.spatial import cKDTree
        good = ruwe < 1.4
        dist, k = cKDTree(xyz(cr, cd)).query(xyz(ra[good], dec[good]), distance_upper_bound=np.radians(0.2 / 3600))
        m = np.isfinite(dist)
        dra = (cr[k[m]] - ra[good][m]) * np.cos(d0) * 3.6e6; ddec = (cd[k[m]] - dec[good][m]) * 3.6e6      # mas
        print(f"the joint catalog has a source within 0.2 arcsec of {m.sum()} of the {good.sum()} good Gaia stars: "
              f"median offset (ra cos dec, dec) ({np.median(dra):+.1f}, {np.median(ddec):+.1f}) mas, "
              f"spread {1.4826 * np.median(np.abs(dra - np.median(dra))):.1f} x {1.4826 * np.median(np.abs(ddec - np.median(ddec))):.1f} mas")


if __name__ == "__main__":
    main()
