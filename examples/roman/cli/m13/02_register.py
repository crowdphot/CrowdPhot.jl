"""Figures of `crowdphot register`: one astrometric solution for all the images, on each other and on Gaia.

    python 02_register.py
    python 02_register.py --run other_run --out figures/other.pdf    # another run folder (run_dir), another file

Run it after `crowdphot register config.toml`. Writes figures/register.pdf, five pages:

1. Per image, by band: the detections in the solve and those matched to Gaia, the scatter against the star's other
   detections with the fitted error floor, the band check, and the photometric offset.
2. Relative astrometry against S/N: each detection minus the mean of its star's other detections, by band, with the
   scatter in S/N bins and the error the solve gives the detections.
3. The same residuals in detail, per band: their 2-D distributions in three S/N ranges, each image's offset per S/N
   bin, and the offset against the sub-pixel phase, with the pixel-phase correction photometry image removed (dashed)
   and register's check of what is left.
4. The same residuals across the detector: the median per cell, as arrows. Structure that remains is distortion the
   maps don't model.
5. Against Gaia (DR4, or DR3 if the run has that), before and after register: the Gaia-matched detections through photometry image's maps (each
   fitted to Gaia alone) and through register's, each through the image's WCS, minus Gaia at the image's epoch: per
   image the scatter and the median offset.

Needs numpy, matplotlib, pandas, pyarrow, asdf, asdf-astropy, gwcs, and lz4 (Python 3.11 or later, for tomllib).
"""
import argparse
import os
import sys
import tomllib

import asdf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, "run")                 # config.toml's run_dir; --run sets another
REG = os.path.join(RUN, "register")
SNR_MIN = 50.0          # the detections pages 3 and 4 use: well measured, so the maps' errors show above the noise
DETECTOR_PX = 4088      # a WFI detector's pixels on a side; positions are 0-based, so it spans -0.5 to 4087.5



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

def detector_grid(cell):
    """The detector split into cells of about `cell` px: its lower edge, its upper edge, the number of cells per side,
    and their exact size. The grid is the detector's, not the data's, so a detection a fraction of a pixel past the
    edge (a star centered on it) is counted in the edge cell rather than starting a row of its own."""
    lo, hi = -0.5, DETECTOR_PX - 0.5
    n = max(1, round((hi - lo) / cell))
    return lo, hi, n, (hi - lo) / n


def band_order(bands):
    """Bands in wavelength order (Roman's names carry it: F087 before F146)."""
    return sorted(set(bands), key=lambda b: int("".join(c for c in b if c.isdigit()) or 0))


def clipped_rms(a, k=3.0, iters=5):
    """The rms of `a` about 0 after clipping at `k` times itself, repeatedly: the scatter without the outliers."""
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    for _ in range(iters):
        if a.size == 0:
            return np.nan
        r = np.sqrt(np.mean(a**2))
        a = a[np.abs(a) <= k * r]
    return np.sqrt(np.mean(a**2)) if a.size else np.nan


def per_image_axis(ax, imgs, order):
    """Images along x, sorted by band, with the band boundaries dashed and the bands named."""
    ax.set_xlim(-0.5, len(imgs) - 0.5)
    for b in order[1:]:
        ax.axvline(imgs.index[imgs.band == b][0] - 0.5, color="gray", ls="--", lw=0.8)
    for b in order:
        i = imgs.index[imgs.band == b]
        ax.text((i[0] + i[-1]) / 2, 1.0, b, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("image (sorted by band, then name)")


def page_images(pdf, imgs, order):
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    x = imgs.index
    ax = axs[0, 0]
    ax.plot(x, imgs.n_det, "o", label="detections in the solve")
    ax.plot(x, imgs.n_ref, "s", label="matched to Gaia")
    ax.set_yscale("log"); ax.set_ylabel("detections"); ax.legend(fontsize=8)
    ax = axs[0, 1]
    ax.plot(x, imgs.rms_int_x, "o", label="rms against the star's other detections, x")
    ax.plot(x, imgs.rms_int_y, "o", label="... y")
    ax.plot(x, imgs.floor, "k_", ms=12, label="fitted error floor")
    ax.set_ylabel("mpx"); ax.legend(fontsize=8)
    ax = axs[1, 0]
    ax.plot(x, imgs.band_x, "o", label="x")
    ax.plot(x, imgs.band_y, "o", label="y")
    ax.set_ylabel("band alone minus all bands, rms (mpx)"); ax.legend(fontsize=8)
    ax.set_title("band check: each band solved alone, against the solve over every band", fontsize=10, pad=16)
    ax = axs[1, 1]
    ax.errorbar(x, imgs.dmag, yerr=imgs.dmag_err, fmt="o")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_ylabel("dmag (mmag, positive is fainter)")
    ax.set_title("each image's photometric offset from the others in its band", fontsize=10, pad=16)
    for ax in axs.flat:
        per_image_axis(ax, imgs, order)
    fig.suptitle(f"register: per-image statistics ({len(imgs)} images)")
    pdf.savefig(fig); plt.close(fig)


def page_relative(pdf, m, order):
    fig, axs = plt.subplots(1, len(order), figsize=(4 * len(order), 4.6), sharey=True, constrained_layout=True)
    axs = np.atleast_1d(axs)
    edges = np.logspace(np.log10(max(m.snr.min(), 5)), np.log10(m.snr.max()), 12)
    for ax, b in zip(axs, order):
        d = m[m.band == b]
        # the detections' density (both axes together), on a log scale: there are far too many to show one by one
        hb = ax.hexbin(np.concatenate([d.snr, d.snr]), 1e3 * np.concatenate([d.dx_int, d.dy_int]), xscale="log", gridsize=(40, 30),
                       extent=(np.log10(edges[0]), np.log10(edges[-1]), -60, 60), bins="log", cmap="Greys", mincnt=1, rasterized=True)
        mid, rx, ry, st = [], [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            q = d[(d.snr >= lo) & (d.snr < hi)]
            if len(q) >= 20:
                mid.append(np.sqrt(lo * hi)); rx.append(1e3 * clipped_rms(q.dx_int)); ry.append(1e3 * clipped_rms(q.dy_int))
                st.append(1e3 * np.median(q.sigma_total))
        ax.plot(mid, rx, "C0-o", ms=3, label="rms, x")
        ax.plot(mid, ry, "C1-o", ms=3, label="rms, y")
        ax.plot(mid, st, "--", color="C3", lw=1.8, label="the solve's error (median)")
        ax.set_xlabel("S/N"); ax.set_title(f"{b}: {len(d)} detections", fontsize=10); ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(-60, 60)
    fig.colorbar(hb, ax=axs[-1], label="detections per bin")
    axs[0].set_ylabel("detection minus the star's other detections (mpx)")
    axs[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("register: relative astrometry (used detections)")
    pdf.savefig(fig); plt.close(fig)


def clipped_stats(d, clip=3.0):
    """Mean, rms and count of the rows of `d` (n x 2) within `clip` robust sigmas of the median on both axes, clipped
    until nothing changes."""
    keep = np.ones(len(d), bool)
    for _ in range(10):
        med = np.median(d[keep], axis=0); s = 1.4826 * np.median(np.abs(d[keep] - med), axis=0)
        new = np.all(np.abs(d - med) <= clip * s, axis=1)
        if np.array_equal(new, keep):
            break
        keep = new
    dk = d[keep]
    return dk.mean(axis=0), dk.std(axis=0), len(dk)


def harmonics(c, phi):
    """A pixel-phase bias's value at phases `phi` along one axis: sum over k of c[2k-2] sin 2 pi k phi + c[2k-1] cos 2 pi k phi."""
    c = np.asarray(c)
    return sum(c[2 * k] * np.sin(2 * np.pi * (k + 1) * phi) + c[2 * k + 1] * np.cos(2 * np.pi * (k + 1) * phi) for k in range(len(c) // 2))


def phase_corrections(imgs):
    """Per band: the pixel-phase correction photometry image applied, as functions of phase along y and x (px), the mean
    over the band's images (an image without a correction counts as none); how many images had one and with how many
    harmonics; and register's check of what is left (its record's `phase.<band>`, or None)."""
    reg = {}
    f = os.path.join(REG, "record.toml")
    if os.path.isfile(f):
        with open(f, "rb") as fh:
            reg = tomllib.load(fh).get("register", {}).get("phase", {})
    out = {}
    for b, g in imgs.groupby("band"):
        cys, cxs, terms = [], [], []
        for name in g.image:
            with open(os.path.join(RUN, "photometry", "image", name, "record.toml"), "rb") as fh:
                ph = tomllib.load(fh).get("astrometry", {}).get("phase", {})
            if ph.get("applied"):
                cys.append(ph["cy"]); cxs.append(ph["cx"]); terms.append(ph["terms"])
        n = len(g)
        mean = lambda cs, n=n: (lambda phi: sum(harmonics(c, phi) for c in cs) / n)    # n bound now: the band's own count
        out[b] = dict(y=mean(cys), x=mean(cxs), applied=len(terms), n=n, terms=terms, check=reg.get(b))
    return out


def page_distributions(pdf, m, imgs, order):
    """The WFC3/IR examples' layout: per band, the (δx, δy) distributions in three S/N ranges, each image's offset per
    S/N bin, and the offset against the sub-pixel phase."""
    sbins = ((SNR_MIN, 150.0), (150.0, 400.0), (400.0, np.inf))
    edges = np.array([SNR_MIN, 100, 200, 400, 800, np.inf])
    xc = np.array([1.4 * edges[i] if np.isinf(edges[i + 1]) else np.sqrt(edges[i] * edges[i + 1]) for i in range(len(edges) - 1)])
    floor = dict(zip(imgs.image, imgs.floor))
    corr = phase_corrections(imgs)
    sn = lambda lo, hi: f"S/N ≥ {lo:g}" if np.isinf(hi) else f"S/N {lo:g}-{hi:g}"
    fig, axs = plt.subplots(6, len(order), figsize=(4.4 * len(order), 24), constrained_layout=True, squeeze=False)
    for k, b in enumerate(order):
        d = m[(m.band == b) & (m.snr >= SNR_MIN) & np.isfinite(m.dx_int)]
        dx, dy, snr = 1e3 * d.dx_int.values, 1e3 * d.dy_int.values, d.snr.values
        lim = float(np.clip(10 * np.ceil(5 * 1.4826 * np.median(np.abs(dy - np.median(dy))) / 10), 30, 300))
        for row, (lo, hi) in enumerate(sbins):
            ax = axs[row, k]
            i = (snr >= lo) & (snr < hi)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
            ax.set_xlabel("δx (mpx)"); k == 0 and ax.set_ylabel("δy (mpx)")
            if i.sum() < 10:
                ax.set_title(f"{b}, {sn(lo, hi)}: too few detections", fontsize=9); continue
            ax.hist2d(dx[i], dy[i], bins=60, range=[[-lim, lim], [-lim, lim]], norm=LogNorm(), cmap="viridis", cmin=1, rasterized=True)
            ax.axhline(0, color="gray", ls=":", lw=0.8); ax.axvline(0, color="gray", ls=":", lw=0.8)
            mean, rms, n = clipped_stats(np.column_stack([dx[i], dy[i]]))
            ax.plot(mean[0], mean[1], "r+", ms=12, mew=2)
            sq = 1e3 * d.sigma.values[i]
            fl = np.array([floor[x] for x in d.image.values[i]])
            sm = np.sqrt(sq**2 + fl**2)
            ax.set_title(f"{b}, {sn(lo, hi)}: N {n}\nclipped rms (δy, δx) ({rms[1]:.1f}, {rms[0]:.1f}) mpx\n"
                         f"median quoted σ {np.median(sq):.1f}, floor {np.median(fl):.1f}; total {np.median(sm):.1f} mpx", fontsize=9)
        # each image's median offset per S/N bin minus the band's mean: offsets that depend on brightness spread the lines
        ims = np.unique(d.image.values)
        for row, v, lab in ((3, dy, "δy"), (4, dx, "δx")):
            M = np.full((len(ims), len(edges) - 1), np.nan)
            for a, im in enumerate(ims):
                for q in range(len(edges) - 1):
                    j = (d.image.values == im) & (snr >= edges[q]) & (snr < edges[q + 1])
                    if j.sum() >= 20:
                        M[a, q] = np.median(v[j])
            M -= np.nanmean(M, axis=0)
            spread = np.sqrt(np.nanmean(M**2, axis=0))
            ax = axs[row, k]
            for a in range(len(ims)):
                ax.plot(xc, M[a], color="k", alpha=0.4, lw=0.8)
            ax.axhline(0, color="r", ls=":")
            ax.set_xscale("log"); ax.set_xlabel("S/N"); ax.xaxis.set_minor_formatter(NullFormatter()); k == 0 and ax.set_ylabel(f"image median {lab} - band mean (mpx)")
            ax.set_title(f"{lab}: rms over images per S/N bin " + " / ".join(f"{x:.1f}" for x in spread), fontsize=9)
        ax = axs[5, k]
        pe = np.linspace(-0.5, 0.5, 9); pc = (pe[:-1] + pe[1:]) / 2
        cb = corr[b]; fine = np.linspace(-0.5, 0.5, 101)
        for v, pos, lab, col, a in ((dy, d.y.values, "δy vs y phase", "royalblue", "y"), (dx, d.x.values, "δx vs x phase", "darkorange", "x")):
            ph = pos - np.round(pos)
            med = [np.median(v[(ph >= pe[q]) & (ph < pe[q + 1])]) if ((ph >= pe[q]) & (ph < pe[q + 1])).sum() >= 20 else np.nan for q in range(8)]
            ax.plot(pc, med, "o-", color=col, label=lab, ms=4)
            if cb["applied"]:
                ax.plot(fine, 1e3 * cb[a](fine), "--", color=col, lw=1, label=f"removed by photometry image ({a})")
        ax.axhline(0, color="gray", ls=":")
        ax.set_xlabel("sub-pixel phase (px)"); k == 0 and ax.set_ylabel("median offset (mpx)")
        ks = sorted(set(cb["terms"]))           # the harmonics each corrected image kept: one count, or how many images kept each
        hk = ("" if not ks else f", {ks[0]} harmonic{'s' if ks[0] > 1 else ''}" if len(ks) == 1 else
              " (" + ", ".join(f"{cb['terms'].count(t)} with {t}" + (f" harmonic{'s' if t > 1 else ''}" if i == 0 else "")
                               for i, t in enumerate(sorted(ks, key=lambda t: -cb["terms"].count(t)))) + ")")
        chk = cb["check"]
        chk = "" if chk is None else f"\nleft (register's check): rms {chk['rms_y']:.1f}, {chk['rms_x']:.1f} mpx (y, x)" + ("" if chk["terms"] else ", not significant")
        ax.set_title(f"{b}: by phase along the same axis\ncorrected in {cb['applied']} of {cb['n']} images{hk}{chk}", fontsize=9)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("register: relative astrometry, each detection minus the mean of its star's other detections (used detections, image px)", fontsize=13)
    fig.text(0.5, -0.01, f"Rows 1-3: each used detection (S/N ≥ {SNR_MIN:.0f}) minus the weighted mean of its star's other used detections, in its "
             "image's pixels, by S/N (2-D histogram, log counts; red cross: the 3σ-clipped mean). The quoted σ is the catalog's\nposition error for "
             "the one detection (rms of the axes); the floor is its image's fitted floor (one per image; the median over the detections shown, so it "
             "follows which images fill the range); the total\nadds the two in quadrature, the error model's per-detection error. For a correct "
             "error model the clipped rms is a little above it. Rows 4-5: each image's median offset per S/N bin (at least 20 detections) "
             "minus the band's mean, one line per image.\nRow 6: the median offset in 8 bins of the detection's sub-pixel phase along the same "
             "axis (solid), after photometry image's pixel-phase correction; dashed, the correction it removed, the mean over the band's images "
             "(an image without one counts as zero).\nThe titles give how many images it corrected and register's check of the bias left "
             "(its rms over phase). 1 mpx = 0.11 mas.", ha="center", va="top", fontsize=10)
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def page_detector(pdf, m, order, cell=256):
    d0 = m[m.snr >= SNR_MIN]
    lo, hi, n, cell = detector_grid(cell)
    fig, axs = plt.subplots(1, len(order), figsize=(4 * len(order), 4.8), constrained_layout=True)
    axs = np.atleast_1d(axs)
    scale = 200.0     # plot px per mpx
    for ax, b in zip(axs, order):
        d = d0[d0.band == b]
        iy = np.clip(((d.y - lo) // cell).astype(int), 0, n - 1); ix = np.clip(((d.x - lo) // cell).astype(int), 0, n - 1)
        g = pd.DataFrame({"iy": iy, "ix": ix, "dx": 1e3 * d.dx_int, "dy": 1e3 * d.dy_int})
        med = g.groupby(["iy", "ix"]).agg(dx=("dx", "median"), dy=("dy", "median"), k=("dx", "size"))
        med = med[med.k >= 10].reset_index()
        cx, cy = lo + (med.ix + 0.5) * cell, lo + (med.iy + 0.5) * cell
        size = np.hypot(med.dx, med.dy)
        q = ax.quiver(cx, cy, med.dx * scale, med.dy * scale, size, angles="xy", scale_units="xy", scale=1, cmap="viridis", width=0.006)
        ax.quiver([lo + 0.1 * (hi - lo)], [hi - 0.08 * (hi - lo)], [1.0 * scale], [0], color="red", angles="xy", scale_units="xy", scale=1, width=0.006)
        ax.text(lo + 0.1 * (hi - lo), hi - 0.04 * (hi - lo), "1 mpx", color="red", fontsize=8)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(f"{b}: largest cell {size.max():.2f} mpx" if len(size) else b, fontsize=10)
        ax.set_xlabel("x (px)")
        fig.colorbar(q, ax=ax, shrink=0.7, label="mpx")
    axs[0].set_ylabel("y (px)")
    fig.suptitle(f"register: relative residuals across the detector, median per {cell:.0f} px cell (S/N ≥ {SNR_MIN:.0f})")
    pdf.savefig(fig); plt.close(fig)


def read_map(path):
    """An astrometric correction (`astrometry.toml`): a function of pixel (y, x), in the file's pixel origin, giving the
    offsets (δy, δx) added to them before the WCS is applied."""
    with open(path, "rb") as f:
        t = tomllib.load(f)
    terms = np.array(t["terms"]); cy, cx = np.array(t["cy"]), np.array(t["cx"])
    def offsets(y, x):
        u, v = (np.asarray(y) - t["y0"]) / t["h"], (np.asarray(x) - t["x0"]) / t["h"]
        p = np.stack([u**i * v**j for i, j in terms])
        return cy @ p, cx @ p
    return offsets, t["pixel_origin"]


def image_files():
    """Each image's file, by name, from images.txt and config.toml's data_dir ("data")."""
    with open(os.path.join(HERE, "images.txt")) as f:
        lines = [s for s in (line.strip() for line in f) if s and not s.startswith("#")]
    return {os.path.splitext(os.path.basename(s))[0]: os.path.join(HERE, "data", s.lstrip("/")) for s in lines}


def sky(wcs, offsets, origin, y, x):
    """Sky positions (deg) of pixels (y, x) through a correction and the image's WCS (whose pixels are 0-based)."""
    dy, dx = offsets(y, x)
    # without the WCS's bounding box, as CrowdPhot evaluates it: a detection a fraction of a pixel past the edge is fine
    ra, dec = wcs(np.asarray(x) + dx - origin, np.asarray(y) + dy - origin, with_bounding_box=False)
    return np.asarray(ra), np.asarray(dec)


def gaia_residuals(m, imgs):
    """Per image, for its used Gaia-matched detections (S/N ≥ SNR_MIN): (y, x), and their positions through photometry
    image's map and through register's, each minus Gaia carried to the image's epoch by its proper motion, in mas
    (Δα cos δ, Δδ). Checks first that photometry image's map, applied here, gives its catalog's positions."""
    kind, path, gaia_epoch = gaia_catalog(RUN)
    gaia = pd.read_parquet(path,
                           columns=["source_id", "ra", "dec", "pmra", "pmdec"]).set_index("source_id")
    files = image_files()
    out, worst = {}, 0.0
    for name in imgs.image:
        pdir = os.path.join(RUN, "photometry", "image", name)
        epoch = float((pq.read_schema(os.path.join(pdir, "catalog.parquet")).metadata or {}).get(b"epoch", b"nan"))
        before, o1 = read_map(os.path.join(pdir, "astrometry.toml"))
        after, o2 = read_map(os.path.join(REG, "astrometry", name + ".toml"))
        with asdf.open(files[name]) as af:
            wcs = af["roman"]["meta"]["wcs"]
            # the check: photometry image's catalog positions, recomputed from its pixel positions and map
            cat = pd.read_parquet(os.path.join(pdir, "catalog.parquet"), columns=["x", "y", "ra", "dec"]).iloc[::50]
            ra, dec = sky(wcs, before, o1, cat.y.values, cat.x.values)
            worst = max(worst, np.nanmax(3.6e6 * np.hypot((ra - cat.ra.values) * np.cos(np.radians(dec)), dec - cat.dec.values)))
            d = m[(m.image == name) & m.ref_used & (m.ref_id > 0) & (m.snr >= SNR_MIN)]
            g = gaia.reindex(d.ref_id.values)
            dt = (epoch - gaia_epoch) / 365.25
            cosd = np.cos(np.radians(g.dec.values))
            ra_t = g.ra.values + np.nan_to_num(g.pmra.values) * dt / 3.6e6 / cosd
            dec_t = g.dec.values + np.nan_to_num(g.pmdec.values) * dt / 3.6e6
            res = {}
            for key, (f, o) in (("before", (before, o1)), ("after", (after, o2))):
                ra, dec = sky(wcs, f, o, d.y.values, d.x.values)
                res[key] = (3.6e6 * (ra - ra_t) * cosd, 3.6e6 * (dec - dec_t))
        out[name] = (d.y.values, d.x.values, res)
    if worst > 0.1:
        sys.exit(f"the maps applied here differ from photometry image's catalog positions by up to {worst:.3g} mas: "
                 "this script's reading of astrometry.toml or of the WCS is wrong")
    print(f"check: photometry image's map applied here reproduces its catalogs' positions to {worst:.2g} mas")
    return out


def page_gaia(pdf, m, imgs, order):
    r = gaia_residuals(m, imgs)
    fig = plt.figure(figsize=(14, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 4)
    x = imgs.index
    ax = fig.add_subplot(gs[0, :2])
    for key, mk in (("before", "o"), ("after", "s")):
        rms = [np.sqrt((clipped_rms(r[n][2][key][0])**2 + clipped_rms(r[n][2][key][1])**2) / 2) for n in imgs.image]
        ax.plot(x, rms, mk, label=f"{key}: through {'photometry image' if key == 'before' else 'register'}'s maps")
    ax.set_ylabel("clipped rms against Gaia, per axis (mas)"); ax.legend(fontsize=8)
    per_image_axis(ax, imgs, order)
    # each image's median offset from Gaia, before and after, on one scale
    lim = 0.0
    axes = [fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 3])]
    for ax, key in zip(axes, ("before", "after")):
        for k, b in enumerate(order):
            names = imgs.image[imgs.band == b]
            mx = np.array([np.nanmedian(r[n][2][key][0]) for n in names]); my = np.array([np.nanmedian(r[n][2][key][1]) for n in names])
            ax.plot(mx, my, "o", color=f"C{k}", label=b)
            lim = max(lim, np.nanmax(np.abs(np.concatenate([mx, my]))))
        ax.axhline(0, color="gray", lw=0.8); ax.axvline(0, color="gray", lw=0.8)
        ax.set_xlabel("median Δα cos δ (mas)"); ax.set_title(f"each image's median offset, {key}", fontsize=10)
    for ax in axes:
        ax.set_xlim(-1.1 * lim, 1.1 * lim); ax.set_ylim(-1.1 * lim, 1.1 * lim); ax.set_aspect("equal")
    axes[0].set_ylabel("median Δδ (mas)"); axes[0].legend(fontsize=8)
    fig.suptitle(f"against Gaia: Gaia-matched detections (S/N ≥ {SNR_MIN:.0f}) through each image's map, before and after register")
    pdf.savefig(fig); plt.close(fig)


def main():
    global RUN, REG
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default=RUN, help="the run folder (config.toml's run_dir; default: run/)")
    p.add_argument("--out", default=os.path.join(HERE, "figures", "register.pdf"), help="the PDF to write (default: figures/register.pdf)")
    args = p.parse_args()
    RUN = os.path.abspath(args.run); REG = os.path.join(RUN, "register")
    for f in ("images.parquet", "matches.parquet"):
        if not os.path.isfile(os.path.join(REG, f)):
            sys.exit(f"{os.path.join(REG, f)} is missing: run `crowdphot register config.toml` first")
    imgs = pd.read_parquet(os.path.join(REG, "images.parquet"))
    order = band_order(imgs.band)
    imgs = imgs.assign(o=imgs.band.map(order.index)).sort_values(["o", "image"]).reset_index(drop=True)
    m = pd.read_parquet(os.path.join(REG, "matches.parquet"))
    m = m[m.used]
    out = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with PdfPages(out) as pdf:
        page_images(pdf, imgs, order)
        page_relative(pdf, m, order)
        page_distributions(pdf, m, imgs, order)
        page_detector(pdf, m, order)
        page_gaia(pdf, m, imgs, order)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
