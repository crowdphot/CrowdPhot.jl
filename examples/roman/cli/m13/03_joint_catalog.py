"""Figures of `crowdphot photometry joint`'s catalog: color-magnitude (Hess) diagrams and the joint shape statistics.

    python 03_joint_catalog.py
    python 03_joint_catalog.py --run other_run --out figures/other.pdf    # another run folder (run_dir), another file

Run it after `crowdphot photometry joint config.toml`. Reads every cell's catalog.parquet as one table and writes
figures/joint_catalog.pdf, four pages:

1. Hess diagrams of four colors, each against its redder band, with the median reported errors per magnitude, M13's
   isochrones (m13_isochrone.csv), and the magnitude above which stars are partly saturated in these exposures
   (config.toml's [astrometry].mag_min).
2. The same after a quality cut: crowding below 0.6 mag in both bands, and a position error below twice the median of
   the 100 sources nearest in magnitude.
3. The same up to the giant branches' tips (magnitude 8), for the brightest giants.
4. The joint shape statistics against F146: sharpness, spread_model, and shift_chi2, for the sources with crowding below
   0.6 mag in every band and for the rest, with their binned percentiles.

Needs numpy, matplotlib, and pyarrow (Python 3.11 or later, for tomllib).
"""
import argparse
import glob
import os
import tomllib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
# (bluer, redder) band pairs, each drawn as bluer - redder against redder
CMDS = [("F087", "F158"), ("F087", "F213"), ("F158", "F213"), ("F087", "F146")]
CROWD_MAX = 0.6       # mag: the quality cut's crowding threshold
PERR_REL = 2.0        # the quality cut's position error, relative to the median at the same magnitude
DC, DM = 0.015, 0.05  # Hess bins: color, magnitude
ISO_COLORS = ["black", "red"]
MAG_RANGE = (13.0, 25.0)
BRIGHT_RANGE = (8.0, 22.0)  # page 3: up to the giant branches' tips (about 9 to 10.5 in the Roman bands)


def wavelength(band):
    return int(band[1:])


def read_cells(run):
    """Every cell's catalog as one table of numpy columns, and the bands (those with magnitude columns)."""
    files = sorted(glob.glob(os.path.join(run, "photometry", "joint", "cells", "*", "catalog.parquet")))
    if not files:
        raise SystemExit(f"no cell catalogs under {run}: run `crowdphot photometry joint config.toml`")
    t = pq.ParquetDataset(files).read()
    cat = {n: t[n].to_numpy() for n in t.column_names}
    # the bands with a measured magnitude (a run's catalogs have every band's columns, empty where no image has the band)
    bands = sorted((n[4:] for n in cat if n.startswith("mag_") and not n.startswith("mag_err_") and np.isfinite(cat[n]).any()), key=wavelength)
    return cat, bands, len(files)


def read_isochrone(path):
    """The isochrones of the file, by model: (description, {"rgb": {band: mags}, "post": {...}}), split at the tip of the
    red giant branch; each model's description is its line `#   <model>: <description>` in the file's header."""
    if not path or not os.path.isfile(path):
        return None
    with open(path) as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]
    what = dict(line[1:].strip().split(": ", 1) for line in lines if line.startswith("#   "))
    rows = [line.split(",") for line in lines if not line.startswith("#")]
    head, rows = rows[0], rows[1:]
    model = np.array([r[0] for r in rows]); branch = np.array([r[1] for r in rows]); mags = np.array([r[2:] for r in rows], dtype=float)
    return {m: (what.get(m, m), {br: {b: mags[(model == m) & (branch == br), k] for k, b in enumerate(head[2:])} for br in ("rgb", "post")})
            for m in dict.fromkeys(model)}


def color_range(col, err1, err2):
    """The 0.5th and 95th percentiles of a pair's color for its well-measured sources (errors below 0.05 mag in both
    bands): the blue side of the sequences, and the red side of what isn't mostly blends."""
    good = np.isfinite(col) & (err1 < 0.05) & (err2 < 0.05)
    return np.percentile(col[good] if good.sum() >= 10 else col[np.isfinite(col)], [0.5, 95])


def median_errors(sel, m, ec, em, mag_range):
    """The median reported color (`ec`) and magnitude (`em`) errors of the sources `sel`, in 1-mag bins of `m`."""
    ys, ex, ey = [], [], []
    for y in range(int(np.ceil(mag_range[0])), int(mag_range[1])):
        k = sel & (np.abs(m - y) < 0.5) & np.isfinite(ec)
        if k.any():
            ys.append(y); ex.append(np.median(ec[k])); ey.append(np.median(em[k]))
    return np.array(ys), np.array(ex), np.array(ey)


def hess(ax, x, y, xl, yl):
    """Counts in DC x DM bins, log color, empty bins blank."""
    H, xe, ye = np.histogram2d(x, y, bins=[np.arange(xl[0], xl[1] + DC, DC), np.arange(yl[0], yl[1] + DM, DM)])
    return ax.pcolormesh(xe, ye, np.ma.masked_equal(H.T, 0), norm=LogNorm(vmin=1), cmap="viridis", rasterized=True)


def relative_position_error(cat, band, per_bin=100):
    """Each source's position error over the median of its neighbors in `band` magnitude: bins of `per_bin` sources
    in magnitude order, so that the sparse bright end has a median too."""
    m = cat[f"mag_{band}"]; perr = np.hypot(cat["u_err"], cat["v_err"])
    ok = np.flatnonzero(np.isfinite(m) & np.isfinite(perr))
    order = ok[np.argsort(m[ok])]
    rel = np.full(len(m), np.nan)
    nb = max(1, len(order) // per_bin)
    for chunk in np.array_split(order, nb):
        rel[chunk] = perr[chunk] / np.median(perr[chunk])
    return rel


def cmd_page(pdf, cat, bands, ncells, iso, saturation, keep=None, note="", mag_range=MAG_RANGE):
    pairs = [p for p in CMDS if all(b in bands for b in p)] or [(bands[i], bands[i + 1]) for i in range(len(bands) - 1)]
    # a pair needs sources measured in both bands
    pairs = [(b1, b2) for b1, b2 in pairs if (np.isfinite(cat[f"mag_{b1}"]) & np.isfinite(cat[f"mag_{b2}"])).sum() >= 10]
    if not pairs:
        print("no pair of bands has 10 sources measured in both: no color-magnitude diagrams")
        return
    nrow = (len(pairs) + 1) // 2
    fig, axs = plt.subplots(nrow, 2, figsize=(12, 5.6 * nrow), constrained_layout=True, squeeze=False)
    for ax, (b1, b2) in zip(axs.flat, pairs):
        col = cat[f"mag_{b1}"] - cat[f"mag_{b2}"]; m = cat[f"mag_{b2}"]
        ec = np.hypot(cat[f"mag_err_{b1}"], cat[f"mag_err_{b2}"]); em = cat[f"mag_err_{b2}"]
        sel = np.isfinite(col) & np.isfinite(m)
        # the limits from all sources, so that the pages of one magnitude range compare: the error bars 0.25 mag bluer
        # than the sequences, and the blue edge far enough out for the widest of them
        q0, q95 = color_range(col, cat[f"mag_err_{b1}"], cat[f"mag_err_{b2}"])
        xb = q0 - 0.25
        _, ex_all, _ = median_errors(sel, m, ec, em, mag_range)
        xl = [min(q0 - 0.35, xb - (ex_all.max() if len(ex_all) else 0) - 0.03), q95 + 0.3]
        # with the isochrones' giant branches in the range (a bright page), their colors too
        for _, I in (iso or {}).values():
            for br in ("rgb", "post"):
                if b1 in I[br] and b2 in I[br]:
                    inr = (I[br][b2] >= mag_range[0]) & (I[br][b2] <= mag_range[1])
                    if inr.any():
                        xl[1] = max(xl[1], (I[br][b1] - I[br][b2])[inr].max() + 0.1)
        if keep is not None:
            sel &= keep(b1, b2)
        h = hess(ax, col[sel], m[sel], xl, mag_range)
        fig.colorbar(h, ax=ax, label="sources per bin", pad=0.01)
        # the median reported errors of the sources drawn
        ys, ex, ey = median_errors(sel, m, ec, em, mag_range)
        ax.errorbar(np.full(len(ys), xb), ys, xerr=ex, yerr=ey, fmt="none", ecolor="red", capsize=2, lw=1)
        if b2 in saturation:
            ax.axhline(saturation[b2], color="orange", ls="--", lw=1)
            ax.text(xl[1], saturation[b2], "partly saturated above ", color="orange", fontsize=8, ha="right", va="bottom")
        for (m, (_, I)), c in zip((iso or {}).items(), ISO_COLORS):
            if b1 in I["rgb"] and b2 in I["rgb"]:
                ax.plot(I["rgb"][b1] - I["rgb"][b2], I["rgb"][b2], color=c, lw=1.3, label=m)
                ax.plot(I["post"][b1] - I["post"][b2], I["post"][b2], color=c, lw=1.3, ls="--")
        if iso:
            ax.legend(loc="upper right", fontsize=8, framealpha=0.8)
        ax.set(xlim=xl, ylim=mag_range[::-1], xlabel=f"{b1} - {b2} (AB)", ylabel=f"{b2} (AB)", title=f"{sel.sum()} sources")
        ax.grid(alpha=0.3)
    for ax in axs.flat[len(pairs):]:
        ax.set_visible(False)
    fig.suptitle(f"photometry joint: {len(cat['ra'])} sources in {ncells} cells" + (f", {note}" if note else ""))
    isos = "".join(f"\n{m}: {w}" for m, (w, _) in (iso or {}).items())
    fig.text(0.5, -0.01, f"Hess diagrams, {DC} mag in color x {DM} mag bins, log counts; color range from the sources with errors below 0.05 mag in "
             f"both bands: the error bars 0.25 mag bluer than their 0.5th percentile, the red edge at their 95th + 0.3 mag; magnitudes {mag_range[0]:g} to {mag_range[1]:g}.\nRed: the median reported color (x) and magnitude (y) errors per 1-mag bin. "
             "Orange: [astrometry].mag_min in config.toml, above which stars are partly saturated in these exposures." +
             ("\nLines: M13's isochrones (m13_isochrone.csv: 12 Gyr, [M/H] = -1.32, 7.42 kpc, E(B-V) = 0.02), dashed after the tip of the red giant "
              "branch:" + isos if iso else ""),
             ha="center", va="top", fontsize=9)
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def density(ax, x, y, xl, yl, bins=70, threshold=25):
    """Points where sparse (bins with fewer than `threshold`), hexbins elsewhere."""
    H, xe, ye = np.histogram2d(x, y, bins=bins, range=[xl, yl])
    i = np.clip(np.digitize(x, xe) - 1, 0, bins - 1); j = np.clip(np.digitize(y, ye) - 1, 0, bins - 1)
    sparse = H[i, j] < threshold
    ax.scatter(x[sparse], y[sparse], s=1, c="k", rasterized=True)
    if (~sparse).any():
        return ax.hexbin(x[~sparse], y[~sparse], gridsize=bins, extent=(*xl, *yl), bins="log", mincnt=1, cmap="viridis", rasterized=True)
    return None


def shape_page(pdf, cat, bands, xband="F146"):
    xb = xband if xband in bands else bands[0]
    x = cat[f"mag_{xb}"]
    crowd = np.vstack([cat[f"crowding_{b}"] for b in bands])
    clean = ~np.any(np.isfinite(crowd) & (crowd >= CROWD_MAX), axis=0)
    xl = tuple(np.nanpercentile(x, [0.2, 99.8]) + np.array([-0.3, 0.3]))
    edges = np.arange(xl[0], xl[1] + 0.5, 0.5); cen = (edges[:-1] + edges[1:]) / 2
    rows = [("sharpness", "sharpness (1: point source)", (0.0, 2.0), 1.0), ("spread_model", "spread_model (0: point source)", (-0.03, 0.06), 0.0),
            ("shift_chi2", "shift_chi2 (reduced $\\chi^2$)", (0.0, 10.0), 1.0)]
    fig, axs = plt.subplots(3, 2, figsize=(13, 13), constrained_layout=True)
    for r, (k, label, yl, ref) in enumerate(rows):
        for c, (sel, who) in enumerate(((clean, f"crowding < {CROWD_MAX} mag"), (~clean, "crowded"))):
            ax = axs[r, c]; y = cat[k]; e = cat.get(f"{k}_err")
            ok = sel & np.isfinite(x) & np.isfinite(y) & (x >= xl[0]) & (x <= xl[1])
            inside = ok & (y >= yl[0]) & (y <= yl[1])
            h = density(ax, x[inside], y[inside], xl, yl)
            if h is not None:
                fig.colorbar(h, ax=ax, label="count", pad=0.01)
            ax.axhline(ref, color="0.4", ls=":", lw=1)
            # every source of the bin, not only those inside the plot, in the percentiles
            q = np.full((len(cen), 3), np.nan); me = np.full(len(cen), np.nan)
            for j in range(len(cen)):
                s = ok & (x >= edges[j]) & (x < edges[j + 1])
                if s.sum() >= 20:
                    q[j] = np.percentile(y[s], [16, 50, 84])
                    if e is not None:
                        me[j] = np.nanmedian(e[s])
            for j, lw in ((0, 1), (1, 2), (2, 1)):
                ax.plot(cen, q[:, j], color="red", lw=lw)
            if e is not None:
                ax.plot(cen, q[:, 1] - me, "k--", lw=1.2); ax.plot(cen, q[:, 1] + me, "k--", lw=1.2)
            ax.set(xlim=xl, ylim=yl, xlabel=f"{xb} (AB)", ylabel=label, title=f"{k}, {who}")
            ax.grid(alpha=0.3)
    fig.suptitle(f"photometry joint: shape statistics, pooled over every band; {clean.sum()} sources with crowding < {CROWD_MAX} mag in every band, "
                 f"{(~clean).sum()} others")
    fig.text(0.5, -0.01, "Red: the binned median (thick) and 16th and 84th percentiles (thin) of every source in the bin. Dashed: the median ± the bin's "
             "median reported error (sharpness, spread_model),\nwhich meet the thin red lines where the reported errors describe the spread; "
             "the errors count the pixel noise only. shift_chi2: 1 for positions consistent across bands within the noise.",
             ha="center", va="top", fontsize=9)
    pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", default=os.path.join(HERE, "run"), help="the run folder (config.toml's run_dir; default: run/)")
    p.add_argument("--out", default=os.path.join(HERE, "figures", "joint_catalog.pdf"), help="the PDF to write (default: figures/joint_catalog.pdf)")
    p.add_argument("--isochrone", default=os.path.join(HERE, "m13_isochrone.csv"), help="an isochrone CSV to draw (\"\" for none)")
    a = p.parse_args()
    cat, bands, ncells = read_cells(a.run)
    iso = read_isochrone(a.isochrone)
    with open(os.path.join(HERE, "config.toml"), "rb") as f:
        saturation = tomllib.load(f).get("astrometry", {}).get("mag_min", {})
    rel = {b: relative_position_error(cat, b) for b in bands}

    def keep(b1, b2):
        return (cat[f"crowding_{b1}"] < CROWD_MAX) & (cat[f"crowding_{b2}"] < CROWD_MAX) & (rel[b2] < PERR_REL)

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with PdfPages(a.out) as pdf:
        cmd_page(pdf, cat, bands, ncells, iso, saturation)
        cut = f"quality cut: crowding_<band> < {CROWD_MAX} mag in both bands, position error < {PERR_REL:g}x the median of the 100 sources nearest in magnitude"
        cmd_page(pdf, cat, bands, ncells, iso, saturation, keep, cut)
        # the same up to the giant branches' tips, for the bright giants (the asymptotic giant branch)
        cmd_page(pdf, cat, bands, ncells, iso, saturation, keep, cut + ", bright", mag_range=BRIGHT_RANGE)
        shape_page(pdf, cat, bands)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
