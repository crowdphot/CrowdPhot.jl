"""Figures of `crowdphot photometry image`'s fits: each image, the fitted model, and the residual, the whole image
(binned) above and a zoom below, in nJy per pixel.

    python 01_photometry_image_residuals.py                      # the first image of images.txt
    python 01_photometry_image_residuals.py --image 3            # the third, or an image by its name
    python 01_photometry_image_residuals.py --all                # every image whose products are there
    python 01_photometry_image_residuals.py --center 2044 1500   # the zoom's center (y, x), 0-based pixels
    # take results from another run folder, save figures to another figures folder
    python 01_photometry_image_residuals.py --run other_run --out figures/other

Run it after `crowdphot photometry image config.toml`, with `products = ["residual", "model"]` in config.toml. The
model is the stars and the background the fit estimated, so the image is model + residual: the image as the fit saw it
(its pixel areas applied, its masked pixels blank). The image and the model are drawn on one scale, the residual about
0. Needs numpy, matplotlib, and asdf. Writes figures/<image>_residuals.pdf (--out sets another folder).
"""
import argparse
import os
import sys
import warnings

import asdf
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import AsinhNorm, Normalize

HERE = os.path.dirname(os.path.abspath(__file__))
PRODUCTS = os.path.join(HERE, "run", "photometry", "image")


def image_names(path):
    """The images of an image list, by name (the file name without its folders or extension), in order."""
    with open(path) as f:
        lines = [s for s in (line.strip() for line in f) if s and not s.startswith("#")]
    return [os.path.splitext(os.path.basename(s))[0] for s in lines]


def read_product(name, product):
    """One of an image's products, rows y and columns x (0-based), and its unit (nJy/pixel, for a calibrated image)."""
    with asdf.open(os.path.join(PRODUCTS, name, product + ".asdf")) as f:
        return np.array(f["roman"]["data"], dtype=np.float64), f["roman"]["meta"]["crowdphot"]["unit"]


def binned(a, b):
    """`a` in blocks of b x b pixels, each the mean of its unmasked pixels (its edges cut to whole blocks)."""
    ny, nx = (a.shape[0] // b) * b, (a.shape[1] // b) * b
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # a block with every pixel masked is NaN
        return np.nanmean(a[:ny, :nx].reshape(ny // b, b, nx // b, b), axis=(1, 3))


def robust_sigma(a):
    """The standard deviation of `a`'s unmasked values, from their median absolute deviation: the noise, which bright
    residuals barely change."""
    return 1.4826 * np.nanmedian(np.abs(a - np.nanmedian(a)))


def figure(name, center, size, bin_px, out):
    (residual, unit), (model, _) = read_product(name, "residual"), read_product(name, "model")
    image = residual + model
    sigma = robust_sigma(residual)      # sets the stretches' linear parts
    # the image and the model on the background: from the image's low end, linear over the noise, asinh above
    stretch = AsinhNorm(linear_width=3 * sigma, vmin=np.nanpercentile(image, 0.5) - 3 * sigma, vmax=np.nanpercentile(image, 99.9))
    ny, nx = image.shape
    if not 1 <= size <= min(ny, nx):
        sys.exit(f"--size {size}: the zoom's side must be from 1 to {min(ny, nx)} pixels, the image's smaller side")
    cy, cx = center if center is not None else (ny // 2, nx // 2)
    y0, x0 = min(max(cy - size // 2, 0), ny - size), min(max(cx - size // 2, 0), nx - size)

    fig, axes = plt.subplots(2, 3, figsize=(16, 11), layout="constrained")
    by, bx = (ny // bin_px) * bin_px, (nx // bin_px) * bin_px      # the binned image's pixels: its edges cut to whole blocks
    rows = [(f"binned {bin_px} x {bin_px}", lambda a: binned(a, bin_px), (-0.5, bx - 0.5, -0.5, by - 0.5)),
            ("zoom", lambda a: a[y0:y0 + size, x0:x0 + size], (x0 - 0.5, x0 + size - 0.5, y0 - 0.5, y0 + size - 0.5))]
    for r, (what, cut, extent) in enumerate(rows):
        # the residual on a linear scale about 0, 5 times the noise of what is shown: the binned image's (binning
        # averages the noise down), or the zoom's own (a crowded area's residual is larger than the image's)
        rs = 5 * robust_sigma(cut(residual))
        for c, (title, a, norm) in enumerate([("image", image, stretch), ("model", model, stretch),
                                              ("residual", residual, Normalize(-rs, rs))]):
            ax = axes[r, c]
            im = ax.imshow(cut(a), origin="lower", extent=extent, norm=norm, cmap="RdBu_r" if c == 2 else "gray",
                           interpolation="nearest")
            ax.set_title(f"{title}, {what}", fontsize=11)
            ax.set_xlabel("x (px)")
            ax.set_ylabel("y (px)")
            fig.colorbar(im, ax=ax, label=unit, shrink=0.85)
    for ax in axes[0]:      # where the zoom is
        ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), size, size, fill=False, edgecolor="tab:orange", linewidth=1))
    fig.suptitle(f"{name}: the fit's image, model, and residual; the zoom {size} x {size} px about (y, x) = ({cy}, {cx}); "
                 f"the image's noise {sigma:.3g} {unit}")
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--image", default="1", help="an image's 1-based index in images.txt, or its name (default: 1)")
    p.add_argument("--all", action="store_true", help="every image whose residual and model are there")
    p.add_argument("--center", type=int, nargs=2, metavar=("Y", "X"), help="the zoom's center, 0-based pixels (default: the image's center)")
    p.add_argument("--size", type=int, default=250, help="the zoom's side, pixels (default: 250)")
    p.add_argument("--bin", type=int, default=4, help="the whole image's binning, pixels (default: 4)")
    p.add_argument("--run", default=os.path.join(HERE, "run"), help="the run folder (config.toml's run_dir; default: run/)")
    p.add_argument("--out", default=os.path.join(HERE, "figures"), help="the folder the figures go to (default: figures/)")
    args = p.parse_args()
    global PRODUCTS
    PRODUCTS = os.path.join(os.path.abspath(args.run), "photometry", "image")

    names = image_names(os.path.join(HERE, "images.txt"))
    if args.all:
        chosen = [n for n in names if all(os.path.isfile(os.path.join(PRODUCTS, n, f"{q}.asdf")) for q in ("residual", "model"))]
    elif args.image.isdigit():
        k = int(args.image)
        if not 1 <= k <= len(names):
            sys.exit(f"--image {k}: images.txt lists images 1 to {len(names)}")
        chosen = [names[k - 1]]
    else:
        chosen = [args.image]
    for n in chosen:
        if not all(os.path.isfile(os.path.join(PRODUCTS, n, f"{q}.asdf")) for q in ("residual", "model")):
            sys.exit(f"{n}: no residual and model in {os.path.join(PRODUCTS, n)}: run `crowdphot photometry image config.toml` "
                     "with products = [\"residual\", \"model\"]")
    os.makedirs(args.out, exist_ok=True)
    for n in chosen:
        out = os.path.join(args.out, f"{n}_residuals.pdf")
        figure(n, args.center, args.size, args.bin, out)
        print(f"wrote {out}")
    if not chosen:
        print("no image has its residual and model yet")


if __name__ == "__main__":
    main()
