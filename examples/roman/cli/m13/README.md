# Roman WFI with the `crowdphot` command line: M13

This example runs the `crowdphot` command line on 18 Roman WFI exposures of the globular cluster M13, all on one detector
(WFI02): 4 each in F087, F158, and F213, and 6 in F146, dithered by fractions of a pixel. It is built alongside the
command line, so it runs the stages built so far: `query`, `photometry image`, `register`, `plan`, and `photometry
joint`.

| File | What it is |
|:--|:--|
| `images.txt` | the 18 images, as MAST names them |
| `install.sh` | installs everything the example needs and downloads the images |
| `download.py` | downloads them from MAST into `data/` |
| `config.toml` | the run's configuration: every stage reads it |
| `00_gaia_regions.py` | a DS9 region file of the Gaia DR4 stars, moved to the images' epoch, to overplot on the images and coadds |
| `01_photometry_image_residuals.py` | figures of each image's fit: the image, the model, and the residual |
| `02_register.py` | figures of the registration: per-image statistics, relative astrometry, and the fit against Gaia |
| `03_joint_catalog.py` | figures of the joint catalog: color-magnitude (Hess) diagrams and the shape statistics |
| `m13_isochrone.csv` | M13's isochrones in the Roman bands, which `03_joint_catalog.py` draws |
| `04_joint_mosaic.py` | the joint fit's cell coadds joined into one mosaic per band |

## Installing

One command installs everything the example needs and downloads its images:

```
git clone --branch roman-rally-2026-12 https://github.com/crowdphot/CrowdPhot.jl && bash CrowdPhot.jl/examples/roman/cli/m13/install.sh
```

`install.sh`:

- installs Julia (with Juliaup) and the command line, `crowdphot`;
- makes a Python environment with the packages the example's scripts need: on the Roman Research Nexus, a `crowdphot`
  environment, also offered as the "CrowdPhot" notebook kernel; elsewhere, `.venv` in this folder;
- downloads the 18 images from MAST into `data/`: Roman L2 files (`_cal.asdf`), about 200 MB each, 3.5 GB in all.

It takes 20 to 40 minutes, shows its progress (also kept in `install.log`, in this folder), and ends by saying whether
everything is ready or which part failed. Ctrl-C stops it. On the Roman Research Nexus, keep its terminal open until it
finishes: closing it stops the installation. Steps already done are skipped, so running it again resumes, including an
interrupted download. From a clone you already have, run `bash install.sh` in this folder. To install by hand instead,
follow `install.sh`'s steps, or CrowdPhot's documentation, "Installing".

In every new terminal, activate the Python environment before running the example's Python scripts:
`source kernel-activate crowdphot` on the Roman Research Nexus, `source .venv/bin/activate` elsewhere.

## Running it

From this folder (`examples/roman/cli/m13` in the clone):

```
crowdphot check config.toml                 # reads the whole configuration and reports every problem
crowdphot query config.toml                 # Gaia DR4 over the images' footprints, for the astrometry
crowdphot photometry image config.toml      # photometry and astrometry of each image alone
crowdphot register config.toml              # one astrometric solution for all the images, tied to Gaia DR4
crowdphot plan config.toml                  # the skycells the images reach, and their tiles for the joint fit
crowdphot photometry joint config.toml      # all 18 images fitted together, cell by cell
```

Every output goes under `run/`, one folder per stage (`run/query/`, `run/photometry/image/<image>/`, `run/register/`,
`run/plan/`, and `run/photometry/joint/cells/<cell>/`). `query` downloads the one file of Gaia DR4's bulk download that
holds M13 (135 MB, from the Flatiron Institute's mirror) into `run/query/cache/` and keeps it there. A command skips what it has already finished, so it can be run
again after an interruption, and it stops with an error naming anything a change to `config.toml` has made out of
date.

### The joint fit

`plan` finds the 6 skycells the images reach, all in one projection region, and makes each one tile (the
configuration sets no memory budget, so no cell is split). `photometry joint` then fits all 18 images together in
each cell, so every star has one position and one flux per band from every exposure that covers it. The images are
loaded once and kept from one cell to the next, since every cell here reads all 18.

A run of this size needs neither `--cell` nor `--task`: without them, the 6 cells are fitted in order. On an Apple M5
Max the stage takes about 3 minutes, at a peak of about 15 GB of memory, and writes about 7 GB, nearly all of it
coadds. On a cluster, `--task` divides the cells of a larger program between the tasks of a job array (CrowdPhot's
documentation, "photometry joint").

Each cell's folder (named by its skycell) holds its catalog and its coadds. The catalog has each star once, in the cell
whose core holds it: over half a million stars over the 6 cells. Each `coadd_<band>.fits` holds three images over the cell's core,
the data, the fitted model, and the residual, each in the frame's WCS (any FITS viewer opens them). The cells' catalogs
read as one table (CrowdPhot's documentation, "photometry joint", "Beyond one cell"), and `04_joint_mosaic.py` joins
their coadds.

## Looking at the results

The numbered Python scripts make figures from a stage's outputs, into `figures/`; the number says after which stage to
run each, in a terminal where the Python environment is active ([Installing](#installing)).

```
python 00_gaia_regions.py                            # after query: figures/gaia_dr4.reg
python 01_photometry_image_residuals.py              # after photometry image: the first image's fit
python 01_photometry_image_residuals.py --image 5    # the fifth image of images.txt (or an image by its name)
python 01_photometry_image_residuals.py --all        # every image fitted so far
python 02_register.py                                # after register: figures/register.pdf
python 03_joint_catalog.py                           # after photometry joint: figures/joint_catalog.pdf
python 04_joint_mosaic.py                            # after photometry joint: mosaic/coadd_<band>.fits
```

`01_photometry_image_residuals.py` shows each image, the fitted model (the stars and the background), and the residual, in nJy
per pixel: the whole image (binned) above, a 250 x 250 pixel zoom below (`--center Y X` moves it). The residual's
structure around stars is what the PSF still misses; its noise is in the figure's title.

`02_register.py` makes five pages. The first shows each image's statistics in the solve: its detections, their scatter
against the same stars in the other images with the fitted error floor, the band check (each band solved alone
against all of them together), and the image's photometric offset from the others in its band. The second shows the
relative astrometry against S/N, and the third the same residuals in detail: their distributions in three S/N ranges,
how each image's offset changes with brightness, and how the offset depends on where a star falls within a pixel. The
fourth shows the residuals across the detector, where any pattern left is distortion the maps don't model. The last compares each image's scatter against Gaia DR4 through `photometry image`'s
maps, each fitted to Gaia alone, with its scatter through `register`'s maps.

`03_joint_catalog.py` reads the cells' catalogs as one table and makes four pages. The first three are color-magnitude
(Hess) diagrams, of every source and then of those that pass a quality cut (crowding below 0.6 mag in both bands, and a
position error below twice the median of the 100 sources nearest in magnitude), the third up to the giant branch's tip,
with the median reported errors, M13's isochrones, and the magnitudes above which stars are partly saturated. The fourth
shows the shape statistics (`sharpness`, `spread_model`, and `shift_chi2`) against F146 magnitude, for uncrowded sources
and the rest. `m13_isochrone.csv` holds two isochrones for M13's age, metallicity, distance, and reddening: MIST v2.5's
isochrone with its bolometric corrections, and PARSEC v1.2S's isochrone with YBC bolometric corrections; its header gives
the values and their references.

`04_joint_mosaic.py` joins the cells' coadds into one mosaic per band, `mosaic/coadd_<band>.fits`, with `reproject_exact`
from the Python package `reproject`. The cells' coadds cover their cores only, so they meet without overlapping, and
`reproject_exact` joins them without a seam. Each band and quantity takes about 4 minutes on one core, and the 12 mosaics
here (4 bands of data, model, and residual) take about 7 GB; `--bands` and `--quantities` choose fewer.

A cell's coadds can also be viewed directly, for example in [SAOImage DS9](https://sites.google.com/cfa.harvard.edu/saoimageds9).
From this folder, this shows the F146 coadds of the cell the images cover best (the cluster's center) side by side, the
data, the model, and the residual, locked on the sky:

```
ds9 -multiframe run/photometry/joint/cells/249p38x37y29/coadd_F146.fits \
  -tile yes -tile mode column -lock frame wcs -lock scale yes -lock scalelimits yes \
  -frame first -scale asinh -scale mode 97 \
  -lock scale no -lock scalelimits no -frame last -scale linear -scale mode zscale \
  -cmap gray -nan magenta -zoom to fit
```

The data and the model share one stretch, the range of the data's central 97%, so the two compare directly; the
residual, centered on 0, has its own linear scale. Pixels no image covers are magenta. Adding
`-regions load all figures/gaia_dr4.reg` (from `00_gaia_regions.py`) circles the Gaia DR4 stars in every frame, moved
by their proper motions to the images' epoch: green where Gaia's astrometric fit is good (RUWE < 1.4), red where it is
not. They should sit on stars in both the data and the model; the script also reports their offsets from the joint
catalog's sources (a fraction of a mas in the median here).

DS9 8.8's multicolor frames show all four bands at once. This shows the same cell's data (left) and model (right) in
color, each band a layer scaled to its own central 97%:

```
c=run/photometry/joint/cells/249p38x37y29
layers() {   # the four bands of one extension (0 for the data, or model) as color layers, bluest first
  echo -layer color '#0000ff' "$c/coadd_F087.fits[$1]" -scale asinh -scale mode 97 \
       -layer create -layer blend screen -layer color '#008080' "$c/coadd_F146.fits[$1]" -scale asinh -scale mode 97 \
       -layer create -layer blend screen -layer color '#808000' "$c/coadd_F158.fits[$1]" -scale asinh -scale mode 97 \
       -layer create -layer blend screen -layer color '#ff8000' "$c/coadd_F213.fits[$1]" -scale asinh -scale mode 97
}
ds9 -multicolor system wcs $(layers 0) -frame new -multicolor system wcs $(layers model) \
    -frame delete 1 -frame delete 3 -tile yes -tile mode column -lock frame wcs -nan black -zoom to fit
```

The four colors add to white, so a star as bright in every band looks white: the main sequence is white, the giants
orange. Each layer's range comes from its own frame, so the model's colors are close to the data's but not on exactly
the same scale.

## The configuration

- `[images]`: the image list, the folder `download.py` writes to, and the Roman loader.
- `[images.roman]`: the CRDS context current on a given date, which chooses each image's starting ePSF. The files' own
  contexts are those of their processing, whose ePSFs are older. By default the CRDS extended PSF's wings are grafted
  onto it out to 45 pixels (`[photometry.image.psf].extended` and `extent`), so bright stars are subtracted out to
  their far wings. `ramp_weights = "uniform"` takes the uniformly weighted ramp fit
  (`data + dumo`) instead of the files' `data`. romancal's default fit flags false jumps in the cores of most bright
  stars and leaves those parts of the ramp out. Because the pointing moves during an exposure, that shifts the bright
  stars' positions differently in each image. This effect is small (~0.01 px) but noticeable at the level of precision
  that CrowdPhot achieves. The uniform fit keeps the whole ramp, and on these images it lowers
  `register`'s scatter at every S/N.
- `[astrometry]`: the per-band magnitude above which stars are partly saturated in these exposures, so the
  astrometric fits leave them out; `[astrometry.reference.gaia_dr4]` makes Gaia DR4 the reference.
- `[loop]`, `[loop.background]`, `[fit]`, and `[detection]`: the fitting options every stage starts from. The values
  written are CrowdPhot's defaults, the ones most worth tuning: the detection threshold, how close a new source may
  be to a known one, the background mesh, and the fit stamp's size. A stage overrides any of them in its own tables
  (`[photometry.image.loop]`, for example).
- `[photometry.image]`: the per-image arrays written beside each catalog, the residual and the model, which
  `01_photometry_image_residuals.py` shows.
- `[photometry.image.psf.refine]`: each image's ePSF is refined during its fit, from the stars in an S/N range, with
  15% of them held out to check the refined ePSF on. `band_prior` keeps the refinement from absorbing shifts that depend
  on where a star falls within a pixel. On these images it lowers the error floors of `register`'s solve in F146, F158,
  and F213 and leaves F087's unchanged, and refining at all matters much more: without it the floors are 1.8 to 3.5
  times higher.
- `register` runs with its defaults, so the file has no `[register]` table. It aligns the images on each other through
  the stars they share, and on Gaia DR4, refining each image's astrometric map from `photometry image`; it also measures
  each image's photometric offset from the others in its band.
- `plan` runs with its defaults, so the file has no `[plan]` table: every skycell the images reach, each image's
  refined ePSF from `photometry image`, `register`'s maps and flux scales, and the joint fit's source density from the
  `photometry image` catalogs. Without `max_memory`, each cell is one tile.
- `[photometry.joint]`: the products each cell writes, each band's coadds of the data, the fitted model, and the
  residual. The joint fit uses the fitting options above, and the ePSFs `photometry image` refined, without refining
  them further.

After an edit, `crowdphot check config.toml` lists every option that differs from the defaults, and a stage already
run reports which of its results the edit has made out of date.
