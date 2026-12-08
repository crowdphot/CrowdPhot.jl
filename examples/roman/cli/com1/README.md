# Roman WFI with the `crowdphot` command line: the <redacted> field

This example runs the `crowdphot` command line on 18 Roman WFI exposures of the <redacted> field, all on one detector
(WFI02): 4 each in F087, F158, and F213, and 6 in F146, dithered by fractions of a pixel. It is built alongside the
command line, so it runs the stages built so far: `query`, `photometry image`, `register`, `plan`, and `photometry
joint`. `merge`, which will join the joint fit's tiles into each cell's catalog, is not built yet.

| File | What it is |
|:--|:--|
| `images.txt` | the 18 images, as MAST names them |
| `download.py` | downloads them from MAST into `data/` |
| `config.toml` | the run's configuration: every stage reads it |
| `01_photometry_image_residuals.py` | figures of each image's fit: the image, the model, and the residual |
| `02_register.py` | figures of the registration: per-image statistics, relative astrometry, and the fit against Gaia |

## Getting the data

The images are Roman L2 files (`_cal.asdf`), about 200 MB each, 3.5 GB in all. `download.py` fetches them with
astroquery (0.4.11 or later). The example's Python scripts need six packages, which one command installs:

```
pip install "astroquery>=0.4.11" asdf matplotlib numpy pandas pyarrow
python download.py
```

With [uv](https://docs.astral.sh/uv/), `uv run --with "astroquery>=0.4.11" download.py` runs a script with its packages,
without installing them first.

Until the data are public, MAST serves them only to an authenticated session: set `MAST_API_TOKEN` to a token from
<https://auth.mast.stsci.edu/token> first. Files already downloaded are skipped, so running the script again resumes an
interrupted download.

## Running it

Install the command line (CrowdPhot's documentation, "Command-Line Interface", "Installing"), then, from this folder:

```
crowdphot check config.toml                 # reads the whole configuration and reports every problem
crowdphot query config.toml                 # Gaia DR3 over the images' footprints, for the astrometry
crowdphot photometry image config.toml      # photometry and astrometry of each image alone
crowdphot register config.toml              # one astrometric solution for all the images, tied to Gaia DR3
crowdphot plan config.toml                  # the skycells the images reach, each a job of the joint fit
crowdphot photometry joint config.toml      # all 18 images fitted together, cell by cell
```

Every output goes under `run/`, one folder per stage (`run/query/`, `run/photometry/image/<image>/`, `run/register/`,
`run/plan/`, and `run/photometry/joint/tiles/<tile>/`). A command skips what it has already finished, so it can be run
again after an interruption, and it stops with an error naming anything a change to `config.toml` has made out of
date.

### The joint fit

`plan` finds the 6 skycells the images reach, all in one projection region, and makes each one job of a single tile
(the configuration sets no memory budget, so no cell is split). `photometry joint` then fits all 18 images together in
each cell, so every star has one position and one flux per band from every exposure that covers it. The images are
loaded once and kept from one cell to the next, since every cell here reads all 18.

A job of this size can run comfortably without `--job` or `--task`. Without these flags, the 6 jobs will run in order.
On an Apple M5 Max the stage took about 4 minutes, at a peak of 18 GB of memory, and wrote
6.7 GB, nearly all of it coadds. On a cluster, `--task` divides the jobs of a larger program between the tasks of a job
array (CrowdPhot's documentation, "photometry joint").

Each tile's folder (named by its identity hash) holds its catalog and its coadds. The catalog covers the tile with
its ring, so the stars near a cell's edge are in more than one tile; `merge` will keep each once. Each
`coadd_<band>.fits` holds three images over the cell, the data, the fitted model, and the residual, each in the frame's
WCS (any FITS viewer opens them).

## Looking at the results

The numbered Python scripts make figures from a stage's outputs, into `figures/`; the number says after which stage to
run each:

```
python 01_photometry_image_residuals.py              # after photometry image: the first image's fit
python 01_photometry_image_residuals.py --image 5    # the fifth image of images.txt (or an image by its name)
python 01_photometry_image_residuals.py --all        # every image fitted so far
python 02_register.py                                # after register: figures/register.pdf
```

`01_photometry_image_residuals.py` shows each image minus its background, the fitted model, and the residual, in nJy
per pixel: the whole image (binned) above, a 250 x 250 pixel zoom below (`--center Y X` moves it). The residual's
structure around stars is what the PSF still misses; its noise is in the figure's title.

`02_register.py` makes five pages. The first shows each image's statistics in the solve: its detections, their scatter
against the same stars in the other images with the fitted error floor, the band check (each band solved alone
against all of them together), and the image's photometric offset from the others in its band. The second shows the
relative astrometry against S/N, and the third the same residuals in detail: their distributions in three S/N ranges,
how each image's offset changes with brightness, and how the offset depends on where a star falls within a pixel. The
fourth shows the residuals across the detector, where any pattern left is distortion the maps don't model. The last compares each image's scatter against Gaia DR3 through `photometry image`'s
maps, each fitted to Gaia alone, with its scatter through `register`'s maps.

## The configuration

- `[images]`: the image list, the folder `download.py` writes to, and the Roman loader.
- `[images.roman]`: the CRDS context current on a given date, which chooses each image's starting ePSF. The files' own
  contexts are those of their processing, whose ePSFs are older. `ramp_weights = "uniform"` takes the uniformly weighted ramp fit
  (`data + dumo`) instead of the files' `data`. romancal's default fit flags false jumps in the cores of most bright
  stars and leaves those parts of the ramp out. Because the pointing moves during an exposure, that shifts the bright
  stars' positions differently in each image. This effect is small (~0.01 px) but noticeable at the level of precision
  that CrowdPhot achieves. The uniform fit keeps the whole ramp, and on these images it lowers
  `register`'s scatter at every S/N.
- `[astrometry]`: the per-band magnitude above which stars are partly saturated in these exposures, so the
  astrometric fits leave them out; `[astrometry.reference.gaia_dr3]` makes Gaia DR3 the reference.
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
  the stars they share, and on Gaia DR3, refining each image's astrometric map from `photometry image`; it also measures
  each image's photometric offset from the others in its band.
- `plan` runs with its defaults, so the file has no `[plan]` table: every skycell the images reach, each image's
  refined ePSF from `photometry image`, `register`'s maps and flux scales, and the joint fit's source density from the
  `photometry image` catalogs. Without `max_memory`, each cell is one tile.
- `[photometry.joint]`: the products each tile writes, each band's coadds of the data, the fitted model, and the
  residual. The joint fit uses the fitting options above, and the ePSFs `photometry image` refined, without refining
  them further.

After an edit, `crowdphot check config.toml` lists every option that differs from the defaults, and a stage already
run reports which of its results the edit has made out of date.
