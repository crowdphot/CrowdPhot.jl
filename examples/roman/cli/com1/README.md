# Roman WFI with the `crowdphot` command line: the <redacted> field

This example runs the `crowdphot` command line on 18 Roman WFI exposures of the <redacted> field, all on one detector
(WFI02): 4 each in F087, F158, and F213, and 6 in F146, dithered by fractions of a pixel. It is built alongside the
command line, so it runs the stages built so far: `query` and, as it is finished, `photometry image`.

| File | What it is |
|:--|:--|
| `images.txt` | the 18 images, as MAST names them |
| `download.py` | downloads them from MAST into `data/` |
| `config.toml` | the run's configuration: every stage reads it |

## Getting the data

The images are Roman L2 files (`_cal.asdf`), about 200 MB each, 3.5 GB in all. `download.py` fetches them with
astroquery (0.4.11 or later):

```
pip install "astroquery>=0.4.11"
python download.py
```

Until the data are public, MAST serves them only to an authenticated session: set `MAST_API_TOKEN` to a token from
<https://auth.mast.stsci.edu/token> first. Files already downloaded are skipped, so running the script again resumes an
interrupted download.

## Running it

Install the command line (CrowdPhot's documentation, "Command-Line Interface", "Installing"), then, from this folder:

```
crowdphot check config.toml                 # reads the whole configuration and reports every problem
crowdphot query config.toml                 # Gaia DR3 over the images' footprints, for the astrometry
crowdphot photometry image config.toml      # photometry and astrometry of each image alone
```

Every output goes under `run/`, one folder per stage (`run/query/`, `run/photometry/image/<image>/`). A command
skips what it has already finished, so it can be run again after an interruption, and it stops with an error naming
anything a change to `config.toml` has made out of date.

## The configuration

- `[images]`: the image list, the folder `download.py` writes to, and the Roman loader.
- `[images.roman]`: the CRDS context current on a given date, which chooses each image's starting ePSF. The files' own
  contexts are those of their processing, whose ePSFs are older.
- `[astrometry]`: the per-band magnitude above which stars are partly saturated in these exposures, so the
  astrometric fits leave them out; `[astrometry.reference.gaia_dr3]` makes Gaia DR3 the reference.
- `[loop]`, `[loop.background]`, `[fit]`, and `[detector]`: the fitting options every stage starts from. The values
  written are CrowdPhot's defaults, the ones most worth tuning: the detection threshold, how close a new source may
  be to a known one, the background mesh, and the fit stamp's size. A stage overrides any of them in its own tables
  (`[photometry.image.loop]`, for example).
- `[photometry.image.psf_refine]`: each image's ePSF is refined during its fit, from the stars in an S/N range, with
  15% of them held out to check the refined ePSF on.

After an edit, `crowdphot check config.toml` lists every option that differs from the defaults, and a stage already
run reports which of its results the edit has made out of date.
