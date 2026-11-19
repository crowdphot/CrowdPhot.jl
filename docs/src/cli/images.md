# [Images and loaders](@id cli_images)

!!! warning "Design, not yet implemented"
    Part of the command-line contract, being built to. Items marked **Open** are not decided.

Every stage that reads pixels (`photometry image`, `photometry joint`) reads the run's images through the same
loader with the same options, so they see the same data, weights and masks. The images and their loader are therefore
run-wide settings, in the `[images]` table and its loader's subtable ([Configuration](@ref cli)).

## Images

An image is a file and, in a multi-extension file (planned, [below](@ref cli_planned_hst)), an extension. Roman L2
files hold one image each, so an image's name is its file's. How an extension is named will be decided with the
loader of multi-extension files; until then names are file names, and adding extensions later doesn't change them.

Each line of the image list (`[images].list`) is a path, relative to `[images].data_dir` when it is set: with
`data_dir = "/data"`, `r0102/image.asdf` and `/r0102/image.asdf` both mean `/data/r0102/image.asdf`. Without a
`data_dir`, a path is a full path, or relative to the configuration's folder, as relative paths in the
configuration are (`list` and `data_dir` themselves included). Blank lines are skipped, and so is a line whose first character other than a space
is `#`, which makes it a comment; a `#` later in a line is part of the path, since a path may contain one. (In an
[`exclude` file](@ref cli_register), which holds names, `#` starts a comment anywhere on a line.)

An image's *name* is its file name without folders or final extension: `/data/r0102/image.asdf` is `image`. Every
output, record and plan refers to an image by its name, and `--image` takes it. Names must be unique within a run,
ignoring case, so two paths whose file names differ only in folder, extension or case (`a/image.asdf` and
`b/Image.fits`) are an error: a filesystem that ignores case (macOS's and Windows' defaults) would give them one output.
Observatories generally name files uniquely (by observation and time), so this only rejects files renamed to collide.
A name made only of digits is also an error, since `--image` reads digits as an index. So is a name in the form of the
run's own bookkeeping beside each output ([the rules](@ref cli)): one ending in `.running` or `.failed`, or in `.tmp-`
or `.old-` and 8 letters or digits, case insensitive. No observatory names files that way.

The loader is `[images].instrument`: `"roman"` (the default) or `"generic"`.

A stage that needs only where the images are on the sky (`query`, and `plan`) reads each image's *footprint*: its
size and its WCS, without its pixels. Of the loader's options, only the generic loader's `science` decides it (the
HDU whose header holds the WCS). The footprints are implemented, for both loaders
([`query`'s footprints](@ref cli_query_footprints)); the rest of each loader is not yet.

## [The Roman loader](@id cli_roman_loader)

`instrument = "roman"` reads an L2 `_cal.asdf` file: data and errors times the pixel area map (`area`), weights `1 / err²`,
zero where the DQ flags a pixel, the file's GWCS, and the photometric calibration. Its options are the
`[images.roman]` table:

| Key | Default | Meaning |
|:--|:--|:--|
| `dq_flags` | the loader's | the DQ bit names that mask a pixel |
| `bad_pixels` | `false` | also mask defects the DQ does not flag (heuristics) |
| `ramp_weights` | `"optimal"` | `"optimal"`: the file's data; `"uniform"`: the uniformly weighted ramp fit |
| `area` | `"wcs"` | the pixel area map: `"wcs"` computes it from the file's GWCS (each pixel's solid angle over the file's nominal pixel area); `"crds"` takes the CRDS area reference file, rescaled to the file's nominal pixel area |
| `scale_err` | `true` | weights ``1/(\sigma \cdot \mathrm{PAM})^2``, as the data are multiplied by the pixel area map |
| `crds_context` | `"file"` | the CRDS context of the ePSF and, with `area = "crds"`, the area map: each file's own, or a named one |

The two `area` choices agree in shape to a few parts in a million, and in level to a few parts in ten thousand on
real data. Each image's record names the choice, and with `"crds"` the map's file.

The image's starting PSF (by default its CRDS ePSF) is chosen by the stage that fits it,
`[photometry.image.psf]` ([`photometry image`](@ref cli_photometry_image)).

## [The generic loader](@id cli_generic_loader)

`instrument = "generic"` reads a FITS image without instrument-specific calibration: fluxes come out in the image's
own data units and magnitudes are instrumental (see [Units](@ref cli)). Its options are the `[images.generic]`
table. Wherever a value can come from the image's header, it is given either as a number or as the name of a header
keyword (`gain = 2.0`, or `gain = "GAIN"`); a keyword the header lacks is an error naming it.

| Key or table | Default | Meaning |
|:--|:--|:--|
| `science` | the first HDU with an image | the HDU (name or number) holding the data; its header holds the WCS |
| `band` | `"FILTER"` | the band: a name, or a header keyword |
| `zeropoint` | `0` | instrumental magnitudes ``m = \mathrm{zeropoint} - 2.5 \log_{10} f`` |
| `time` | `"DATE-OBS"` | the exposure's start, in ISO 8601: a value, or a header keyword; read only when an astrometric fit needs the epoch |
| `[images.generic.errors]` | required | how the per-pixel errors are made ([below](@ref cli_errors)) |
| `saturate` | none | a level (number or keyword) at or above which a pixel is masked |
| `bad_pixels` | none | a mask (HDU name or number, or a file): nonzero pixels are masked |

The WCS is the science HDU's FITS WCS, so `pixel_origin = 1`. `flux_unit` is the header's `BUNIT` when it has one,
else `"data"`. A generic image has no PSF of its own: its starting PSF is given to the stage that fits it,
`[photometry.image.psf]`.

### [Errors](@id cli_errors)

The fit needs every pixel's error. The `[images.generic.errors]` table chooses how they are made, with `source` one
of three values; there is no default, and a missing source or keyword is an error. Errors are made once, when the
image is loaded, and are fixed during the fit. They use the run-wide background options (`[loop.background]`), not
a stage's override, so every stage that loads the image makes the same errors.

- **`source = "map"`**: an error map, used as given. `map` names the HDU or file, and `type` what it holds: `"rms"`
  (``\sigma``), `"variance"` (``\sigma^2``) or `"inverse_variance"` (``1/\sigma^2``), in the data's units. Relative
  weight maps (such as a drizzle `WHT`, proportional to exposure time) are not accepted: they need scaling to an
  absolute level first.
- **`source = "measured"`**, as SExtractor: the background noise is measured from the image itself.
  In a crowded field the measured RMS is biased high by stars.
  ```math
  \sigma^2 = \sigma_\mathrm{bkg}^2 + \frac{\max(d - B, 0)}{g},
  ```
  with ``d`` the data, ``B`` and ``\sigma_\mathrm{bkg}`` the background level and its RMS (`Background2D`), and
  ``g`` = `gain`, the effective gain: counts per data unit. For data in a rate
  (counts per second), that is the detector gain times the exposure time; `gain` may be a list of numbers and
  keywords which will be multiplied to get the final value (`gain = ["GAIN", "EXPTIME"]`).
  The Poisson term is the sources' own: ``d - B`` is the signal above the background, floored at 0 where noise
  takes a pixel below it, as SExtractor does. This works the same on data whose sky has been subtracted, since the
  sky's noise is in the measured ``\sigma_\mathrm{bkg}`` either way.
  A gain read from the header must be positive, and so must a product of keywords; a header gain of 0 or less is
  an error naming the keyword and its value. `gain = 0` drops the Poisson term, leaving background-only errors that
  are too small for bright sources; it is accepted only as that literal value in the configuration, never as a
  default or from a header.
- **`source = "detector"`**, as DOLPHOT: the variance from the pixel's own counts and the read noise.
  ```math
  \sigma^2 = \frac{\max(d, B)}{g} + \frac{r^2}{g^2},
  ```
  with ``r`` = `read_noise` in electrons and ``g`` = `gain` as above (here it must be positive). The data must
  still contain the sky, in units where ``d / g`` is counts. The background level ``B`` only floors the Poisson
  term where noise pushes a pixel below it. Crowding cannot bias it, since nothing is measured from the pixels'
  scatter; it is wrong for data whose sky has been subtracted.

Both computed sources are `calc_total_error`, with ``\sigma_\mathrm{bkg}`` measured or set to
``\sqrt{B/g + r^2/g^2}``.

### Masks

A pixel is masked when its data or error is not finite, when it is at or above `saturate`, or when `bad_pixels` marks
it. A masked pixel gets zero weight, which removes it from the fit, the detection and the background estimate alike,
and its data value is set to 0 so it stays finite.

## [PSF files](@id cli_psf_files)

PSF files are read for an image's starting PSF (`[photometry.image.psf].file`) and, by the later stages, for the
ePSF `photometry image` wrote (its [`psf.fits`](@ref cli_psf_output)). The format of a file is detected from its
contents:

| Format | Detected by | Read as |
|:--|:--|:--|
| STPSF grid (as STPSF's `psf_grid` writes, and as CrowdPhot writes its own) | FITS: `OVERSAMP` and `DET_YX0` in the primary header | the nodes of the primary HDU's cube, at their `DET_YX` positions, as they are |
| Roman CRDS ePSF | ASDF: a Roman ePSF reference file | its nodes for the chosen spectral type and defocus ([`photometry image`](@ref cli_photometry_image)) |

A file matching no format, or more than one, is an error naming what was found; `[photometry.image.psf].format`
(`"stpsf"` or `"roman"`) overrides the detection.

**A PSF the same everywhere on the image** is a grid of one node: from STPSF, `psf_grid` with `num_psfs = 1`, which
puts the node at `psf_location` and writes a cube of one stamp. STPSF's single PSFs (`calc_psf`'s files) are not
read: they are optical PSFs, not yet integrated over the detector's pixels, while `psf_grid` makes a node ready to
use.

- **Positions.** `DET_YX` is `(y, x)` in 0-based detector pixels, converted when read.
- **Normalization.** CrowdPhot's ePSF stamps sum to the oversampling factor squared, as STPSF grids' do.
- **An STPSF grid is used as it is.** STPSF builds each node from one of `calc_psf`'s images, chosen when the grid is
  made (with distortion or without; its header's `DISTORT` says which), convolves it with the detector's pixel
  response, adds interpixel capacitance where it adds distortion, and scales it to sum to the oversampling factor
  squared: each node is already an effective PSF.
- **To check when implemented:** where each format puts a stamp's center (STPSF shifts the nodes of even-sized stamps
  by half a pixel), tested by evaluating a file both here and in photutils.

Chromatic PSFs (one per source spectrum, as Roman's CRDS ePSFs hold) are not supported: an image has one PSF.

## [Planned, not in the first release: HST, STDPSF and multi-extension images](@id cli_planned_hst)

These add to the loaders above without changing them.

- **Multi-extension images.** HST's `_flc` and `_flt` files hold one image per chip (an ACS/WFC file holds chip 2 in
  `SCI,1` and chip 1 in `SCI,2`), so reading them needs images that name an extension.
- **STDPSF** (Anderson's ePSFs, for HST and JWST): detected by `NXPSFS`, `NYPSFS` and `IPSFX01` (or `IPSFXA5`), with
  node positions `IPSFX`, `JPSFY` (1-based). Some files hold several detectors in one grid over one frame covering
  them all: HST WFPC2 (4), ACS/WFC (2), WFC3/UVIS (2), and JWST NIRCam's short-wavelength channel (8). The loader would
  take the detector's share of the nodes and shift their positions into its pixels, choosing the detector from the
  image's header. Still to check: what STDPSF stamps sum to, and so how they are scaled.
