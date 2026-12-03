# [Images and loaders](@id cli_images)

!!! warning "Partly implemented"
    Part of the command-line contract, being built to: the loaders and PSF files described here are implemented, the
    planned additions at the end are not. Items marked **Open** are not decided.

Every stage that reads pixels (`photometry image`, `photometry joint`) reads the run's images through the same
loaders with the same options, so they see the same data, weights and masks. The images and their loaders are
therefore run-wide settings, in the `[images]` table and its loaders' subtables ([Configuration](@ref cli)).

This page describes the command line's configuration: the keys are those of the run's TOML file, and a *loader* is
the command line's reading of one kind of image according to them. Each loader is a Julia function whose keyword
arguments are its table's keys ([Loaders in Julia](@ref cli_images_julia)).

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

An image's *name* is its file name without folders, a compression suffix (`.gz` or `.fz`), or its final extension:
`/data/r0102/image.asdf` is `image`, and so is `image.fits.gz`. Every
output, record and plan refers to an image by its name, and `--image` takes it. Names must be unique within a run,
ignoring case, so two paths whose file names differ only in folder, extension or case (`a/image.asdf` and
`b/Image.fits`) are an error: a filesystem that ignores case (macOS's and Windows' defaults) would give them one output.
Observatories generally name files uniquely (by observation and time), so this only rejects files renamed to collide.
A name made only of digits is also an error, since `--image` reads digits as an index. So is a name in the form of the
run's own bookkeeping beside each output ([the rules](@ref cli)): one ending in `.running` or `.failed`, or in `.tmp-`
or `.old-` and 8 letters or digits, case insensitive. No observatory names files that way.

**Choosing the loader.** The images of a run may be of different kinds, Roman L2 files and other FITS images
mixed, and each is read by its own loader. `[images].loader` chooses how:

- `"auto"` (the default): each file goes to its loader by its content. An ASDF file with Roman's tags goes to the
  Roman loader. A FITS file goes to the FITS loaders, of which there is one so far, the generic one; loaders for
  particular observatories (HST, DECam, ...) will be chosen among by the file's header and name. A file no loader
  takes is an error naming it.
- A loader's name (`"roman"`, `"generic_fits"`): every file goes to that loader, and one it cannot read is an error.

Each loader's options are its own table (`[images.roman]`, `[images.generic_fits]`), which applies to the images
that loader reads, so one run can hold images read by different loaders with different options. Images read by the
same loader share its options.

A stage that needs only where the images are on the sky (`query`, and `plan`) reads each image's *footprint*: its
size and its WCS, without its pixels. Of the loaders' options, only the generic FITS loader's `science` decides it (the
HDU whose header holds the WCS). The footprints are implemented, for both loaders
([`query`'s footprints](@ref cli_query_footprints)), and so are both loaders' pixels ([`photometry image`](@ref cli_photometry_image)).

## [Epochs](@id cli_images_epoch)

Every image has an epoch, defined as the middle of its exposure; CrowdPhot uses the Modified Julian Date (MJD) in UTC.
The file loaders parse appropriate epochs from input images when their metadata matches conventional standards. Centralizing
the parsing of the epoch in the load stage means that every stage that loads an image gets the same epoch, and
`photometry joint` needs no earlier stage's
outputs for it. It is the time the per-image astrometric fit carries Gaia stars to, the time `register` moves matched
detections from, and the time `photometry joint`'s `epoch` statistic averages.

- Roman: halfway between the file's `meta.exposure.start_time` and `meta.exposure.end_time`.
- Generic FITS: the header's keywords for it ([the generic FITS loader](@ref cli_generic_loader)).

A file's times are in the time scale it states: for a FITS header its `TIMESYS` keyword (UTC when absent, as the FITS
standard has it), for a Roman file the scale of its tagged times. The loader converts them to UTC: TAI by the leap
seconds before the date (LeapSeconds.jl), TT by TAI = TT - 32.184 s, GPS by TAI = GPS + 19 s, TDB as TT (they differ by
less than 2 ms), and TCG and TCB by the IAU's rate definitions to TT and TDB. Any other scale (UT1, or a local clock) is
an error naming it. UTC follows ERFA's (and astropy's) conventions: a UTC MJD is ERFA's quasi-Julian date, whose day
that ends with a leap second has 86401 seconds, and the middle of an exposure is found in TAI, which has no leap
seconds, so an exposure spanning one has the same epoch as astropy gives. A time of 23:59:60 is accepted only during a
leap second.

An image without one is an error only in a stage that needs it.

## [The Roman loader](@id cli_roman_loader)

The Roman loader reads an L2 `_cal.asdf` file: data and errors times the pixel area map (`area`), weights `1 / err²`,
zero where the DQ flags a pixel, the file's GWCS, and the photometric calibration. Its options are the
`[images.roman]` table:

| Key | Default | Meaning |
|:--|:--|:--|
| `dq_flags` | the loader's | the DQ bit names that mask a pixel |
| `bad_pixels` | `false` | also mask defects the DQ does not flag (heuristics) |
| `ramp_weights` | `"optimal"` | `"optimal"`: the file's data; `"uniform"`: the uniformly weighted ramp fit |
| `area` | `"wcs"` | the pixel area map: `"wcs"` computes it from the file's GWCS (each pixel's solid angle over the file's nominal pixel area); `"crds"` takes the CRDS area reference file, rescaled to the file's nominal pixel area |
| `scale_err` | `true` | weights ``1/(\sigma \cdot \mathrm{PAM})^2``, as the data are multiplied by the pixel area map |
| `mag_system` | `"ab"` | the magnitudes' system: `"ab"`, or `"vega"`, with Roman's own AB-Vega offsets from the CRDS `abvegaoffset` reference file (an older context without that reference type is an error naming it). Roman publishes no ST conversion, so `"st"` is an error ([Units](@ref cli)) |
| `crds_context` | `"file"` | the CRDS context of the ePSF and, with `area = "crds"`, the area map (with `mag_system = "vega"`, the AB-Vega offsets): `"file"`, each file's own context from its metadata; a context's file name (`"roman_0093.pmap"`); a date, `"2026-11-30"` (UTC, a time may follow: `"2026-11-30T12:00"`), for the context current then; or `"latest"` for the newest context. A date or `"latest"` is recorded as the context it resolves to when a command starts. *A past date or a file name is the recommended choice*: it keeps a long run's references if CRDS publishes a new context and prevents completed stages from being flagged as stale after a context update. With `"latest"`, or a date to come, every finished image becomes stale whenever CRDS publishes a new context, which it does often, even when that image's ePSF and area map (the only parts we use) are unchanged |

The two `area` choices agree in shape to a few parts in a million, and in level to a few parts in ten thousand on
real data. Each image's record names the choice, and with `"crds"` the map's file.

The image's starting PSF (by default its CRDS ePSF) is chosen by the stage that fits it,
`[photometry.image.psf]` ([`photometry image`](@ref cli_photometry_image)).

## [The generic FITS loader](@id cli_generic_loader)

The generic FITS loader reads a FITS image without instrument-specific calibration: fluxes come out in the image's
own data units and magnitudes are instrumental (see [Units](@ref cli)). Its options are the `[images.generic_fits]`
table, the same for every image it reads, so those images' headers must hold the same information under the same
keywords. Images whose headers differ (from different instruments, for example) need homogenizing first, by copying their
values into common keywords.

The keywords are looked up in the science HDU's header. When that HDU is an extension whose header has `INHERIT = T`
(the FITS convention by which an extension inherits the primary header's keywords, as HST's and JWST's files declare),
a keyword it lacks is also looked up in the primary header, where such files keep the band and the times. The WCS is
always the science HDU's own.

FITS files may be compressed: tile-compressed (`.fits.fz`), or gzip-compressed with a name ending in `.fits.gz`,
`.fit.gz` or `.fts.gz`. CFITSIO decompresses a gzip file whole on opening it, even to read only its header, so for
large images tile compression is much the faster.

Its options are of two kinds. A fact about the image (its band, time, gain, read noise or saturation level) is read
from the image's header, and its option, named `*_key`, gives the header keyword; a keyword the header lacks is an
error naming it, raised only by a stage that needs the value. A choice the file cannot make (which HDU, the
zeropoint of instrumental magnitudes, the masks, how errors are made) is given as a value.

| Key or table | Default | Meaning |
|:--|:--|:--|
| `science` | the first HDU with an image | the HDU (name or number) holding the data; its header holds the WCS |
| `band_key` | `"FILTER"` | the keyword holding the band |
| `time_key` | below | the keyword holding the middle of the exposure: an MJD (a number) or an ISO 8601 time (UTC) |
| `start_time_key`, `exposure_time_key` | below | the keywords holding the exposure's start (as `time_key`) and length (s): the epoch is the start plus half the length |
| `saturate_key` | none | the keyword holding the level at or above which a pixel is masked |
| `zeropoint` | `0` | instrumental magnitudes ``m = \mathrm{zeropoint} - 2.5 \log_{10} f`` |
| `bad_pixels` | none | a mask, nonzero pixels masked: an HDU (name or number), or a file (a path, which may contain `{name}` and `{band}`) |
| `[images.generic_fits.errors]` | required | how the per-pixel errors are made ([below](@ref cli_errors)) |

With none of the time keys set, the epoch ([Epochs](@ref cli_images_epoch)) is the header's `MJD-AVG`, else its
`DATE-AVG` (the FITS standard's keywords for the middle of the exposure), else `DATE-OBS` plus half of `EXPTIME`.
Setting `time_key` replaces that order with its keyword; setting `start_time_key` and `exposure_time_key` replaces it
with the start plus half the length. Setting `time_key` and either of the other two is an error. A keyword you set
whose value cannot be read is an error in `load_image`; of the standard keywords, one that cannot be read (a
`DATE-OBS` holding a date without a time, as older files do) is passed over.

A name in `bad_pixels` or an error `map` is an HDU of the image's file when the file has an HDU of that name
(`EXTNAME`, ignoring case), and otherwise a file, whose first 2-dimensional image is read. A path may contain `{name}`,
replaced by each image's name, and `{band}`, by its band, so that each image can have its own file
(`bad_pixels = "masks/{name}_bpm.fits"`); a path without them is the same file for every image, a detector's
bad-pixel mask, for example.

The WCS is the science HDU's FITS WCS, so `pixel_origin = 1`. `flux_unit` is the header's `BUNIT` when it has one,
else `"data"`. A generic image has no PSF of its own: its starting PSF is given to the stage that fits it,
`[photometry.image.psf]`.

### [Errors](@id cli_errors)

The fit needs every pixel's error. The `[images.generic_fits.errors]` table chooses how they are made, with `source` one
of three values; there is no default, and a missing source or keyword is an error. Errors are made once, when the
image is loaded, and are fixed during the fit. They use the run-wide background options (`[loop.background]`), not
a stage's override, so every stage that loads the image makes the same errors.

- **`source = "map"`**: an error map, used as given. `map` names the HDU (name or number) or the file (a path, as
  `bad_pixels`'s), and `type` what it holds: `"rms"`
  (``\sigma``), `"variance"` (``\sigma^2``) or `"inverse_variance"` (``1/\sigma^2``), in the data's units. Relative
  weight maps (such as a drizzle `WHT`, proportional to exposure time) are not accepted: they need scaling to an
  absolute level first.
- **`source = "measured"`**, as SExtractor: the background noise is measured from the image itself.
  In a crowded field the measured RMS is biased high by stars.
  ```math
  \sigma^2 = \sigma_\mathrm{bkg}^2 + \frac{\max(d - B, 0)}{g},
  ```
  with ``d`` the data, ``B`` and ``\sigma_\mathrm{bkg}`` the background level and its RMS (`Background2D`), and
  ``g`` the effective gain, counts per data unit, from the header keyword `gain_key`. For data
  in a rate (counts per second), that is the detector gain times the exposure time: `gain_key` may be a list of
  keywords, whose values are multiplied (`gain_key = ["GAIN", "EXPTIME"]`).
  The Poisson term is the sources' own: ``d - B`` is the signal above the background, floored at 0 where noise
  takes a pixel below it, as SExtractor does. This works the same on data whose sky has been subtracted, since the
  sky's noise is in the measured ``\sigma_\mathrm{bkg}`` either way.
  The gain must be positive, and so must a product of keywords; a header gain of 0 or less is an error naming the
  keyword and its value. `poisson = false` (default `true`) drops the Poisson term, and with it the gain, leaving
  background-only errors that are too small for bright sources.
- **`source = "detector"`**, as DOLPHOT: the variance from the pixel's own counts and the read noise.
  ```math
  \sigma^2 = \frac{\max(d, B)}{g} + \frac{r^2}{g^2},
  ```
  with ``r`` the read noise in electrons, from the header keyword `read_noise_key`, and ``g``
  the gain as above. The data must
  still contain the sky, in units where ``d / g`` is counts. The background level ``B`` only floors the Poisson
  term where noise pushes a pixel below it. Crowding cannot bias it, since nothing is measured from the pixels'
  scatter; it is wrong for data whose sky has been subtracted.

Both computed sources are `calc_total_error`, with ``\sigma_\mathrm{bkg}`` measured or set to
``\sqrt{B/g + r^2/g^2}``.

### Masks

A pixel is masked when its data or error is not finite (an integer image's `BLANK` pixels, which are undefined, among
them), when it is at or above the level of `saturate_key`, or when
`bad_pixels` marks it. A masked pixel gets zero weight, which removes it from the fit, the detection and the background estimate alike,
and its data value is set to 0 so it stays finite.

Data-quality arrays that are not simple boolean masks (e.g., WFC3/IR's `DQ`) cannot be used as masks in CrowdPhot
without special handling, as by default CrowdPhot would mask every nonzero pixel. Such data-quality arrays need a
boolean mask derived from the chosen bits first, written as a file `bad_pixels` names.

A mask or error map from a file, not an HDU of the image's file, is one of the image's inputs: its content hash is in
the record of each stage that loads the image, so changing the file makes those images' results stale.

## [Loaders in Julia](@id cli_images_julia)

Each loader is a module (`CrowdPhot.Roman`, `CrowdPhot.GenericFITS`, and later others) with the same three functions,
which are not exported and are called qualified (`Roman.load_image`):

- `recognizes(path)`: whether the file is this loader's, from a cheap look at its content;
- `load_metadata(path; ...)`: the image's metadata, read without its pixels: its size and `to_sky` (its footprint), band,
  epoch, and observer, with `nothing` or `NaN` for what the file lacks;
- `load_image(path; ...)`: the same metadata, read by the same code, and the image's pixels (below); a fact every fit
  needs that the file lacks is an error here, not in `load_metadata`.

Their keyword arguments are the loader's table's keys, so the command line passes its tables through, after resolving
what needs a service (for `[images.roman]`, `area = "crds"` and `crds_context` become the CRDS area file's path), and a
Julia user gets the same images without a configuration file. A loader function may also take keywords the
configuration does not expose (the Roman loader's `uniform_jumps`):

- the Roman loader, [`CrowdPhot.Roman.load_image`](@ref)`(path; ...)`, with the keys of `[images.roman]`;
- the generic FITS loader, [`CrowdPhot.GenericFITS.load_image`](@ref)`(path; ...)`, with the keys of
  `[images.generic_fits]`, `errors` the `[images.generic_fits.errors]` table as a `NamedTuple`, and `background` the
  run's background options, which `source = "measured"` needs.

A string option is always what its key says: a `*_key` is the name of a header keyword, and every other string is a
value. Paths with `{name}` and `{band}` are resolved by the loader, which knows both.

**What a loader returns.** Every loader returns the same resolved facts about the image, so a stage never needs to know
which loader read it:

| Field | Meaning |
|:--|:--|
| `name` | the image's name ([Images](@ref cli_images)) |
| `data` | the image, 0 where `weight` is 0 |
| `weight` | each pixel's inverse variance, 0 where the pixel is unusable (masked, or its data or error not finite, or its error not positive): what the fitters take |
| `to_sky` | the map `(y, x) -> (ra, dec)` (1-based pixels, degrees) |
| `pixel_origin` | the origin of the WCS's pixels, in which outputs give positions: 0 for a GWCS (Roman), 1 for a FITS WCS ([Pixel coordinates in outputs](@ref cli)) |
| `band` | the band, a string |
| `epoch` | the middle of the exposure, MJD (UTC) ([Epochs](@ref cli_images_epoch)); `NaN` when the file does not give it |
| `observer` | the observatory's barycentric position for parallax (AU, ICRS axes), or `nothing` when the file does not give it: the astrometric fit then takes Earth's center, or for Roman 1.01 times Earth's distance from the Sun, with a warning ([the reference](@ref cli_reference_gaia)) |
| `flux_unit`, `mag_system`, `zeropoint` | the units of the fluxes a fit of the image gives ([Units](@ref cli)); `load_image` only, since they can depend on its options (the Roman loader's `area`) |
| `flux_scale` | `load_image` only: the image's data units per unit of `flux_unit` (`JointImage`'s `flux_scale`) |
| `meta` | the file's own metadata (the ASDF `meta` tree, or the science HDU's header) |

A loader may return more, documented with it: the Roman loader also returns its DQ selection (`dq`), the error and
Poisson variance arrays, the detector, and the calibration to Jy.

**Facts the file lacks.** A fact every fit needs (the band, the WCS, and the gain or read noise where the errors need
them) is an error in `load_image`, naming the keyword and the file; `load_metadata` reads the file without it. An optional fact (the epoch, the saturation level) the file
lacks is `NaN`, or no masking for the saturation level, and the stage that needs it raises the error. A `*_key` set to
`nothing` reads nothing: the loader returns `nothing` for that fact, for a Julia user who supplies it.

**Literal values** are not loader options. A Julia user who knows a value the file does not hold changes the result
(`merge(img, (; band = "F606W"))`) or gives it to `JointImage`, which takes the band and epoch as values.

**Choosing the loader.** [`CrowdPhot.image_loader`](@ref)`(path)` returns the loader for a file by its content, asking
each loader module's `recognizes` with the generic FITS loader last, as `[images].loader = "auto"` does; a file no
loader recognizes is an error naming it. [`CrowdPhot.load_metadata`](@ref)`(path; loader = :auto, roman = (;),
generic_fits = (;))` and [`CrowdPhot.load_image`](@ref) (with the same arguments) call that loader's function, each
loader's options given as its table. The command line's reading of an image is these functions with its tables.

## [PSF files](@id cli_psf_files)

PSF files are read for an image's starting PSF (`[photometry.image.psf].file`) and, by the later stages, for the
ePSF `photometry image` wrote (its [`psf.fits`](@ref cli_psf_output)). The format of a file is detected from its
contents:

| Format | Detected by | Read as |
|:--|:--|:--|
| STPSF grid (as STPSF's `psf_grid` writes, and as CrowdPhot writes its own) | FITS: `OVERSAMP` and `DET_YX0` in the primary header | the nodes of the primary HDU's cube, at their `DET_YX` positions, as they are |
| Roman CRDS ePSF | ASDF: the `roman` tag of an ePSF reference file (`…/reference_files/epsf-…`) | its nodes for the chosen spectral type and defocus ([`photometry image`](@ref cli_photometry_image)) |
| STDPSF (Anderson's ePSFs, one detector) | FITS: `NXPSFS`, `NYPSFS` and `IPSFX01` in the primary header | the nodes of the primary HDU's cube at the `IPSFX`, `JPSFY` grid (1-based image pixels), oversampling 4, each stamp scaled to sum to 16 ([`read_stdpsf`](@ref CrowdPhot.PSF.read_stdpsf)) |

A file matching no format, or more than one, is an error naming what was found; `[photometry.image.psf].format`
(`"stpsf"`, `"stdpsf"` or `"roman"`) overrides the detection.

**A PSF the same everywhere on the image** is a grid of one node: from STPSF, `psf_grid` with `num_psfs = 1`, which
puts the node at `psf_location` and writes a cube of one stamp. STPSF's single PSFs (`calc_psf`'s files) are not
read: they are optical PSFs, not yet integrated over the detector's pixels, while `psf_grid` makes a node ready to
use.

- **Positions.** `DET_YX<i>` is `(y, x)` in 0-based detector pixels, converted when read (for Roman, STPSF's detector
  includes the 4-pixel reference border an L2 image lacks, so L2 pixel = value + 1 − 4). How the positions are matched
  to the stamps is in [`read_stpsf`](@ref CrowdPhot.PSF.read_stpsf).
- **Normalization.** CrowdPhot's ePSF stamps sum to the oversampling factor squared, as STPSF grids' do.
- **An STPSF grid is used as it is.** STPSF builds each node from one of `calc_psf`'s images, chosen when the grid is
  made (with distortion or without; its header's `DISTORT` says which), convolves it with the detector's pixel
  response, adds interpixel capacitance where it adds distortion, and scales it to sum to the oversampling factor
  squared: each node is already an effective PSF.
- **Centering.** A stamp's star is at its central sample, between two samples when the stamp has an even number of
  them (as with Roman's oversampling of 4), which is where photutils and CrowdPhot's `ImagePSF` put it. For stamps an
  even number of native pixels across, STPSF adds half a pixel to `DET_YX` (only the node's position, not where its
  star is in its stamp). Checked on STPSF's own Roman grids: evaluated where every pixel center falls on a sample,
  CrowdPhot and photutils agree to 1e-17.

Chromatic PSFs (one per source spectrum, as Roman's CRDS ePSFs hold) are not supported: an image has one PSF.

## [Planned, not in the first release: HST, multi-detector STDPSF, and multi-extension images](@id cli_planned_hst)

These add to the loaders above without changing them.

- **Multi-extension images.** HST's `_flc` and `_flt` files hold one image per chip (an ACS/WFC file holds chip 2 in
  `SCI,1` and chip 1 in `SCI,2`), so reading them needs images that name an extension.
- **STDPSF files of several detectors.** Files of one detector are read (above). Some hold several detectors in one
  grid over one frame covering them all: HST WFPC2 (4), ACS/WFC (2), WFC3/UVIS (2), and JWST NIRCam's
  short-wavelength channel (8), some with their grid in `IPSFXA5`-style keys. Reading them would take the detector's
  share of the nodes and shift their positions into its pixels, choosing the detector from the image's header.
