```@meta
CurrentModule = CrowdPhot.GenericFITS
```
# [Generic FITS](@id cli_generic_loader)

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

## Configuration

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

The image's detector is read from the header's `INSTRUME` and `DETECTOR`, with `CCDCHIP` appended to the detector when
the header has it (`WFC1` for chip 1 of ACS/WFC). It gives each detector its own [common part](@ref register_common) in
`register`, and it is what `{detector}` stands for in a PSF path. A header without these keywords leaves it unset.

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
else `"data"`. A generic image has no PSF of its own and no band limit: its starting PSF is given to the stage that
fits it, `[photometry.image.psf]` ([The starting PSF](@ref cli_starting_psf)).

## [Errors](@id cli_errors)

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

## Masks

A pixel is masked when its data or error is not finite (an integer image's `BLANK` pixels, which are undefined, among
them), when it is at or above the level of `saturate_key`, or when
`bad_pixels` marks it. A masked pixel gets zero weight, which removes it from the fit, the detection and the background estimate alike,
and its data value is set to 0 so it stays finite.

A data-quality array of bits, as most observatories' are, cannot be `bad_pixels` as it is, since every nonzero pixel
would be masked, including those whose bits mark a correction rather than a bad pixel. It needs a boolean mask derived
from the chosen bits first, written as a file `bad_pixels` names. A loader for the instrument reads its DQ itself.

A mask or error map from a file, not an HDU of the image's file, is one of the image's inputs: its content hash is in
the record of each stage that loads the image, so changing the file makes those images' results stale.

## `spike_ratio`

Not supported. The loader has no extended model of the PSF, so asking for the catalog's
`spike_ratio` ([Diffraction spikes](@ref joint_spike_ratio)) for its images is an error.

## In Julia

The loader is the `CrowdPhot.GenericFITS` submodule; its keyword arguments are the keys above.

```julia
using CrowdPhot: GenericFITS

im = GenericFITS.load_image("D00350139_i_c12_r2149p01_immasked.fits.fz"; science = "SCI", band_key = "BAND",
                            saturate_key = "SATURATE", bad_pixels = "MSK",
                            errors = (; source = :map, map = "WGT", type = :inverse_variance))
im.data, im.weight     # Float32, (y, x); weight 0 where the pixel is unusable
im.band, im.epoch      # "i", the middle of the exposure (UTC MJD)
```

An array on an image's pixels (a fit's residual, say) is written with the image's WCS by `write_image`, so that it
lines up with the image.

```@docs
recognizes
load_metadata
load_image
has_hdu
write_image
```
