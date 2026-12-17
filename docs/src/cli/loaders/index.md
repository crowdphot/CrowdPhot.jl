```@meta
CurrentModule = CrowdPhot
```

# [Loaders](@id cli_loaders)

A loader reads one kind of image: its pixels, errors and masks, its WCS, band and epoch, and its photometric
calibration. `[images].loader` chooses each image's ([Images](@ref cli_images)), and each loader's options are its own
table, `[images.<loader>]`. Each loader's page gives its options, how it reads an image, the tests behind its choices
where there are any, and its Julia functions.

| Loader | Reads | Page |
|:--|:--|:--|
| `roman` | Roman WFI Level 2 files (`_cal.asdf`) | [Roman](@ref cli_roman_loader) |
| `wfc3ir` | HST WFC3/IR calibrated exposures (`_flt.fits`) | [HST WFC3/IR](@ref cli_wfc3ir_loader) |
| `generic_fits` | any FITS image, without instrument-specific calibration | [Generic FITS](@ref cli_generic_loader) |

## [Loaders in Julia](@id cli_images_julia)

Each loader is a module (`CrowdPhot.Roman`, say) with the same three functions,
which are not exported and are called qualified (`Roman.load_image`):

- `recognizes(path)`: whether the file is this loader's, from a cheap look at its content;
- `load_metadata(path; ...)`: the image's metadata, read without its pixels: its size and `to_sky` (its footprint), band,
  epoch, and observer, with `nothing` or `NaN` for what the file lacks;
- `load_image(path; ...)`: the same metadata, read by the same code, and the image's pixels (below); a fact every fit
  needs that the file lacks is an error here, not in `load_metadata`.

A loader may also provide `calibrate_psf(psf, img)`, which normalizes the PSF a fit starts from so that the fluxes
are total fluxes, by the observatory's calibration ([`CrowdPhot.calibrate_psf`](@ref) calls it, and returns the PSF
unchanged for a loader without one).

Their keyword arguments are the loader's table's keys, so the command line passes its tables through, after resolving
what needs a service (for `[images.roman]`, `area = "crds"` and `crds_context` become the CRDS area file's path), and a
Julia user gets the same images without a configuration file. A loader function may also take keywords the
configuration does not expose (the Roman loader's `uniform_jumps`). A subtable is a `NamedTuple` (the generic FITS
loader's `errors`), and each loader's page lists what it takes.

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
| `detector_offset` | optional, `load_image` only: `(y, x)`, the detector's full-frame pixels before the image's first, for a subarray; a PSF file's node positions are on the full frame, and a stage moves them onto the image by it |

A loader may return more, documented on its page.

**Facts the file lacks.** A fact every fit needs (the band, the WCS, and the gain or read noise where the errors need
them) is an error in `load_image`, naming the keyword and the file; `load_metadata` reads the file without it. An optional fact (the epoch, the saturation level) the file
lacks is `NaN`, or no masking for the saturation level, and the stage that needs it raises the error. A `*_key` set to
`nothing` reads nothing: the loader returns `nothing` for that fact, for a Julia user who supplies it.

**Literal values** are not loader options. A Julia user who knows a value the file does not hold changes the result
(`merge(img, (; band = "F606W"))`) or gives it to `JointImage`, which takes the band and epoch as values.

**Choosing the loader.** [`CrowdPhot.image_loader`](@ref)`(path)` returns the loader for a file by its content, asking
each loader module's `recognizes` with the generic FITS loader last, as `[images].loader = "auto"` does; a file no
loader recognizes is an error naming it. [`CrowdPhot.load_metadata`](@ref)`(path; loader = :auto, ...)` and
[`CrowdPhot.load_image`](@ref) call that loader's function, with each loader's options as a keyword named after it
(`roman = (; area = :wcs)`). The command line's reading of an image is these functions with its tables.

**Files on MAST.** A command-line run streams its images from MAST's archive with `[images].source = "mast"`,
listing the files' names as they are ([Streaming from MAST](@ref cli_images_mast)). The Roman and WFC3/IR loaders can
read such files. In Julia, the path `mast:<file name>` names one, and these functions read it over the network
instead of from disk. Since the file isn't on disk to look at, its loader is chosen by the file's name
([`CrowdPhot.mast_loader`](@ref)).

```@docs
image_loader
load_metadata
load_image
calibrate_psf
image_name
provenance
mast_loader
mast_identity
MAST
MAST.is_mast
```
