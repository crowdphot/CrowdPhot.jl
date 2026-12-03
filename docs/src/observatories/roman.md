```@meta
CurrentModule = CrowdPhot.Roman
```

# [Roman](@id roman)

Everything specific to the Nancy Grace Roman Space Telescope lives in the
`CrowdPhot.Roman` submodule.

## Reading Level 2 data

[`load_image`](@ref) reads a WFI Level 2 (calibrated rate) file and returns its
science array, error array, Poisson variance, a boolean bad-pixel mask
built from the file's DQ array, and each pixel's weight, and it calibrates them
for photometry with each pixel's area. (It was called `load_l2`, a name that still works, deprecated.) It is not
exported: like every loader's `load_image` and `load_metadata`, it is called qualified, `Roman.load_image`.

```julia
using CrowdPhot: Roman

l2 = Roman.load_image("r0000101001001001001_0001_wfi01_cal.asdf")
l2.data          # Matrix{Float32}, in (y, x) order, times the pixel area map
l2.dq            # BitMatrix, `true` where the pixel is flagged
l2.weight        # Matrix{Float32}: 1 / err², 0 where the pixel is unusable
l2.jy_per_unit   # Jy per unit of `data`
l2.band, l2.detector, l2.start_time, l2.to_sky      # from the file's metadata and GWCS
```

A pixel is unusable where its DQ flags are set (`dq`), or its data or error is
not finite, or its error is not positive: its weight is 0 and its data 0, so it
stays finite. `weight` is what the fitters take.

The pixel area map (`area`) is, by default, computed from the file's GWCS: each
pixel's solid angle divided by the nominal pixel area `meta.photometry.pixel_area`,
which the calibration multiplies back. It needs no reference file. It can instead be
the path of the CRDS area reference file, or a matrix. A CRDS map is relative to a
nominal pixel area of its own, so `load_image` rescales it to the file's, and warns when
the two differ by more than 1e-4. (They agree in real data. Some simulated files
differ: one romanisim file was 1% apart from the older map paired with it.) On
commissioning data the two routes agree to 0.034%, uniformly, and in shape to a few
parts in a million. `data` and `err` are multiplied by the map (`err` only with
`scale_err = true`, the default), and `jy_per_unit` converts the data to janskys.
`area = nothing` returns the file's arrays as they are, without a calibration. `band`, `detector`, `start_time`
(a `DateTime`) and `to_sky` (the GWCS, as in [`load_metadata`](@ref)) are read
from the file's `meta`, which is returned whole as well.

Roman files are written in Python/C dimension order, and ASDF.jl reads arrays
back in reverse, so every array is transposed on the way out into CrowdPhot's
`(y, x)` convention. You shouldn't have to do any additional transposition
of the matrices or output pixel positions.
`dq` is `true` for bad pixels, matching the `bkg_mask`
convention of [`CrowdPhot.fit_all_stars_multipass`](@ref), so it can be passed
straight through.

Which flags count as unusable is the `dq_flags` keyword.
See [Data quality flags](@ref roman_dq) below. With `bad_pixels = true`,
`load_image` also marks unusable pixels that the DQ array does not
flag, with [`bad_pixel_mask`](@ref); this is mostly needed for `romanisim`
simulations, whose DQ arrays may miss defective pixels.
`ramp_weights = :uniform` returns the uniformly weighted ramp fit instead of
the optimally weighted one. romancal's uniform fit keeps the cosmic rays the
optimal fit removed, so on JUMP_DET pixels [`uniform_delta`](@ref) keeps the
uniform value only where it is within a cosmic ray's worth of the optimal one
(`uniform_jumps = :clip`, the default; `:keep` and `:data` keep or replace all
of them).

[`load_area`](@ref) reads a pixel area map (PAM) reference file the same way.
[`load_metadata`](@ref) reads an L2 file's metadata without its pixels: its image size and GWCS (its footprint on
the sky, [Sky areas and Gaia](@ref sky)), band, detector, and start time, by the same code `load_image` uses.

## Calibrating fluxes to AB magnitudes

A fitted flux is in the data units of the image it was measured on. Every Level 2
exposure carries its own photometric calibration information, which
[`jansky_per_flux_unit`](@ref) reads and combines into the single scalar that
converts a flux to janskys:

```julia
using CrowdPhot: Roman

l2 = Roman.load_image(path)                   # multiplies in the pixel areas; see the warning below

res = fit_all_stars_simultaneous_multipass(l2.data, psf, fit_rad; inv_var = l2.weight)

f = l2.jy_per_unit                           # Roman.jansky_per_flux_unit(l2.meta)
tbl = to_table(res;
    ABmag = abmag.(res.phot.flux .* f),
    ABmag_err = abmag_err.(res.phot.flux, res.phot.flux_err))
```

An L2 file's data are in DN/s, or in MJy/sr once romancal's flux step has
converted them (`meta.cal_step.flux = "COMPLETE"`); `jansky_per_flux_unit`
reads which from the file, so the factor is right for either.

[`CrowdPhot.abmag`](@ref) and [`CrowdPhot.abmag_err`](@ref) are generic and
documented under [Utilities](@ref). `abmag_err` takes the *uncalibrated* flux and
its error, since the magnitude error depends only on their ratio.

!!! warning
    The pixel area map must be multiplied into the image, as `load_image` does by
    default (`jy_per_unit` is `nothing` with `area = nothing`). Roman L2 data are in surface
    brightness units, so a flux fitted to an uncorrected frame is not on the
    scale this factor assumes, and the magnitudes will be wrong by a
    position-dependent amount.

## [Data quality flags](@id roman_dq)

[`DQ_FLAGS`](@ref) mirrors the `pixel` enum owned by
[`roman_datamodels`](https://github.com/spacetelescope/roman_datamodels).
[`parse_dq_mask`](@ref) turns a raw `UInt32` DQ array into a boolean mask of
the pixels carrying any of the named flags:

```julia
using CrowdPhot: Roman

bad = Roman.parse_dq_mask(dq_array; flags = (:DO_NOT_USE, :DEAD, :NON_SCIENCE))
```

An unrecognized flag name raises an `ArgumentError` and lists the valid names.

## Reading CRDS ePSF reference files

[`crds_gridded_epsf`](@ref) reads a Roman CRDS ePSF reference file (an
`.asdf` file, as delivered by CRDS, e.g. `roman_wfi_epsf_*.asdf`) into a
[`GriddedPSFModel`](@ref) of [`ImagePSF`](@ref) nodes.

```julia
using CrowdPhot: Roman

model = Roman.crds_gridded_epsf("roman_wfi_epsf_0182.asdf")
```

[`is_crds_epsf`](@ref) tells such a file apart from other ASDF files (an L2 image, say) by its `roman` node's tag.

The model's nodes are placed in an L2 image's pixels (1-based, as CrowdPhot numbers them). The file gives them as
STPSF's detector positions, 0-based pixels of the full 4096 × 4096 detector with its 4-pixel reference border, so
`crds_gridded_epsf` subtracts 3: the file's 4.0, 2047.5 and 4091.0 are L2 pixels 1, 2044.5 and 4088.

## Selecting a node PSF slice

A CRDS ePSF reference file tabulates PSFs on a grid of detector positions,
for several **spectral types**, and for several degrees of **defocus** -- a
5-dimensional array. `crds_gridded_epsf` selects one 2D stamp per grid
node (for a chosen `spectral_type` and `defocus`) to build the
`GriddedPSFModel`:

```julia
model = Roman.crds_gridded_epsf(path; spectral_type = "G2V", defocus = 0, psf_subtype = "psf")
```

- `spectral_type` (default `"G2V"`) selects the spectral-type slice by name,
  matching the file's own `meta.spectral_type` list (typically
  `["A0V", "G2V", "M5V"]`). The default matches
  [`romanisim`](https://github.com/spacetelescope/romanisim)'s own default
  PSF selection.
- `defocus` (default `0`, i.e. in-focus) selects the defocus-waves slice by
  value, matching the file's own `meta.defocus` list.
- `psf_subtype` (default `"psf"`) selects between `"psf"` (includes the
  detector's interpixel-capacitance response) and `"psf_noipc"` (without
  it). The single, non-gridded `"extended_psf"`/`"extended_psf_noipc"`
  stamps are not supported by `GriddedPSFModel` as they are not sampled on
  a grid of positions; the correct representation is an [`ImagePSF`](@ref)
  which can be built directly from `ASDF.load(path)["roman"]["extended_psf"][]`
  if you need it.

An invalid `spectral_type`, `defocus`, or `psf_subtype` raises an
`ArgumentError` listing the values actually available in the file.

## `oversample` is not a keyword argument

Every node `ImagePSF`'s `oversampling` is always read from the file's own
`meta.oversample` field, and is **not** an overridable keyword on
`crds_gridded_epsf`. This is a fact about how the file's stamps were
tabulated (how many oversampled subpixels correspond to one native detector
pixel), not a user preference: passing any other value would silently
mismap the stamp's coordinate grid, distorting the effective PSF rather than
resampling it. If you need a genuinely different effective oversampling
(e.g. because your science image is binned relative to the reference
file's native pixel scale), that requires actually resampling the tabulated
array, which is out of scope for this reader -- construct the
`GriddedPSFModel` by hand instead (see below).

## Normalization and pixel-response convolution

CRDS ePSF reference files may store PSF stamps in one of two conventions:

- **Optical-PSF-only** ("old format"): the stamp is the raw optical PSF as
  computed by `stpsf`, *before* convolution with the detector's pixel
  response. Such stamps sum to approximately `1` (not `oversample^2`).
- **Pixel-integrated** ("new format"): the stamp already has the detector's
  pixel response convolved in, and sums to approximately `oversample^2`.

`crds_gridded_epsf` detects which convention a file uses (following
the same heuristic as `romancal`'s `get_gridded_psf_model`: the median
per-node stamp sum, compared against `oversample^2 / 2`) and, for
old-format files only, convolves each node with the detector's pixel
response (a flat `oversample`-wide box) and rescales by `oversample^2` before
constructing the `ImagePSF`s. New-format stamps are used unchanged.

Each node `ImagePSF` is constructed with `normalize = false` (also
overridable via the `normalize` keyword): the array's own total, which is
typically slightly less than `oversample^2` (the small remaining deficit
being genuine flux in the wings beyond the finite stamp), is preserved
rather than forced to exactly `oversample^2`. This is believed to give
unbiased PSF-fitting fluxes on Roman's per-pixel-surface-brightness
(`PHOTMJSR`-style) calibration, without requiring a separate aperture
correction -- but this reasoning has not been independently confirmed
against official Roman documentation, and may be revisited.

## Escape hatch: building the model by hand

`crds_gridded_epsf` intentionally only covers the common case. For
anything it does not support (a corrected `oversample`, the extended PSF,
a non-CRDS file layout, etc.), read the file directly and construct the
`GriddedPSFModel` yourself:

```julia
using ASDF
using CrowdPhot.PSF: ImagePSF, GriddedPSFModel

af = ASDF.load(path; extensions = true, validate_checksum = false)
afr = af["roman"]
data = afr["psf"][]  # Julia order: (x, y, grid_index, spectral_type, defocus)
stamps = [ImagePSF(permutedims(view(data, :, :, i, spectral_idx, defocus_idx));
                    oversampling = afr["meta"]["oversample"]) for i in 1:size(data, 3)]
# the file's node positions are 0-based full-detector pixels: less 3 for an L2 image's 1-based pixels (above)
model = GriddedPSFModel(stamps, afr["meta"]["pixel_y"] .- 3, afr["meta"]["pixel_x"] .- 3)
```

## The filters' band limits

[`band_limit`](@ref) gives an imaging filter's optical cutoff in cycles per native pixel, the frequency above which
its ePSF has no power: `D θ / λ`, with `D = 2.36` m the aperture stop's diameter, `θ` the 0.11″ pixel scale in radians,
and `λ` the filter's short-wavelength edge. For F062, 2.36 m × 5.33e-7 / 0.48 µm = 2.62 cycles per pixel.
It is the `band_limit` of the PSF bootstrap's band prior ([`bootstrap_psf`](@ref CrowdPhot.Joint.bootstrap_psf)):
for F146, 1.36 cycles per pixel; F158, 0.91; F087, 1.66.

## Public API

```@docs
load_image
uniform_delta
load_area
load_metadata
recognizes
jansky_per_flux_unit
abvega_offset
DQ_FLAGS
dq_mask_value
parse_dq_mask
bad_pixel_mask
crds_gridded_epsf
is_crds_epsf
band_limit
```
