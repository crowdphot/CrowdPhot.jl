```@meta
CurrentModule = CrowdPhot.Roman
```

# [Roman](@id cli_roman_loader)

The Roman loader reads an L2 `_cal.asdf` file: data and errors times the pixel area map (`area`), weights `1 / err²`,
zero where the DQ flags a pixel, the file's GWCS, and the photometric calibration. Its epoch is halfway between the
file's `meta.exposure.start_time` and `meta.exposure.end_time`. The loader is the
`CrowdPhot.Roman` submodule, whose other tools (CRDS ePSFs, the filters' band limits) are on [Roman tools](@ref roman).

## Configuration

The loader's options are the `[images.roman]` table:

| Key | Default | Meaning |
|:--|:--|:--|
| `dq_flags` | the loader's | the DQ bit names that mask a pixel |
| `bad_pixels` | `false` | also mask defects the DQ does not flag (heuristics) |
| `ramp_weights` | `"optimal"` | `"optimal"`: the file's data; `"uniform"`: the uniformly weighted ramp fit (below) |
| `area` | `"wcs"` | the pixel area map: `"wcs"` computes it from the file's GWCS (each pixel's solid angle over the file's nominal pixel area); `"crds"` takes the CRDS area reference file, rescaled to the file's nominal pixel area |
| `scale_err` | `true` | weights ``1/(\sigma \cdot \mathrm{PAM})^2``, as the data are multiplied by the pixel area map |
| `mag_system` | `"ab"` | the magnitudes' system: `"ab"`, or `"vega"`, with Roman's own AB-Vega offsets from the CRDS `abvegaoffset` reference file (the zeropoint is 31.4 less the band's offset; an older context without that reference type is an error naming it). Roman publishes no ST conversion, so `"st"` is an error ([Units](@ref cli)) |
| `total_fluxes` | `true` | fluxes returned are calibrated totals: the PSF a fit starts from is calibrated with the CRDS `apcorr` file's encircled energies (below); `false` uses the PSF in its own normalization, and does not ask CRDS for `apcorr` |
| `crds_context` | `"file"` | the CRDS context used to resolve necessary references (e.g., the ePSFs, encircled energies (`apcorr`), area maps, and AB-Vega offsets, when required); `"file"`, uses each file's own context from its metadata; a context's file name (`"roman_0093.pmap"`); a date, `"2026-11-30"` (UTC, a time may follow: `"2026-11-30T12:00"`), for the context current then; or `"latest"` for the newest context. A date or `"latest"` is recorded as the context it resolves to when a command starts. *A past date or a file name is the recommended choice*: it keeps a long run's references if CRDS publishes a new context and prevents completed stages from being flagged as stale after a context update. With `"latest"`, or a date to come, every finished image becomes stale whenever CRDS publishes a new context, which it does often, even when that image's references (the only parts we use) are unchanged. Each record states the context and the references taken from it (`crds`), beside the context the file was calibrated with ([How each image was made](@ref cli_image_provenance)) |

The two `area` choices agree in shape to a few parts in a million, and in level to a few parts in ten thousand on
real data. Each image's record names the choice, and with `"crds"` the map's file.

**Ramp weights.** A file's `data` is romancal's optimally weighted fit to each pixel's ramp, which leaves out the parts
of a ramp it flags as cosmic-ray jumps. That fit can also flag jumps in the cores of bright stars, and because the
pointing moves slightly during an exposure, a bright star measured from only part of its exposure is shifted, by a
different amount in each image. `"uniform"` takes the uniformly weighted fit (`data + dumo`), which keeps the whole
ramp. On a pixel flagged as a jump, the loader keeps the uniform value unless it differs from the optimal one by far
more than the pixel's noise, as a real cosmic ray does, and then keeps the optimal value. A saturated pixel always
keeps the optimal value: `dumo` includes the readings after the pixel saturated, where its signal stopped rising, so the
uniform value is too low, and a partly saturated star's flattened core would be fitted as a fainter star with spurious
neighbors. Use `"uniform"` when bright
stars' positions matter, as in `register`. With either choice the loader's errors are the file's `err`, which
describes the optimal fit, so with `"uniform"` the errors of faint sources are somewhat optimistic.

The image's starting PSF is chosen by the stage that fits it, `[photometry.image.psf]`
([The starting PSF](@ref cli_starting_psf)); by default it is the image's CRDS ePSF, with the file's extended PSF grafted
on to 45 px (`extended`, `extent`). Its cutoff for the band prior is
its filter's, from Roman's aperture, its pixel scale, and the filter's short-wavelength edge ([Roman tools](@ref roman)).

### [Roman's extended PSF](@id cli_roman_extended)

These are keys of `[photometry.image.psf]` ([The starting PSF](@ref cli_starting_psf)). A CRDS ePSF file's nodes hold
the PSF within about 12 px (the newer, empirical ones taper to zero beyond); its extended PSF, one model of the whole
detector, reaches hundreds of pixels. With `extended` (the default) the reader grafts it onto every node out to
`extent`, so that a bright star's far wings and spikes are in its model, not left in the data where they raise the
background and are detected as sources ([`crds_gridded_epsf`](@ref CrowdPhot.Roman.crds_gridded_epsf)). Sources are
rendered that far only when bright enough for it (`model_rad = "auto"`), and the PSF's flux calibration, within 12 px,
is unaffected. A PSF file given as `file` gets the image's CRDS ePSF's extended PSF grafted on too, so the CRDS ePSF is
then read as well ([`graft_extended`](@ref CrowdPhot.Roman.graft_extended)): an STDPSF file (J. Anderson's ePSFs,
empirical cores reaching about 12.5 px from the star) as a CRDS file's empirical nodes are (kept within 7.5 px, blended
linearly into the extended PSF out to 12.5 px, the extended PSF scaled to each node's light within 12 px), and an STPSF
grid, a whole optical model, as an older CRDS file's nodes are: its table kept as it is to half a pixel inside its edge,
the extended PSF scaled to the same light within that square, blended in over the last half pixel, and alone from the
table's edge out to `extent` (a grid that reaches `extent` is left as it is). A CRDS file given as `file` gets its own
extended PSF. The bootstrap grafts the same extended PSF onto the ePSF it builds ([`wings`](@ref cli_bootstrap)), which
needs the bootstrap's `oversampling` to be the CRDS file's, 4. `extended = false` keeps the nodes as the file stores
them, as romancal uses them, and a bootstrap's ePSF ends at its `size`.

The extended PSFs of some CRDS files are stored rotated by 180 degrees against their nodes. CrowdPhot decides which from
the file's description or, when that names no STPSF version, by comparing the two ([`crds_epsf_orientation`](@ref
CrowdPhot.Roman.crds_epsf_orientation)). When the comparison is unclear, the image fails with an error naming the file,
and `extended_orientation` decides it, for example `extended_orientation = {"roman_wfi_epsf_0354.asdf" = "rotated"}`. An
entry applies wherever that file's extended PSF is read: the start, the wings of the bootstrap or of a PSF file, and
`spike_ratio`'s, in `photometry image` and in `photometry joint`. Each entry is an input of the images that read its
file, so changing it makes only those images stale. An entry for a file that no image reads is not used, with a warning,
so a run cut down to some of its images keeps its configuration.

**`spike_ratio`: supported.** With `spike_ratio` among a stage's `columns`, the image also carries its CRDS ePSF's whole
extended PSF, for the IPC and pixel integration that `[photometry.image.psf]` chooses. The catalog's `spike_ratio` uses
it to flag the chains of faint sources along bright stars' diffraction spikes beyond the grafted extent
([Diffraction spikes](@ref joint_spike_ratio)).

**Total fluxes.** A PSF fit measures the light the PSF holds. Most library PSFs are *not* normalized such that a PSF fit
with that model will give a true, total flux. Our implementation uses reference data to calibrate the fluxes so that
they are returned as totals when `total_fluxes = true` (the default). In this mode, the PSF a fit starts from is scaled,
node by node, so that its light within 1.32″ of its center on the sky (about 12 px) is the fraction of a star's light
the CRDS `apcorr` file puts there for the image's band ([`calibrate_psf`](@ref)). A PSF that does not reach that circle
is an error: a model or a bootstrap needs a `size` of at least about 12 px divided by its FWHM. The totals are only as
accurate as the `apcorr` curve beyond 1.32″, and each file's description says how its curve was made. With `total_fluxes
= false`, a PSF is used in its own normalization, as for a PSF a user has already calibrated. When `total_fluxes =
true`, the record holds the radius (arcsec), the encircled energy, and each node's multiplicative factor
(`psf_calibration`), and the record names the `apcorr` file among the CRDS references. After a refined fit, the fluxes are corrected for the refinement as
[Refinement during the fit](@ref cli_psf_refine) describes.

## Reading Level 2 data in Julia

[`load_image`](@ref) reads a WFI Level 2 (calibrated rate) file and returns its
science array, error array, Poisson variance, a boolean bad-pixel mask
built from the file's DQ array, and each pixel's weight, and it calibrates them
for photometry with each pixel's area. (It was called `load_l2`, a name that still works, deprecated.)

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
real Roman data the two routes agree to 0.034%, uniformly, and in shape to a few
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

## Files streamed from MAST

A command-line run streams its images from MAST's archive with `[images].source = "mast"`, listing the files' names
as they are ([Streaming from MAST](@ref cli_images_mast)). The loader reads each file over the network into memory
instead of from disk, with the same results as from a local copy of it. In Julia, the path `mast:<file name>` names
such a file. [`load_metadata`](@ref) reads only the file's head (its ASDF tree), and [`load_image`](@ref) the whole
file.

```julia
img = Roman.load_image("mast:r0105501001001001001_0001_wfi02_f213_cal.asdf")
CrowdPhot.mast_identity("mast:r0105501001001001001_0001_wfi02_f213_cal.asdf").calibration_software_version   # "1.2.0"
```

[`provenance`](@ref) gives the three values that say how a file was made, `sdf_software_version`,
`calibration_software_version` and `crds_context`. It reads them from a local file's ASDF tree alone, and for a `mast:`
path from the identity the process read. The command line copies them into each unit's record ([How each image was
made](@ref cli_image_provenance)).

## Public API

```@docs
load_image
uniform_delta
load_area
load_metadata
recognizes
provenance
jansky_per_flux_unit
abvega_offset
encircled_energy
calibrate_psf
DQ_FLAGS
dq_mask_value
parse_dq_mask
bad_pixel_mask
```
