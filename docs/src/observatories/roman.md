```@meta
CurrentModule = CrowdPhot.Roman
```
# [Roman tools](@id roman)

The `CrowdPhot.Roman` submodule's tools beyond reading images: its CRDS ePSF reference files and its filters' band
limits. Reading Level 2 files is the [Roman loader](@ref cli_roman_loader)'s.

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

## The extended PSF

Each file also holds an extended PSF (`extended_psf`), one model of the whole detector without spatial variation that
reaches far beyond the nodes: ±455 native px, an STPSF model integrated over the pixels and convolved with the IPC
kernel.  The newer, empirical files' nodes hold the empirical ePSF within 12 px, normalized there, and taper it to
zero by about 24 px, so the light beyond 12 px (4% in F087, 7% in F146, 10% in F213) is the extended model's to
supply.  By default `crds_gridded_epsf` grafts the extended PSF onto every node
([`graft_psf`](@ref CrowdPhot.PSF.graft_psf)): within 7.5 px the node as stored, beyond 12.5 px the extended model put
on the node's flux scale (their light within 12 px), and a linear blend between, so bright stars are subtracted out to
their far wings and diffraction spikes.  The blend is wide because the empirical nodes' outer pixels fit data worse
than the extended model does; it was chosen by fits to Roman data with the references of CRDS context
`roman_0093.pmap`, and will be revisited with new references
([issue 68](https://github.com/crowdphot/CrowdPhot.jl/issues/68)).  The nodes then reach
`extent` native px (default 45, the size of the older, STPSF-based files' nodes, about 4.6 MB for 9 nodes in
Float32).  With `model_rad = :auto` (the fitting default), only stars bright enough for the far wings to matter are
rendered that far.

```julia
model = Roman.crds_gridded_epsf(path)                   # the nodes with the extended PSF grafted on, to 45 px
model = Roman.crds_gridded_epsf(path; extent = 75)      # farther, for the brightest stars' spikes
nodes = Roman.crds_gridded_epsf(path; extended = false) # the nodes as stored, as romancal uses them
wings = Roman.crds_extended_epsf(path)                  # the extended PSF alone, an ImagePSF
```

**Orientation.** PSF models made with STPSF before version 2.3.1 are rotated by 180 degrees against the detector:
STPSF applied the WFI's field-dependent wavefront error in flipped coordinates, which turns the aberrations' structure
(not the diffraction spikes) half a turn.  It was fixed in STPSF 2.3.1
([spacetelescope/stpsf#196](https://github.com/spacetelescope/stpsf/pull/196)).  The older, STPSF-made files' nodes and
all current files' extended PSFs are affected; the newer files' empirical nodes are not.  CrowdPhot lists the
affected files by name, every ePSF file CRDS has released so far, and the readers rotate their affected arrays;
[`crds_epsf_orientation`](@ref) says what they do with a file and why.  The older files' nodes are therefore returned
rotated from how they are stored.  A file not listed is used as stored.  CrowdPhot checks each new delivery when CRDS
publishes it and adds it to the list if it is affected.

Each node keeps its normalization within 12 px; the light the extended model adds beyond is extra.  Within the blend
(7.5 to 12.5 px) the model is the two's blend at that scale, which changes the light within 12 px by a little (the
difference between the node and the extended model there); Roman's flux calibration
([`calibrate_psf`](@ref CrowdPhot.Roman.calibrate_psf)) normalizes the light within 12 nominal pixels (1.32″) of the
PSF it is given, so it calibrates the grafted model as it stands.  An older, STPSF-based file's nodes are whole models out to 45 px, so they are used
as they are unless `extent` reaches farther.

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
anything it does not support (a corrected `oversample`, the extended PSF
alone, a non-CRDS file layout, etc.), read the file directly and construct the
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

## The skymap

The Roman skymap divides the sky into 4058 projection regions of about 3.2°, each a gnomonic projection holding a lattice
of skycells of 4.6′ (5000 pixels of 0.055″), whose 4.4′ cores tile the region ([`projection_regions`](@ref),
[`skycells`](@ref)). The command line's [`plan`](@ref cli_plan) reports sources by skycell core: [`skycell_at`](@ref)
finds the cell holding a sky position (in the region whose bounds hold it), and [`skycell_frame`](@ref) is a region's
north-up frame at a whole number of pixels per core, on which [`skycell_core`](@ref) gives each cell's core as a
block of whole pixels, so that tiles of neighboring cells stitch exactly. The skymap is that of the CRDS reference
`roman_wfi_skycells_0002.asdf` (`SKYCELLS_REFERENCE`), whose cells' pixel x runs west (`vparity = -1`): a name's `x` counts
cells west of the region's tangent point and its `y` cells north, each from 50.

```@docs
ProjectionRegion
projection_regions
projection_region
region_to_world
skycells
region_name
skycell_name
parse_skycell
skycell_at
skycell_frame
skycell_core
```

## Public API

```@docs
crds_gridded_epsf
crds_extended_epsf
graft_extended
crds_epsf_orientation
is_crds_epsf
band_limit
```
