"""
The width (pixels) of a Roman detector's reference-pixel border, which an L2 image leaves out: STPSF's detector pixels,
and so the node positions of CRDS's ePSF files, are 0-based pixels of the detector with it (`border` of
[`CrowdPhot.PSF.read_stpsf`](@ref) and `write_stpsf`).
"""
const REFERENCE_BORDER = 4

"""
    is_crds_epsf(path) -> Bool

Whether `path` is a Roman CRDS ePSF reference file: an ASDF file whose `roman` node is tagged as an ePSF reference
(`asdf://stsci.edu/datamodels/roman/tags/reference_files/epsf-<version>`), as CRDS delivers them.  Only the file's tree
is read, not its arrays.  An L2 image also has a `roman` node, with another tag, and is not one.
"""
function is_crds_epsf(path::AbstractString)
    isfile(path) && open(io -> String(read(io, 5)) == "#ASDF", path) || return false
    r = try
        get(_load_asdf(path).metadata, "roman", nothing)
    catch
        return false
    end
    return r isa ASDF.TaggedMapping && occursin("/reference_files/epsf-", r.tag)
end

"""
    crds_gridded_epsf(path; defocus=0, spectral_type="G2V", psf_subtype="psf",
                      origin=nothing, normalize=false,
                      pixel_integration=:exact) -> GriddedPSFModel

Read a Roman CRDS ePSF reference file (ASDF) into a `GriddedPSFModel` of
`ImagePSF` nodes.

The CRDS reference files give the node positions in STPSF's detector positions,
0-based pixels of the full 4096 × 4096 detector with its 4-pixel reference border,
so `crds_gridded_epsf` subtracts 3: the file's node positions 4.0, 2047.5
and 4091.0 are L2 pixels 1, 2044.5 and 4088.

The oversampling factor is always read from the file's own
`meta.oversample`; it is a fact about how the file's PSF stamps were
tabulated, not a user choice, so it is not a keyword argument here.

`defocus` selects the defocus-waves slice (`0` = in-focus, matching
`romanisim`'s default). `spectral_type` selects the spectral-type slice by
name (default `"G2V"`, matching `romanisim`'s default index). `psf_subtype`
selects between `"psf"` (default, includes interpixel-capacitance) and
`"psf_noipc"`; `"extended_psf"`/`"extended_psf_noipc"` (single non-gridded
stamps) are not supported here.

If the reference file's PSF stamps are the optical-PSF-only convention
(not yet convolved with the detector pixel response, i.e. summing to
approximately 1 rather than approximately `oversample^2`), this function
convolves each node with the detector pixel response before use, following
the same `is_old_format` heuristic as `romancal`'s `get_gridded_psf_model`.
See the package documentation for the full normalization discussion.

`pixel_integration` selects how that convolution is discretized, and is
forwarded to [`PSF.pixel_response_kernel`](@ref):

- `:exact` (default) integrates over the pixel exactly, matching the
  continuous-pixel convolution GalSim applies when `romanisim` renders a
  source from the same reference file.
- `:box` reproduces `romancal`, which uses
  `astropy.convolution.Box2DKernel`. That kernel convolves in an extra box
  of one oversampled sample, broadening the model; for `oversample = 4` it
  depresses the modeled peak of a bright star by roughly 4%, which shows up
  as a bright core and a dark ring in the residuals of a `romanisim` image.
  Use it only to reproduce `romancal` results.

!!! note
    This keyword has no effect on "new format" files, whose stamps are
    already pixel-integrated and are used unchanged.
"""
function crds_gridded_epsf(path::AbstractString;
        defocus = 0, spectral_type::AbstractString = "G2V", psf_subtype::AbstractString = "psf",
        origin = nothing, normalize::Bool = false, pixel_integration::Symbol = :exact)
    psf_subtype in ("psf", "psf_noipc") || throw(ArgumentError(
        "psf_subtype must be \"psf\" or \"psf_noipc\" (got $(repr(psf_subtype))); " *
        "\"extended_psf\"/\"extended_psf_noipc\" are single non-gridded stamps, " *
        "not supported by GriddedPSFModel — build an ImagePSF directly instead."))
    afr = _roman_tree(_load_asdf(path), path)
    haskey(afr, "meta") || throw(ArgumentError("$path does not contain a \"roman.meta\" key"))
    meta = afr["meta"]
    haskey(afr, psf_subtype) || throw(ArgumentError("$path does not contain \"$psf_subtype\"; available: $(collect(keys(afr)))"))
    psf_data = afr[psf_subtype][]  # Julia-order (x, y, grid_index, spectral_type, defocus)
    ndims(psf_data) == 5 || throw(ArgumentError("$path's \"$psf_subtype\" array has $(ndims(psf_data)) dimensions, expected 5 (x, y, grid_index, spectral_type, defocus); is this a gridded (not extended) PSF array?"))
    pixel_x, pixel_y = meta["pixel_x"], meta["pixel_y"]
    length(pixel_x) == length(pixel_y) || throw(ArgumentError("pixel_x and pixel_y have different lengths in reference file $path"))
    spectral_types, defocus_values = meta["spectral_type"], meta["defocus"]

    # Set oversampling from the file's metadata.
    os = Int(meta["oversample"])
    os > 0 || throw(ArgumentError("$path has non-positive meta.oversample=$os"))

    defocus_idx = findfirst(==(defocus), defocus_values)
    isnothing(defocus_idx) && throw(ArgumentError("defocus=$defocus not found in $path; available: $(collect(defocus_values))"))
    spectral_idx = findfirst(==(spectral_type), spectral_types)
    isnothing(spectral_idx) && throw(ArgumentError("spectral_type=$(repr(spectral_type)) not found in $path; available: $(collect(spectral_types))"))

    n_grid = length(pixel_x)
    size(psf_data, 3) == n_grid || throw(ArgumentError("$path's \"$psf_subtype\" array has $(size(psf_data, 3)) grid nodes but meta.pixel_x/pixel_y list $n_grid"))
    T = eltype(psf_data)
    stamps = Matrix{T}[permutedims(view(psf_data, :, :, i, spectral_idx, defocus_idx)) for i in 1:n_grid]

    # romancal's own is_old_format heuristic (romancal/source_catalog/psf.py,
    # get_gridded_psf_model): "old format" stamps are the optical PSF only
    # (STPSF output, sum ~ 1), not yet convolved with the detector's pixel
    # response; "new format" stamps already have that convolution baked in
    # (sum ~ oversample^2). Computed once per (defocus, spectral_type) slice.
    is_old_format = median(sum.(stamps)) < os^2 / 2
    if is_old_format
        kernel = T.(PSF.pixel_response_kernel(os; type = pixel_integration))
        stamps = Matrix{T}[T(os^2) .* correlate(stamp, kernel, :zero) for stamp in stamps]
    end
    # NOTE: `oversampling^2` scaling only happens inside the `is_old_format`
    # branch above -- a "new format" stamp already sums to ~oversampling^2
    # and must be used unchanged; scaling it again would be silently wrong.

    psfs = [ImagePSF(stamp; oversampling = os, origin, normalize) for stamp in stamps]
    # The node positions (meta.pixel_x, meta.pixel_y) are STPSF detector positions: 0-based pixels of the full
    # 4096 x 4096 detector, its reference-pixel border included. The file says so in its meta.description ("made
    # using stpsf"; "the detector positions where the PSFs are simulated are: x = [4.0, 2047.5, 4091.0, ...]", with
    # (2047.5, 2047.5) "the central pixel of the detector"), and STPSF numbers Roman's detector 0 to 4095
    # (stpsf/roman.py, `_detector_npixels = 4096`). An L2 image is that detector without its 4-pixel border
    # (4088 x 4088; the L2 file keeps the border in `border_ref_pix_*`), so a node's 0-based L2 pixel is its position
    # less 4, and CrowdPhot's 1-based pixel is its position less 3: the nodes above fall on the first, central and
    # last L2 pixels, 1, 2044.5 and 4088.
    return GriddedPSFModel(psfs, Vector{T}(pixel_y .+ (1 - REFERENCE_BORDER)), Vector{T}(pixel_x .+ (1 - REFERENCE_BORDER)))
end
