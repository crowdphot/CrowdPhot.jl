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
                      pixel_integration=:exact, extended=true, extent=45, node_orientation=:auto,
                      extended_orientation=:auto) -> GriddedPSFModel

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

`extended` (default `true`) grafts the file's extended PSF (`"extended_psf"`, or `"extended_psf_noipc"` with
`psf_subtype = "psf_noipc"`), a single model without spatial variation, onto every node with
[`PSF.graft_psf`](@ref CrowdPhot.PSF.graft_psf), so that bright stars are subtracted to their far wings and
spikes.  The result's nodes reach `extent` native pixels (default 45, the size of the older STPSF-based files'
nodes).  A new-format file's empirical nodes are kept within 7.5 px, the extended model takes over beyond 12.5 px,
before the nodes' taper, and the two are blended linearly between; the extended model is put on each node's flux
scale by their light within 12 px, the radius the file normalizes its nodes in.  This join was chosen by fits to
Roman data with the references of CRDS context `roman_0093.pmap`, and is to be revisited when new references arrive
(the package's issue 68).  An old-format file's nodes are whole STPSF models
of the same reach as its extended one, so they are kept whole, and the extended model only continues them when
`extent` reaches past them.  Each node keeps its own normalization; the light the extended model adds beyond is
extra.  This model differs from romancal's, which uses `psf` alone; `extended = false` returns the file's nodes as
they are, and a file without an extended PSF needs it.

The nodes and the extended PSF are oriented to the L2 images' pixels as [`crds_epsf_orientation`](@ref) says, which
rotates by 180 degrees the arrays of the files known to be stored rotated; `node_orientation` and
`extended_orientation` override it.
"""
function crds_gridded_epsf(path::AbstractString;
        defocus = 0, spectral_type::AbstractString = "G2V", psf_subtype::AbstractString = "psf",
        origin = nothing, normalize::Bool = false, pixel_integration::Symbol = :exact, extended::Bool = true, extent::Real = 45,
        node_orientation::Symbol = :auto, extended_orientation::Symbol = :auto)
    psf_subtype in ("psf", "psf_noipc") || throw(ArgumentError(
        "psf_subtype must be \"psf\" or \"psf_noipc\" (got $(repr(psf_subtype))); " *
        "\"extended_psf\"/\"extended_psf_noipc\" are single non-gridded stamps, " *
        "not supported by GriddedPSFModel — build an ImagePSF directly instead."))
    afr = _roman_tree(_load_asdf(path), path)
    (; stamps, os, is_old_format, pixel_x, pixel_y, T) = _crds_stamps(afr, path; defocus, spectral_type, psf_subtype, pixel_integration)
    o = _crds_orientation(path; node_orientation, extended_orientation, has_extended = extended)
    if o.nodes === :rotated                                  # about the stamp's center, a given origin moved with it
        stamps = [_rot180(s) for s in stamps]
        origin === nothing || (origin = (y = size(stamps[1], 1) + 1 - origin.y, x = size(stamps[1], 2) + 1 - origin.x))
    end
    psfs = [ImagePSF(stamp; oversampling = os, origin, normalize) for stamp in stamps]
    # The node positions (meta.pixel_x, meta.pixel_y) are STPSF detector positions: 0-based pixels of the full
    # 4096 x 4096 detector, its reference-pixel border included. The file says so in its meta.description ("made
    # using stpsf"; "the detector positions where the PSFs are simulated are: x = [4.0, 2047.5, 4091.0, ...]", with
    # (2047.5, 2047.5) "the central pixel of the detector"), and STPSF numbers Roman's detector 0 to 4095
    # (stpsf/roman.py, `_detector_npixels = 4096`). An L2 image is that detector without its 4-pixel border
    # (4088 x 4088; the L2 file keeps the border in `border_ref_pix_*`), so a node's 0-based L2 pixel is its position
    # less 4, and CrowdPhot's 1-based pixel is its position less 3: the nodes above fall on the first, central and
    # last L2 pixels, 1, 2044.5 and 4088.
    model = GriddedPSFModel(psfs, Vector{T}(pixel_y .+ (1 - REFERENCE_BORDER)), Vector{T}(pixel_x .+ (1 - REFERENCE_BORDER)))
    return extended ? graft_extended(model, _crds_wings(afr, path, psf_subtype, os, T, pixel_integration, o.extended), extent; whole_model = is_old_format) : model
end

# A file's node stamps for one (defocus, spectral type), (y, x) order, pixel-integrated: what `crds_gridded_epsf` builds
# its nodes from, before any rotation.
function _crds_stamps(afr, path; defocus, spectral_type, psf_subtype, pixel_integration)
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
    return (; stamps, os, is_old_format, pixel_x, pixel_y, T)
end

# The new-format files' empirical nodes are normalized within this radius (native px; their meta.description: "normalized
# to have a volume equal to the oversampling factor squared (16) at a radius of 12 pixels"), and tapered beyond it.
const EMPIRICAL_RADIUS = 12
# Their graft onto the extended PSF: the node as stored within 7.5 px, the extended PSF beyond 12.5 px (before the
# taper), a square linear blend between, the extended PSF on the node's flux scale within EMPIRICAL_RADIUS.  Chosen by
# fits to Roman F146 and F213 data with CRDS context roman_0093.pmap's references (their outer 8-12 px fit the data worse
# than the STPSF extended model, so a wide blend scored best); to revisit with new references (issue #68)
const EMPIRICAL_BLEND = (radius = 7.5, blend = 5.0, shape = :square)

"""
    graft_extended(psf::GriddedPSFModel, wings, extent; whole_model::Bool) -> GriddedPSFModel

`psf`'s nodes with `wings` (a CRDS file's extended PSF, [`crds_extended_epsf`](@ref)) grafted on to `extent` native px,
as [`crds_gridded_epsf`](@ref) grafts a file's extended PSF onto its nodes. An empirical core (`whole_model = false`: a
new-format CRDS file's nodes, an STDPSF's) is kept within 7.5 px with a linear blend to 12.5 px, the wings on each
node's flux scale by their light within 12 px. A whole optical model (`whole_model = true`: an older CRDS file's nodes,
an STPSF grid) is kept as it is to half a pixel inside its table's edge, the wings scaled to the same light within that
square and blended in over the last half pixel, then alone out to `extent`; a model that reaches `extent` is returned as it is.
"""
function graft_extended(psf::GriddedPSFModel, wings, extent; whole_model::Bool)
    p = psf.psfs[1]
    reach = min(p.origin.y - 1, size(p.data, 1) - p.origin.y, p.origin.x - 1, size(p.data, 2) - p.origin.x) / p.oversampling[1]
    whole_model && extent <= reach && return psf
    # a whole model's square table, continued at its edge; the empirical nodes as calibrated (EMPIRICAL_BLEND)
    kw = whole_model ? (; radius = reach - 0.5, blend = 0.5, shape = :square, ee_radius = reach - 0.5) : (; EMPIRICAL_BLEND..., ee_radius = EMPIRICAL_RADIUS)
    return PSF.graft_psf(psf, wings; extent, kw...)
end

# A file's extended PSF as stored, (y, x) order, pixel-integrated as its nodes are
function _crds_extended(afr, path, psf_subtype, os, ::Type{T}, pixel_integration) where {T}
    key = psf_subtype == "psf" ? "extended_psf" : "extended_psf_noipc"
    haskey(afr, key) || throw(ArgumentError("$path has no \"$key\"; pass extended = false for its nodes alone"))
    E = afr[key][]
    ndims(E) == 2 || throw(ArgumentError("$path's \"$key\" has $(ndims(E)) dimensions, expected 2"))
    E = permutedims(T.(E))                                   # Julia reads (x, y)
    # an old-format file's extended PSF is the optical PSF alone, like its nodes: convolved with the pixel response the same way
    sum(E) < os^2 / 2 && (E = T(os^2) .* correlate(E, T.(PSF.pixel_response_kernel(os; type = pixel_integration)), :zero))
    return E
end

_rot180(A::AbstractMatrix) = A[end:-1:1, end:-1:1]

# The Roman CRDS ePSF reference files whose arrays are stored rotated by 180 degrees against the L2 images' pixels, by
# their number (roman_wfi_epsf_NNNN.asdf; issue #68).  STPSF before version 2.3.1 applied the WFI's field-dependent
# wavefront error in flipped coordinates, which turns the aberrations' structure (not the pupil's, so not the diffraction
# spikes) half a turn (spacetelescope/stpsf#196).  Each entry is one delivery, the ePSFs of every detector and band,
# which CRDS replaces together: checked on the files of it cached here, and taken to hold for all of it.  `nodes` and
# `extended` say which of the files' arrays are rotated.  A file not listed is used as stored.
# dev/crds_epsf_orientation.jl checks a new delivery; the CRDS ePSF workflow runs it when CRDS publishes one.
const ROTATED_EPSFS = (
    (numbers = 1:144, nodes = true, extended = true,
     delivery = "roman_wfi_epsf_0002.rmap (roman_0030.pmap): made with STPSF 2.0.0, which the files state"),
    (numbers = 145:288, nodes = true, extended = true,
     delivery = "roman_wfi_epsf_0004.rmap and 0005.rmap (roman_0043.pmap, roman_0078.pmap): made with STPSF 2.0.0, which the files state"),
    (numbers = 289:432, nodes = false, extended = true,
     delivery = "roman_wfi_epsf_0006.rmap (roman_0093.pmap): empirical nodes, and an extended PSF that matches them only rotated"),
)

# The ROTATED_EPSFS entry of the file at `path`, by its name; `nothing` for a file not listed
function _rotated_epsf(path)
    m = match(r"^roman_wfi_epsf_(\d+)\.asdf$", basename(path))
    m === nothing && return nothing
    n = parse(Int, m[1])
    i = findfirst(e -> n in e.numbers, ROTATED_EPSFS)
    return i === nothing ? nothing : ROTATED_EPSFS[i]
end

"""
    crds_epsf_orientation(path; psf_subtype = "psf", node_orientation = :auto, extended_orientation = :auto)
        -> (; nodes, extended, reason)

How [`crds_gridded_epsf`](@ref) and [`crds_extended_epsf`](@ref) orient a Roman CRDS ePSF reference file's arrays to
the L2 images' pixels: `nodes` and `extended` are each `:stored` (as in the file) or `:rotated` (by 180 degrees about
their center), and `reason` says why.  `extended` is `nothing` for a file without an extended PSF.

PSF models made with STPSF before version 2.3.1 are rotated by 180 degrees against the detector: STPSF applied the
Roman WFI's field-dependent wavefront error (its Zernike polynomials) in flipped coordinates, which turns the
aberrations' structure (not the pupil's, so not the diffraction spikes) half a turn.  It was fixed in STPSF 2.3.1
([spacetelescope/stpsf#196](https://github.com/spacetelescope/stpsf/pull/196)).  Every ePSF file CRDS has released
up to context `roman_0104.pmap` is affected: the older, STPSF-made files (`roman_wfi_epsf_0001.asdf` to `0288`) in
their nodes and extended PSFs, and the empirical files (`0289` to `0432`, from context `roman_0093.pmap`) in their
extended PSFs alone.  CrowdPhot lists these files by name and rotates their affected arrays; a file not listed,
including one renamed, is used as stored.  New deliveries are checked as CRDS publishes them, and the list is updated
when one is affected.  `node_orientation` and `extended_orientation` (`:auto`, `:stored` or `:rotated`) override it.
"""
function crds_epsf_orientation(path::AbstractString; psf_subtype::AbstractString = "psf", node_orientation::Symbol = :auto,
                               extended_orientation::Symbol = :auto)
    psf_subtype in ("psf", "psf_noipc") || throw(ArgumentError("psf_subtype must be \"psf\" or \"psf_noipc\", got $(repr(psf_subtype))"))
    afr = _roman_tree(_load_asdf(path), path)
    key = psf_subtype == "psf" ? "extended_psf" : "extended_psf_noipc"
    return _crds_orientation(path; node_orientation, extended_orientation, has_extended = haskey(afr, key))
end

# crds_epsf_orientation's decision, by the file's name
function _crds_orientation(path; node_orientation, extended_orientation, has_extended)
    for (k, v) in (("node_orientation", node_orientation), ("extended_orientation", extended_orientation))
        v in (:auto, :stored, :rotated) || throw(ArgumentError("$k must be :auto, :stored or :rotated, got $(repr(v))"))
    end
    e = _rotated_epsf(path)
    function decide(what, asked, listed)
        asked === :auto || return asked, "$what $asked as asked"
        e !== nothing && listed && return :rotated, "$what rotated: $(basename(path)) is in $(e.delivery)"
        return :stored, "$what as stored"
    end
    nodes, why_nodes = decide("nodes", node_orientation, e !== nothing && e.nodes)
    has_extended || return (; nodes, extended = nothing, reason = why_nodes)
    extended, why_extended = decide("extended PSF", extended_orientation, e !== nothing && e.extended)
    return (; nodes, extended, reason = "$why_nodes; $why_extended")
end

# A file's extended PSF turned as `extended` says: an ImagePSF centered on its center sample
_crds_wings(afr, path, psf_subtype, os, T, pixel_integration, extended) =
    (E = _crds_extended(afr, path, psf_subtype, os, T, pixel_integration); ImagePSF(extended === :rotated ? _rot180(E) : E; oversampling = os))

"""
    crds_extended_epsf(path; psf_subtype = "psf", pixel_integration = :exact, node_orientation = :auto,
                       extended_orientation = :auto) -> ImagePSF

A Roman CRDS ePSF reference file's extended PSF (`"extended_psf"`, or `"extended_psf_noipc"` with `psf_subtype =
"psf_noipc"`) as one [`ImagePSF`](@ref), centered on its center sample, at the file's oversampling, oriented to the L2
images' pixels as [`crds_epsf_orientation`](@ref) says (the current files' are stored rotated by 180 degrees): a model
of the whole detector, without spatial variation, that reaches far beyond the nodes (±455 native px in the current
files).  It is the `wings` to graft onto an ePSF known only to some radius, such as one built from stars
([`bootstrap_psf`](@ref CrowdPhot.Joint.bootstrap_psf)'s `wings`); [`crds_gridded_epsf`](@ref) grafts it onto the
file's own nodes.  An old-format file's extended PSF (the optical PSF alone, summing to about 1) is convolved with the
pixel response as its nodes are (`pixel_integration`); a new-format one is used as stored.  `node_orientation` does
not change the extended PSF; it is validated as [`crds_gridded_epsf`](@ref)'s is.
"""
function crds_extended_epsf(path::AbstractString; psf_subtype::AbstractString = "psf", pixel_integration::Symbol = :exact,
                            node_orientation::Symbol = :auto, extended_orientation::Symbol = :auto)
    psf_subtype in ("psf", "psf_noipc") || throw(ArgumentError("psf_subtype must be \"psf\" or \"psf_noipc\", got $(repr(psf_subtype))"))
    afr = _roman_tree(_load_asdf(path), path)
    haskey(afr, "meta") || throw(ArgumentError("$path does not contain a \"roman.meta\" key"))
    key = psf_subtype == "psf" ? "extended_psf" : "extended_psf_noipc"
    haskey(afr, key) || throw(ArgumentError("$path has no \"$key\""))
    os = Int(afr["meta"]["oversample"])
    os > 0 || throw(ArgumentError("$path has non-positive meta.oversample=$os"))
    o = _crds_orientation(path; node_orientation, extended_orientation, has_extended = true)
    return _crds_wings(afr, path, psf_subtype, os, eltype(afr[key][]), pixel_integration, o.extended)
end
