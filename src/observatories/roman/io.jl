# Every ASDF call goes through `_load_asdf`.  Keeping the
# dependency's surface to one function makes it easy to move back
# behind a package extension if we need to.
#
# `validate_checksum = false`: some ASDF files produced by the Python
# implementation of ASDF save a checksum computed from the original
# decompressed file, which does not match what ASDF.jl computes (from the
# compressed/"used" data, per the current ASDF spec); real Roman files hit
# this, so checksum validation must be disabled to load them.
#
# `extensions = true`: Roman files use custom (non-standard) YAML tags, e.g.
# "asdf://stsci.edu/datamodels/roman/tags/reference_files/epsf-1.0.0".
# Without this, loading throws "could not determine a constructor for the
# tag ...".  With it, ASDF.jl falls back to a generic (untyped)
# representation and only emits a `@warn` (once per distinct tag).  That
# warning is expected for every Roman file, so it is suppressed rather than
# printed on every load.
function _load_asdf(path::AbstractString)
    is_mast(path) && return _asdf_from_bytes(mast_fetch(path).bytes, path)     # the whole file, in memory (mast.jl)
    # A file that is not ASDF (a FITS image given to this loader, say) is an error saying so: ASDF.load goes through
    # FileIO, which would hand it to FileIO's other readers and fail with a message about those
    open(io -> String(read(io, 5)) == "#ASDF", path) || throw(ArgumentError("$path is not an ASDF file; is this a Roman file?"))
    return Logging.with_logger(Logging.ConsoleLogger(stderr, Logging.Error)) do
        ASDF.load(path; extensions = true, validate_checksum = false)
    end
end

# Fetch the top-level "roman" tree, with a message that says what was expected.
function _roman_tree(af, path::AbstractString)
    haskey(af.metadata, "roman") || throw(ArgumentError(
        "$path does not contain a top-level \"roman\" key; is this a Roman file?"))
    return af["roman"]
end

# The three values that say how a Roman file was made, from its ASDF tree `af` ([`provenance`](@ref)).
function _provenance(af, path)
    meta = get(_roman_tree(af, path), "meta", Dict())
    s(x) = x === nothing ? "" : string(x)
    crds = get(get(meta, "ref_file", Dict()), "crds", Dict())
    return (; sdf_software_version = s(get(meta, "sdf_software_version", nothing)),
            calibration_software_version = s(get(meta, "calibration_software_version", nothing)), crds_context = s(get(crds, "context", nothing)))
end

"""
    provenance(path) -> NamedTuple

The three values in a Roman file's metadata that together say how it was made: `sdf_software_version`,
`calibration_software_version` and `crds_context` (`meta.ref_file.crds.context`), each `""` when the file lacks it.
`path` is a local file (its tree alone is read) or `mast:<product name>` (from the identity the process pinned,
[`mast_identity`](@ref)).
"""
function provenance(path::AbstractString)
    is_mast(path) && return (id = mast_identity(path); (; id.sdf_software_version, id.calibration_software_version, id.crds_context))
    return _provenance(_load_asdf(path), path)
end

"The DQ flags [`load_image`](@ref) masks by default."
const DEFAULT_DQ_FLAGS = (:DO_NOT_USE, :NO_LIN_CORR, :HOT)

"""
    load_image(fname; dq_flags = DEFAULT_DQ_FLAGS, bad_pixels = false, ramp_weights = :optimal, uniform_jumps = :clip,
            area = :wcs, scale_err = true, mag_system = :ab, abvegaoffset = nothing, apcorr = nothing, var_poisson = true) -> NamedTuple

Read a Roman WFI Level 2 (calibrated rate) ASDF file and calibrate it for photometry.

# Arguments
- `fname::AbstractString`: path to the `.asdf` file.

# Keyword arguments
- `dq_flags`: the [`DQ_FLAGS`](@ref) names that mark a pixel unusable, by default `DEFAULT_DQ_FLAGS` (`DO_NOT_USE`, `NO_LIN_CORR`, and `HOT`).  See
  [`parse_dq_mask`](@ref).
- `bad_pixels`: use heuristics to try to mark unusable pixels that the DQ array does not flag
  (invalid errors, cold and hot pixels; see [`bad_pixel_mask`](@ref)). Mostly used on `romanisim`
  simulations where the DQ array may not capture all problematic pixels.
- `ramp_weights`: `:optimal` returns the file's `data` (the optimally weighted ramp fit);
  `:uniform` returns `data + dumo`, the uniformly weighted ramp fit (`dumo` = "data uniform minus
  optimal", flat-fielded like `data`), with the cosmic rays put back by that fit handled by
  `uniform_jumps`, and the optimal value on saturated pixels (see [`uniform_delta`](@ref)).  `err` and `var_poisson` are the file's arrays in both
  cases, i.e. they describe the optimal fit, not the noisier uniform one.  In a file whose data romancal's flux
  step converted to MJy/sr, `dumo` is still in DN/s, and is converted (by `meta.photometry.conversion_megajanskys`).
- `uniform_jumps`: with `ramp_weights = :uniform`, what happens on JUMP_DET pixels: `:clip` (default)
  keeps the uniform value unless it differs from the optimal one by more than a cosmic ray's worth,
  `:keep` keeps every one (cosmic rays included), `:data` takes the optimal value on all of them.
- `area`: the pixel area map, relative to the nominal pixel area (`meta.photometry.pixel_area`). Roman L2 data are
  surface brightnesses, so for photometry each pixel is multiplied by its area. `data` is then in calibrated data
  units per pixel, which `jy_per_unit` ([`jansky_per_flux_unit`](@ref)) converts to Jy. The default, `:wcs`, computes
  the map from the file's GWCS: each pixel's solid angle (`GWCS.pixel_area`) divided by `meta.photometry.pixel_area`.
  It needs no reference file. `area` may
  instead be a path to a CRDS area reference file ([`load_area`](@ref)), or a matrix in `(y, x)` order. A CRDS area
  file is relative to its own nominal pixel area (`meta.photometry.pixelarea_steradians`), which can differ from the L2
  file's. Its map is then rescaled by the ratio of the two, so that each pixel's area is its solid angle relative to
  the L2 file's nominal area, which the calibration multiplies back. A ratio that differs from 1 by more than 1e-4 is
  reported as a warning. For real data the two routes agree in shape to a few parts in a million and in level to a few
  parts in ten thousand. `area = nothing` returns the file's arrays as they are, without a calibration
  (`jy_per_unit` is `nothing`).
- `scale_err`: unless `area = nothing`, multiply the errors by the area map too (and `var_poisson` by its square), so that they stay
  the errors of `data`.
- `mag_system`: the magnitudes' system for calibrated data, `:ab` (the default) or `:vega`.
  - `:vega` needs `abvegaoffset`, the path of the CRDS `abvegaoffset` reference file, Roman's own AB-Vega offsets
    ([`abvega_offset`](@ref)).
  - `:st` is an error: Roman publishes no ST conversion, and CrowdPhot converts only with the observatory's own.
- `apcorr`: the path of the CRDS `apcorr` reference file, the encircled energies [`calibrate_psf`](@ref) calibrates a
  PSF with for total fluxes; returned as it is.
- `var_poisson`: read the Poisson variance array.  With `false` it is not read, and the result's `var_poisson` is
  `nothing`, which saves reading and scaling a full array when it is not needed.

# Returns
Every field of [`load_metadata`](@ref), read by the same code (among them `ny`, `nx` and `wcs`, beside those below),
and the pixels:
- `data::Matrix{Float32}`: the science array (times the area map, unless `area = nothing`), 0 wherever `weight` is 0.
- `dq::BitMatrix`: `true` where any of `dq_flags` is set or, with `bad_pixels`,
  where [`bad_pixel_mask`](@ref) fires, i.e. `true` means "bad", matching the
  `bkg_mask` convention of [`CrowdPhot.fit_all_stars_multipass`](@ref).
- `err::Matrix{Float32}`: the total error array (times the area map with `scale_err`, unless `area = nothing`).
- `var_poisson::Matrix{Float32}`: the Poisson variance array (times the area map squared with `scale_err`, unless
  `area = nothing`), or `nothing` with `var_poisson = false`.
- `weight::Matrix{Float32}`: each pixel's inverse variance, `1 / err^2`, and 0 where the pixel is unusable: where
  `dq` is set, or the data or the error is not finite, or the error is not positive.  The weight the fitters take
  (`inv_var` of the single-image fitters, the `weight` of a `JointImage`).
- `meta`: the file's `roman.meta` metadata tree, passed through as ASDF returns it.  The rest are read from it:
- `band::String`: the filter (`meta.instrument.optical_element`), such as `"F158"`.
- `detector::Union{Nothing, String}`: the detector (`meta.instrument.detector`), such as `"WFI02"`.
- `instrument::String`: the instrument (`meta.instrument.name`), `"WFI"` when the file doesn't say.
- `start_time::Union{Nothing, DateTime}`: the exposure's start (`meta.exposure.start_time`), to the millisecond.
- `to_sky`: the map `(y, x) -> (ra, dec)` of the file's GWCS (1-based pixels, degrees), as in
  [`load_metadata`](@ref).
- `flux_unit`, `mag_system`, `zeropoint`, `flux_scale`: the units of the fluxes a fit of `data` gives
  (docs/src/cli/index.md, Units).  For calibrated data (with `jy_per_unit`):
  - `flux_unit` is `"nJy"`, and `flux_scale` the data units per nJy, `1 / (jy_per_unit * 1e9)`, the `flux_scale` of a
    `JointImage`;
  - with `mag_system = :ab`, `mag_system` is `"AB"` and `zeropoint` is `31.4`, 2.5 log10 of 3631 Jy in nJy;
  - with `mag_system = :vega`, `mag_system` is `"Vega"` and `zeropoint` is `31.4` less the band's AB-Vega offset.
  For uncalibrated data: the file's own unit (`"MJy/sr"` after romancal's flux step, else `"DN/s"`),
  `"instrumental"`, `0` and `1`.
- `jy_per_unit::Union{Nothing, Float64}`: unless `area = nothing`, Jy per unit of `data` ([`jansky_per_flux_unit`](@ref));
  otherwise `nothing`, as that factor holds only for data multiplied by the area map.  Also `nothing` for a file
  without its photometric calibration (`meta.photometry` missing or null), whose fluxes stay in data units.
- `n_bad`: with `bad_pixels`, the counts `(; n_err, n_cold, n_hot)` of the pixels
  [`bad_pixel_mask`](@ref) added; otherwise `nothing`.
- `n_uniform`: with `ramp_weights = :uniform`, `(; n_jump, n_replaced, n_saturated)`: the JUMP_DET pixels and
  those of them that kept their optimal value, and the SATURATED pixels, which all keep it; otherwise `nothing`.
- `apcorr`: the `apcorr` given, or `nothing`.

A file without a band (`meta.instrument.optical_element`) or a GWCS (`meta.wcs`) is an error, as every fit needs them;
[`load_metadata`](@ref) reads such a file.  `detector` and `start_time` are `nothing`, and `epoch` `NaN`, when the file
lacks them (a synthetic file, say).

!!! note
    ASDF.jl reads array data in reverse dimension order relative to the
    Python/C layout the file was written in, so every array here is
    `permutedims`ed back on the way out.  Arrays are returned in CrowdPhot's
    `(y, x)` convention.
"""
function load_image(fname::AbstractString; dq_flags = DEFAULT_DQ_FLAGS, bad_pixels::Bool = false, ramp_weights::Symbol = :optimal,
                 uniform_jumps::Symbol = :clip, area::Union{Nothing, AbstractString, AbstractMatrix{<:Real}, Symbol} = :wcs, scale_err::Bool = true,
                 mag_system::Symbol = :ab, abvegaoffset::Union{Nothing, AbstractString} = nothing, apcorr::Union{Nothing, AbstractString} = nothing,
                 var_poisson::Bool = true)
    ramp_weights in (:optimal, :uniform) || throw(ArgumentError("ramp_weights must be :optimal or :uniform, got :$ramp_weights"))
    mag_system === :st && throw(ArgumentError("Roman publishes no conversion to ST magnitudes (they need each filter's pivot wavelength), so mag_system = :st is not supported; :ab or :vega"))
    mag_system in (:ab, :vega) || throw(ArgumentError("mag_system must be :ab or :vega, got :$mag_system"))
    mag_system === :vega && abvegaoffset === nothing &&
        throw(ArgumentError("mag_system = :vega needs Roman's AB-Vega offsets: abvegaoffset, the path of the CRDS abvegaoffset reference file"))
    area isa Symbol && area !== :wcs && throw(ArgumentError("area must be nothing, a path, a matrix or :wcs, not :$area"))
    afr = _roman_tree(_load_asdf(fname), fname)
    md = _metadata(afr, fname)
    # the facts every fit needs (load_metadata, which reads only the metadata, does not require them)
    md.band === nothing && throw(ArgumentError("$fname has no band (meta.instrument.optical_element), which every fit needs"))
    md.to_sky === nothing && throw(ArgumentError("$fname has no GWCS (meta.wcs), which every fit needs"))
    meta, wcs = md.meta, md.wcs
    image_data = _plane(afr, "data", Float32)
    dq_raw = _plane(afr, "dq", UInt32)
    err = _plane(afr, "err", Float32)
    n_uniform = nothing
    if ramp_weights === :uniform
        haskey(afr, "dumo") || throw(ArgumentError("$fname has no \"dumo\" array, so ramp_weights = :uniform is unavailable"))
        dumo = _plane(afr, "dumo", Float32)
        # romancal's flux step converts data, err and the variances to MJy/sr but not dumo, which stays in DN/s
        if _flux_step_complete(meta)
            p = get(meta, "photometry", nothing)
            c = p isa AbstractDict ? get(p, "conversion_megajanskys", nothing) : nothing
            c isa Real || throw(ArgumentError("$fname: its data are in MJy/sr, and its dumo in DN/s with no meta.photometry.conversion_megajanskys to convert it, so ramp_weights = :uniform is unavailable"))
            dumo .*= Float32(c)
        end
        u = uniform_delta(image_data, dumo, dq_raw, err; jumps = uniform_jumps)
        image_data .+= u.delta
        n_uniform = (; u.n_jump, u.n_replaced, u.n_saturated)
    end
    dq = BitMatrix(parse_dq_mask(dq_raw; flags = dq_flags))
    vp = var_poisson ? _plane(afr, "var_poisson", Float32) : nothing
    n_bad = nothing
    if bad_pixels
        bad = bad_pixel_mask(image_data, err, dq_raw; flags = dq_flags)
        dq .|= bad.mask
        n_bad = (; bad.n_err, bad.n_cold, bad.n_hot)
    end
    jy_per_unit = nothing
    if area !== nothing
        pam = area === :wcs ? _wcs_area(wcs, meta, size(image_data), fname) : area isa AbstractString ? _crds_area(area, meta, fname) : area
        size(pam) == size(image_data) || throw(DimensionMismatch("the area map is $(size(pam, 1)) x $(size(pam, 2)), but $fname's data are $(size(image_data, 1)) x $(size(image_data, 2))"))
        image_data .*= pam
        if scale_err
            err .*= pam
            vp === nothing || (vp .*= pam .^ 2)
        end
        _calibrated(meta) && (jy_per_unit = jansky_per_flux_unit(meta))
    end
    weight = 1 ./ err .^ 2
    # usable: not flagged, finite data, and an error and a weight both finite and positive (an infinite error's weight
    # is 0, a tiny error's can overflow)
    usable(q, d, e, w) = !q && isfinite(d) && isfinite(e) && e > 0 && isfinite(w) && w > 0
    unusable = .!usable.(dq, image_data, err, weight)
    weight[unusable] .= 0
    image_data[unusable] .= 0              # an unusable pixel carries no information, and its value stays finite
    # the units (docs/src/cli/index.md, Units): nJy, and AB or Vega magnitudes, when calibrated; else the file's own
    jy_per_unit === nothing && mag_system === :vega &&
        throw(ArgumentError("$fname: mag_system = :vega needs calibrated data, and this file's are not (area = nothing, or no photometric calibration)"))
    flux_unit, msys, zeropoint, flux_scale = jy_per_unit === nothing ? (_flux_step_complete(meta) ? "MJy/sr" : "DN/s", "instrumental", 0.0, 1.0) :
                                             mag_system === :vega ? ("nJy", "Vega", 31.4 - abvega_offset(abvegaoffset, md.band), 1 / (jy_per_unit * 1e9)) :
                                             ("nJy", "AB", 31.4, 1 / (jy_per_unit * 1e9))
    return merge(md, (; data = image_data, dq, err, var_poisson = vp, weight, flux_unit, mag_system = msys, zeropoint, flux_scale, jy_per_unit, n_bad,
                      n_uniform, apcorr))   # the metadata, and the pixels
end

# Array `k` of the file's tree in (y, x) order as a Matrix{T}, written once: permutedims! transposes the block's view
# into it and converts the element type on the way (a Float16 err, say), with no intermediate copy.
_plane(afr, k, ::Type{T}) where {T} = (A = afr[k][]; permutedims!(Matrix{T}(undef, reverse(size(A))), A, (2, 1)))

# The loader's name before the common loader API (`load_image` in every loader module).
function load_l2(fname::AbstractString; kwargs...)
    Base.depwarn("`Roman.load_l2` is deprecated; use `Roman.load_image`, the same function.", :load_l2)
    return load_image(fname; kwargs...)
end

# The pixel area map from the GWCS: each pixel's solid angle (within its four corners) over the nominal pixel area the
# calibration multiplies back (`jansky_per_flux_unit`), so that the two together give each pixel's own solid angle.
function _wcs_area(wcs, meta, (ny, nx), fname)
    p = get(meta, "photometry", nothing)
    nominal = p isa AbstractDict ? get(p, "pixel_area", nothing) : nothing
    nominal isa Real && isfinite(nominal) && nominal > 0 || throw(ArgumentError("$fname has no meta.photometry.pixel_area to normalize the GWCS's pixel areas by, so area = :wcs (the default) is unavailable; pass area = nothing to read the file's arrays without a calibration"))
    A = GWCS.pixel_area(wcs, 1:nx, 1:ny; origin = 1, with_bounding_box = false)       # indexed [x, y]
    # into the Float32 (y, x) map directly: no transposed and divided copies of the Float64 map
    return Matrix{Float32}(undef, ny, nx) .= transpose(A) ./ nominal
end

# A CRDS area map, relative to its own nominal pixel area, rescaled to be relative to the L2 file's, which the
# calibration multiplies back (a simulated L2 file has been seen 1% apart from the older map paired with it).
function _crds_area(path, meta, fname)
    a = load_area(path)
    q = get(a.meta, "photometry", nothing)
    mine = q isa AbstractDict ? get(q, "pixelarea_steradians", nothing) : nothing
    p = get(meta, "photometry", nothing)
    theirs = p isa AbstractDict ? get(p, "pixel_area", nothing) : nothing
    (mine isa Real && theirs isa Real && isfinite(mine) && isfinite(theirs) && mine > 0 && theirs > 0) || return a.data
    r = mine / theirs
    abs(r - 1) > 1e-4 &&
        @warn "$(basename(path)) is relative to a nominal pixel area of $mine sr, and $(basename(fname))'s calibration uses $theirs sr (meta.photometry.pixel_area). The map is rescaled by $(round(r; digits = 6)), so that each pixel's area is its solid angle relative to the calibration's."
    return a.data .* Float32(r)
end

# Whether the file carries the photometric calibration `jansky_per_flux_unit` needs (an uncalibrated exposure has it
# null, or not at all): the pixel area, and the conversion from DN/s unless the data are already in MJy/sr.
function _calibrated(meta)
    p = get(meta, "photometry", nothing)
    p isa AbstractDict && get(p, "pixel_area", nothing) isa Real || return false
    return _flux_step_complete(meta) || get(p, "conversion_megajanskys", nothing) isa Real
end

# A string in the metadata tree at `keys...`, or `nothing` where the tree lacks it.
function _meta_string(meta, keys...)
    node = meta
    for k in keys
        (node isa AbstractDict && haskey(node, k)) || return nothing
        node = node[k]
    end
    # String, not string: a tagged scalar (a time, say) is an AbstractString that `string` returns as it is
    return node === nothing ? nothing : String(string(node))
end

# A time of the exposure (`meta.exposure.<key>`), `(; time, mjd, scale)`, or `nothing` where the tree lacks it: the
# time as a DateTime (to the millisecond), its MJD in its own scale (to the digits given), and the scale.  ASDF's time tag
# holds the ISO time as a string, in UTC, or as a mapping with its `value` and `scale`.  The whole string must be the
# time (`_iso_time`), so an offset or anything else after it is an error, not dropped.
function _meta_time(meta, key, fname)
    ex = get(meta, "exposure", nothing)
    node = ex isa AbstractDict ? get(ex, key, nothing) : nothing
    node === nothing && return nothing
    s, scale = node isa AbstractDict ? (get(node, "value", ""), get(node, "scale", "utc")) : (node, "utc")
    s, scale = String(string(s)), String(string(scale))
    t = _iso_time(s)
    t === nothing && throw(ArgumentError("$fname: meta.exposure.$key $(repr(s)) is not an ISO time (yyyy-mm-ddTHH:MM:SS[.fff])"))
    mjd = _calendar_mjd(t.date, t.secs, scale)
    mjd === nothing && throw(ArgumentError("$fname: meta.exposure.$key $(repr(s)) ($scale) is not a time: 23:59:60 exists only on a UTC day that ends with a leap second"))
    return (; time = _datetime(t), mjd, scale)
end

"""
    uniform_delta(data, dumo, dq_raw, err; jumps = :clip, nsigma = 5, frac = 0.2) -> (; delta, n_jump, n_replaced, n_saturated)

What to add to an L2 file's `data` for the uniformly weighted ramp fit, from its `dumo` (all arrays the same shape, `dq_raw`
the raw DQ bits).  romancal computes `dumo` ignoring every resultant flag, so on a JUMP_DET pixel the uniform fit still holds
the cosmic ray the optimal fit took out (a few in 10^4 pixels of a 66 s image, `dumo` many times the sky).  JUMP_DET also
flags most bright-star cores, where the jump is often not real and the uniform value is the one wanted, so those pixels are
not simply masked.  `jumps = :clip` keeps `dumo` on a JUMP_DET pixel unless `|dumo| > nsigma * sqrt(err² + (frac * signal)²)`,
`signal` = the pixel's data minus the image median (0 if negative or not finite); a pixel without a positive finite `err`
is replaced.  `:keep` keeps every one, `:data` replaces every one.  A replaced pixel keeps its optimal value (`delta` 0);
non-finite `dumo` counts as 0.  The rule and its defaults are roman-mast-tools' `roman_dumo.uniform_delta` (`frac = 0.2`
gave the best repeatability of the values tried on program 1043's repeats).

A SATURATED pixel always keeps its optimal value (`delta` 0), whatever its jump flag: the optimal fit uses only the
resultants before the pixel saturated, while `dumo`, ignoring the flags, includes the saturated ones, where the signal
has stopped rising, so the uniform value is too low (by a median of 5%, up to 40%, in the cores of partly saturated
stars, which a PSF fit then splits into a fainter star and spurious neighbors).  Such pixels are rarely flagged as
jumps, so `jumps` alone does not catch them.  `n_saturated` counts them; `n_jump` and `n_replaced` count the JUMP_DET
pixels that are not saturated.
"""
function uniform_delta(data, dumo, dq_raw, err; jumps::Symbol = :clip, nsigma::Real = 5, frac::Real = 0.2)
    jumps in (:clip, :keep, :data) || throw(ArgumentError("uniform_jumps must be :clip, :keep or :data, got :$jumps"))
    size(dumo) == size(data) == size(dq_raw) == size(err) || throw(DimensionMismatch("data, dumo, dq_raw and err must have the same size"))
    # the data's median (the sky) first, with delta's memory as the scratch median! sorts in place: median of an iterator
    # collects it into a growing vector (~0.3 GB for a 4088 x 4088 plane), here no allocation beyond delta itself
    # (data of another type: a scratch of its own, so the median is of the values as they are)
    delta = Array{Float32}(undef, size(dumo)); n = 0
    scratch = eltype(data) === Float32 ? vec(delta) : Vector{eltype(data)}(undef, length(data))
    for x in data; isfinite(x) && (n += 1; scratch[n] = x); end
    sky = median!(view(scratch, 1:n))
    for i in eachindex(delta, dumo); x = dumo[i]; delta[i] = isfinite(x) ? x : 0.0f0; end
    n_jump = n_replaced = n_saturated = 0
    for i in eachindex(delta)
        # a saturated pixel: dumo includes its saturated resultants, which only the optimal fit leaves out
        if dq_raw[i] & DQ_FLAGS[:SATURATED] != 0
            delta[i] = 0
            n_saturated += 1
            continue
        end
        dq_raw[i] & DQ_FLAGS[:JUMP_DET] == 0 && continue
        n_jump += 1
        s = data[i] - sky
        s = isfinite(s) ? max(s, zero(s)) : zero(s)
        if jumps === :data || (jumps === :clip && !(err[i] > 0 && abs(delta[i]) <= nsigma * hypot(err[i], frac * s)))
            delta[i] = 0
            n_replaced += 1
        end
    end
    return (; delta, n_jump, n_replaced, n_saturated)
end

"""
    recognizes(path) -> Bool

Whether `path` is a file this loader reads: an ASDF file whose tree has a top-level `roman` key, as
[`load_image`](@ref) requires.  Only the file's YAML header is read, up to that key.
"""
function recognizes(path::AbstractString)
    is_mast(path) && return haskey(mast_metadata_tree(path).metadata, "roman")
    isfile(path) || return false
    open(path) do io
        String(read(io, 5)) == "#ASDF" || return false     # before any line is read: a FITS file has no newlines
        for line in eachline(io)
            occursin(r"^\.\.\.(\s|$)", line) && return false   # the end of the tree (or "... # comment"): blocks follow
            occursin(r"^(roman|'roman'|\"roman\"):(\s|$)", line) && return true
        end
        return false
    end
end

"""
    load_metadata(fname) -> NamedTuple

The metadata of a Roman WFI Level 2 file, without reading its pixels:

- `ny`, `nx`: the image's size;
- `pixel_origin`: 0, the origin of a GWCS's pixels, in which positions are written out (docs/src/cli/index.md, "Pixel
  coordinates in outputs");
- `to_sky`: the map of its GWCS, `to_sky(y, x) -> (ra, dec)` (1-based pixels, degrees), used past its bounding box so
  that the image's outer edges (half a pixel beyond the edge pixels' centers) map too; `nothing` for a file without a
  GWCS (a synthetic file, say), and `wcs` the GWCS itself;
- `name`: the image's name ([`CrowdPhot.image_name`](@ref)), its file name without folders or extension;
- `band`, `instrument`, `detector`, `start_time`, `meta`: as [`load_image`](@ref) returns them;
- `epoch`: the middle of the exposure, halfway between `meta.exposure.start_time` and `end_time`, as a Modified Julian
  Date in UTC, converted from the scale the file's times state (UTC unless a time says otherwise); `NaN` when the file
  lacks either time;
- `observer`: Roman's barycentric position in AU, on EME2000's axes (ICRS's within 0.03 arcsec), from
  `meta.ephemeris`, carried by its velocity from the ephemeris's time to `epoch` when both are given (the ephemeris's
  time is within seconds of the exposure, in which Roman moves under 1e-6 AU); `nothing` when the file has no ephemeris,
  its position is not finite, its frame is not barycentric on ICRS's axes (`"EME2000"`, `"ICRS"`, `"J2000"`, or one of
  them with the origin `"BCRS"`, as flight files write `"ICRS/BCRS"`), or its position is not within 0.9-1.1 AU of the
  barycenter (each with a warning).

[`load_image`](@ref) returns the same values, read by the same code.
"""
function load_metadata(fname::AbstractString)
    is_mast(fname) && return _mast_metadata(fname)
    return _metadata(_roman_tree(_load_asdf(fname), fname), fname)
end

# The file's metadata from its `roman` tree, without its pixels: the one parser `load_metadata` and `load_image` share.
function _metadata(afr, fname)
    meta = afr["meta"]
    ny, nx = afr["data"].shape          # in Python's order: rows, then columns
    wcs = haskey(meta, "wcs") ? GWCS.parse_wcs(meta["wcs"]) : nothing
    t0, t1 = _meta_time(meta, "start_time", fname), _meta_time(meta, "end_time", fname)
    # halfway in TAI, which is continuous (an exposure may span a leap second), then UTC
    epoch = t0 === nothing || t1 === nothing ? NaN : _tai_to_utc((_tai_mjd(t0.mjd, t0.scale) + _tai_mjd(t1.mjd, t1.scale)) / 2)
    return (; name = image_name(fname), ny = Int(ny), nx = Int(nx), pixel_origin = 0, wcs, to_sky = wcs === nothing ? nothing : sky_map(wcs, fname),
            band = _meta_string(meta, "instrument", "optical_element"), instrument = something(_meta_string(meta, "instrument", "name"), "WFI"),
            detector = _meta_string(meta, "instrument", "detector"),
            start_time = t0 === nothing ? nothing : t0.time, epoch, observer = _observer(meta, epoch, fname), meta)
end

const AU_KM = 149_597_870.7

# Roman's barycentric position (AU, on EME2000's axes, which are ICRS's within 0.03 arcsec) at the UTC MJD `epoch`, from
# `meta.ephemeris` (km, km/s, at its UTC MJD `time`), carried to the epoch by its velocity; `nothing` without one.
function _observer(meta, epoch, fname)
    e = get(meta, "ephemeris", nothing)
    e isa AbstractDict || return nothing
    known(v) = v isa Real && isfinite(v)
    pos = [get(e, "spatial_" * c, nothing) for c in ("x", "y", "z")]
    all(known, pos) || return nothing
    frame = String(string(get(e, "ephemeris_reference_frame", "EME2000")))
    # the frame's axes and its origin, when it states one (flight files: "ICRS/BCRS"); a frame not known (simulated files
    # write "?"), or another origin, gives no position, as a file without an ephemeris: only the astrometric fit needs
    # it, and it falls back with its own warning
    parts = split(uppercase(frame), '/')
    if !(length(parts) <= 2 && parts[1] in ("EME2000", "ICRS", "J2000") && get(parts, 2, "BCRS") == "BCRS")
        @warn "$fname: meta.ephemeris is in the frame $(repr(frame)), not barycentric on ICRS's axes (EME2000, ICRS or ICRS/BCRS): the file gives no observer position"
        return nothing
    end
    p = SVector{3, Float64}(pos...)
    # Roman is about 0.01 AU from Earth: a position far from 1 AU is mislabeled (geocentric, say, or in other units)
    r = sqrt(sum(abs2, p)) / AU_KM
    if !(0.9 <= r <= 1.1)
        @warn "$fname: meta.ephemeris places Roman $(round(r; sigdigits = 3)) AU from the barycenter, not near Earth's orbit: the file gives no observer position"
        return nothing
    end
    vel = [get(e, "velocity_" * c, nothing) for c in ("x", "y", "z")]
    t = get(e, "time", nothing)
    if isfinite(epoch) && known(t) && all(known, vel)
        p += SVector{3, Float64}(vel...) * ((epoch - t) * 86400)
    end
    return p / AU_KM
end

"""
    load_area(fname) -> NamedTuple

Read a Roman WFI pixel area map (PAM) reference file.

# Returns
- `data::Matrix{Float32}`: the relative pixel area array, in `(y, x)` order.
- `meta`: the file's `roman.meta` tree, passed through as ASDF returns it.
"""
function load_area(fname::AbstractString)
    afr = _roman_tree(_load_asdf(fname), fname)
    return (; data = Matrix{Float32}(permutedims(afr["data"][])), meta = afr["meta"])
end

"""
    write_image(path, data; wcs = nothing, meta = Dict()) -> path

`data`, a matrix in CrowdPhot's `(y, x)` order, as an ASDF file in a Roman L2 file's layout, so that code written for
L2 files finds its parts: the array at `roman/data` (Float32, in the file's Python order, as [`load_image`](@ref) reads
it), the GWCS `wcs` (an L2 file's `meta.wcs`, as [`load_metadata`](@ref) returns it in `meta`) at `roman/meta/wcs`,
and `meta` at `roman/meta/crowdphot`, with CrowdPhot's `version` added, which says what made the file.
"""
function write_image(path::AbstractString, data::AbstractMatrix; wcs = nothing, meta::AbstractDict = Dict{String, Any}())
    a = permutedims(Float32.(data))
    nd = ASDF.NDArray(ASDF.LazyBlockHeaders(), nothing, a, reverse(collect(size(a))), "float32", nothing)
    m = Dict{String, Any}("crowdphot" => merge(Dict{String, Any}(meta), Dict{String, Any}("version" => string(pkgversion(parentmodule(@__MODULE__))))))
    wcs === nothing || (m["wcs"] = wcs)
    ASDF.save(path, Dict("roman" => Dict("meta" => m, "data" => nd)))
    return path
end
