"""
    CrowdPhot.GenericFITS

The generic FITS loader: FITS images without instrument-specific calibration, read by the header keywords and
options the caller gives (docs/src/cli/loaders/generic_fits.md).  Like every loader module, it provides
`recognizes`, `load_metadata` and `load_image`, which are not exported: call them qualified,
`GenericFITS.load_image`.
"""
module GenericFITS

import CFITSIO
import FITSIO
import GWCS
using ..CrowdPhot: image_name, calc_total_error, Background2D, _iso_time, _calendar_mjd, _tai_mjd, _tai_to_utc
using ..CrowdPhot.Sky: sky_map
using ..CrowdPhot.Joint: _background_settings

"""
    recognizes(path) -> Bool

Whether `path` is a FITS file: one that begins with the FITS signature, `SIMPLE  =` (a tile-compressed file, such as
`.fits.fz`, among them), or a gzip-compressed FITS file, which begins with gzip's signature and whose name ends in
`.fits.gz`, `.fit.gz` or `.fts.gz`.  CFITSIO reads both kinds of compression; it decompresses a gzip file whole on
opening it, so tile compression is the faster of the two.  This loader reads any FITS image, so loaders for particular
instruments are asked first.
"""
function recognizes(path::AbstractString)
    isfile(path) || return false
    head = open(io -> read(io, 9), path)
    String(copy(head)) == "SIMPLE  =" && return true
    return length(head) >= 2 && head[1] == 0x1f && head[2] == 0x8b && occursin(r"\.(fits|fit|fts)\.gz$"i, path)
end

const _KeyName = Union{Nothing, AbstractString}

"""
    load_metadata(path; science = nothing, band_key = "FILTER", time_key = nothing, start_time_key = nothing,
                  exposure_time_key = nothing, image_options...) -> NamedTuple

The metadata of a FITS image, without reading its pixels:

- `name`: the image's name ([`CrowdPhot.image_name`](@ref));
- `ny`, `nx`: the size of its science HDU, `science` (a 1-based number or an `EXTNAME`; by default the first HDU
  holding a 2-dimensional image);
- `pixel_origin`: 1, the origin of a FITS WCS's pixels, in which positions are written out (docs/src/cli/index.md,
  "Pixel coordinates in outputs");
- `to_sky`: the map of that HDU's FITS WCS, `to_sky(y, x) -> (ra, dec)` (1-based pixels, degrees, ICRS), from any
  celestial system GWCS converts to ICRS ([`CrowdPhot.Sky.sky_map`](@ref)); `nothing` for a header without a WCS (no
  `CTYPE1` or `CTYPE2`).  A WCS without celestial axes, or in a system GWCS cannot convert, is an error;
- `band`: the value of the header keyword `band_key`, as a string; `nothing` when the header lacks it, or with
  `band_key = nothing`;
- `epoch`: the middle of the exposure as a Modified Julian Date in UTC, from the header's times in the scale its
  `TIMESYS` states (UTC when absent) ([Epochs](@ref cli_images_epoch)): the keyword `time_key` (the middle, an MJD or
  an ISO time), or `start_time_key` plus half of `exposure_time_key` (s); with none of them, `MJD-AVG`, else
  `DATE-AVG`, else `DATE-OBS` plus half of `EXPTIME`.  `NaN` when the header lacks them;
- `observer`: `nothing` (the image says nothing of where it was taken; the astrometric fit takes Earth's center);
- `instrument`, `detector`: the header's `INSTRUME` and `DETECTOR` as strings, the latter followed by `CCDCHIP` when
  the header has it (`"WFC1"` for ACS/WFC's chip 1, as HST names them); `nothing` when the header lacks the keyword.
  `register` gives each detector its own common part ([`CrowdPhot.Astrometry.detector_key`](@ref));
- `meta`: the science HDU's header, as a `Dict` of keyword to value (the image's header for a tile-compressed HDU, as
  astropy gives it, not its compression table's).  An extension whose header has `INHERIT = T` (the FITS convention
  by which an extension inherits the primary header's keywords, as HST's and JWST's files declare) also holds the
  primary header's keywords it lacks, but for the structural, checksum and WCS cards: its band, times, gain and other
  keywords may then be in either header.  The WCS is the science HDU's own.

A time keyword the caller named whose value cannot be read is `NaN` here and an error in [`load_image`](@ref), which
reads the same metadata by the same code; one of the standard keywords that cannot be read (a `DATE-OBS` without a
time, say) is passed over.  `image_options` are [`load_image`](@ref)'s other options, accepted and ignored here, so one set of
options serves both functions.
"""
function load_metadata(path::AbstractString; science::Union{Nothing, Integer, AbstractString} = nothing, band_key::_KeyName = "FILTER",
                       time_key::_KeyName = nothing, start_time_key::_KeyName = nothing, exposure_time_key::_KeyName = nothing,
                       saturate_key = nothing, zeropoint = 0, bad_pixels = nothing, errors = nothing, background = (;))
    FITSIO.FITS(path) do f
        return _metadata(f, _science_hdu(f, science, path), path; band_key, time_key, start_time_key, exposure_time_key, strict = false)
    end
end

"""
    load_image(path; science = nothing, band_key = "FILTER", time_key = nothing, start_time_key = nothing,
               exposure_time_key = nothing, saturate_key = nothing, zeropoint = 0, bad_pixels = nothing,
               errors, background = (;)) -> NamedTuple

The image: every field of [`load_metadata`](@ref) (with the same options), read by the same code, and its pixels.

- `errors` (required): how the per-pixel errors are made, a `NamedTuple` with `source` (`:map`, `:measured` or
  `:detector`, or the same as strings) and that source's keys (docs/src/cli/loaders/generic_fits.md, "Errors"): `map` (an HDU of the
  file, by name or 1-based number, or a file) and `type` (`:rms`, `:variance` or `:inverse_variance`); `gain_key` (a
  keyword, or a vector of keywords whose values are multiplied: counts per data unit) and `poisson = true` (`false`
  drops the sources' Poisson term, and the gain, with `:measured`); `read_noise_key` (electrons, with `:detector`).
  `:measured` is SExtractor's: ``\\sigma^2 = \\sigma_\\mathrm{bkg}^2 + \\max(d - B, 0)/g``; `:detector` is DOLPHOT's:
  ``\\sigma^2 = \\max(d, B)/g + r^2/g^2``, both by `calc_total_error`.
- `background`: the background options, as `JointLoopOptions`' `background` (`bkg_box_size`, `bkg_estimator`,
  `bkg_rms_estimator`, and the mesh's settings, such as `filter_size`), for the background level and RMS the computed
  errors use.
- `saturate_key`: the keyword holding the level at or above which a pixel is masked; no masking when the header lacks
  it.
- `bad_pixels`: a mask, nonzero pixels masked: an HDU of the file (by name or number), or a file, whose first
  2-dimensional image is read.  A string that names an HDU of the file is that HDU; otherwise it is a path, in which
  `{name}` and `{band}` are replaced by the image's name and band.  `errors.map` is read the same way.
- `zeropoint`: the zeropoint of the instrumental magnitudes.

The result's pixels, in CrowdPhot's `(y, x)` order: `data` (`Float32`, 0 where `weight` is 0), `weight` (each pixel's
inverse variance, 0 where the pixel is unusable: its data or error not finite (an integer image's `BLANK` pixels among
them; `BSCALE` and `BZERO` are applied), its error not positive, at or above
the saturation level, or marked by `bad_pixels`), `err` (each pixel's error, before masking); the units: `flux_unit`
(the header's `BUNIT`, else `"data"`), `mag_system = "instrumental"`, `zeropoint`, `flux_scale = 1`; and
`saturation` (the level, `NaN` without one) and `gain` (the effective gain used, `NaN` when none was).

A fact every fit needs is an error here when the file lacks it: the band (unless `band_key = nothing`, for a caller who
supplies the band), the WCS, and the gain and read noise where the errors use them, each naming the keyword and the
file.  A gain of 0 or less is an error naming the keyword and its value.
"""
function load_image(path::AbstractString; science::Union{Nothing, Integer, AbstractString} = nothing, band_key::_KeyName = "FILTER",
                    time_key::_KeyName = nothing, start_time_key::_KeyName = nothing, exposure_time_key::_KeyName = nothing,
                    saturate_key::_KeyName = nothing, zeropoint::Real = 0, bad_pixels::Union{Nothing, Integer, AbstractString} = nothing,
                    errors::Union{Nothing, NamedTuple} = nothing, background::NamedTuple = (;))
    errors === nothing && throw(ArgumentError("load_image needs `errors`, how the per-pixel errors are made: (; source = :map, map, type), (; source = :measured, gain_key), or (; source = :detector, gain_key, read_noise_key)"))
    src = Symbol(get(errors, :source, :none))
    src in (:map, :measured, :detector) || throw(ArgumentError("errors.source must be :map, :measured or :detector, not $(repr(get(errors, :source, nothing)))"))
    bkg = _background_settings(background)       # checks them, as JointLoopOptions does
    FITSIO.FITS(path) do f
        hdu = _science_hdu(f, science, path)
        md = _metadata(f, hdu, path; band_key, time_key, start_time_key, exposure_time_key, strict = true)
        band_key !== nothing && md.band === nothing && throw(ArgumentError("$path has no band: its header has no $band_key (band_key)"))
        md.to_sky === nothing && throw(ArgumentError("$path has no WCS in its science HDU's header, which every fit needs"))
        hdr = md.meta
        data = Matrix{Float32}(permutedims(_read_image(hdu)))
        # the masks
        bad = falses(size(data))
        bad_pixels === nothing || (bad .|= _read_plane(f, bad_pixels, path, md, size(data), "bad_pixels") .!= 0)
        saturation = saturate_key === nothing ? NaN : Float64(something(_number(hdr, saturate_key, path; required = false), NaN))
        isnan(saturation) || (bad .|= data .>= saturation)
        unusable(d, b) = b || !isfinite(d)
        # the errors
        gain = NaN
        err = if src === :map
            haskey(errors, :map) && haskey(errors, :type) || throw(ArgumentError("errors with source = :map needs `map` (an HDU or a file) and `type` (:rms, :variance or :inverse_variance)"))
            m = Float64.(_read_plane(f, errors.map, path, md, size(data), "errors.map"))
            t = Symbol(errors.type)
            t in (:rms, :variance, :inverse_variance) || throw(ArgumentError("errors.type must be :rms, :variance or :inverse_variance, not $(repr(errors.type))"))
            # a negative variance, or an inverse variance of 0 or less, makes the pixel unusable (an error of NaN or Inf)
            Float32.(t === :rms ? m : t === :variance ? (x -> x >= 0 ? sqrt(x) : NaN).(m) : (x -> x > 0 ? 1 / sqrt(x) : NaN).(m))
        else
            poisson = src === :detector || Bool(get(errors, :poisson, true))
            poisson && (gain = _gain(hdr, get(errors, :gain_key, nothing), path))
            mask = unusable.(data, bad)
            b = Background2D(ifelse.(mask, 0.0f0, data), bkg.box; estimator = bkg.estimator, rms_estimator = bkg.rms_estimator,
                             mask, bkg.kws...)
            B = b.background
            if src === :measured
                Float32.(poisson ? calc_total_error.(data .- B, b.background_rms, gain) : b.background_rms)
            else
                rk = get(errors, :read_noise_key, nothing)
                rk === nothing && throw(ArgumentError("errors with source = :detector needs `read_noise_key`, the header keyword holding the read noise (electrons)"))
                r = _number(hdr, rk, path; what = "read noise")
                Float32.(calc_total_error.(data .- B, sqrt.(max.(B, 0) ./ gain .+ r^2 / gain^2), gain))
            end
        end
        weight = Float32.(1 ./ Float64.(err) .^ 2)
        # usable: not masked, finite data, and an error and a weight both finite and positive
        usable(q, d, e, w) = !q && isfinite(d) && isfinite(e) && e > 0 && isfinite(w) && w > 0
        out = .!usable.(bad, data, err, weight)
        weight[out] .= 0
        data[out] .= 0              # an unusable pixel carries no information, and its value stays finite
        flux_unit = haskey(hdr, "BUNIT") ? String(strip(string(hdr["BUNIT"]))) : "data"
        return merge(md, (; data, weight, err, flux_unit = isempty(flux_unit) ? "data" : flux_unit, mag_system = "instrumental",
                          zeropoint = Float64(zeropoint), flux_scale = 1.0, saturation, gain))
    end
end

# The image's metadata from its open science HDU of the open file `f`, without its pixels: the one parser
# `load_metadata` and `load_image` share.  `strict`: a time whose value cannot be read is an error, not NaN.
function _metadata(f, hdu, path; band_key, time_key, start_time_key, exposure_time_key, strict)
    nx, ny = size(hdu)                  # FITS axis 1 is the column
    own = _header_dict(FITSIO.read_header(hdu))
    to_sky = (haskey(own, "CTYPE1") || haskey(own, "CTYPE2")) ? sky_map(GWCS.parse_fits_wcs(hdu), path) : nothing
    hdr = hdu.ext > 1 && get(own, "INHERIT", false) === true ? _inherit(own, _header_dict(FITSIO.read_header(f[1]))) : own
    band = band_key === nothing || !haskey(hdr, band_key) ? nothing : String(strip(string(hdr[band_key])))
    epoch = _epoch(hdr, path; time_key, start_time_key, exposure_time_key, strict)
    card(k) = haskey(hdr, k) && !isempty(strip(string(hdr[k]))) ? String(strip(string(hdr[k]))) : nothing
    instrument = card("INSTRUME"); detector = card("DETECTOR")
    detector === nothing || card("CCDCHIP") === nothing || (detector *= card("CCDCHIP"))
    return (; name = image_name(path), ny, nx, pixel_origin = 1, to_sky, band, epoch, observer = nothing, instrument, detector, meta = hdr)
end

# The cards of a primary header an extension does not inherit (FITS's INHERIT convention): its structure, and checksums
# that are the primary HDU's own.
const _NOT_INHERITED = r"^(SIMPLE|BITPIX|NAXIS\d*|EXTEND|XTENSION|PCOUNT|GCOUNT|EXTNAME|EXTVER|EXTLEVEL|INHERIT|CHECKSUM|DATASUM|BSCALE|BZERO|BLANK)$"

# An extension's header `own` with the keywords of the primary header `primary` it lacks, but its WCS's: the WCS is
# the extension's own, as `to_sky` reads it, and a product written with this header must have the same.
function _inherit(own, primary)
    d = copy(own)
    for (k, v) in primary
        occursin(_NOT_INHERITED, k) || occursin(_WCS_KEY, k) || haskey(d, k) || (d[k] = v)
    end
    return d
end

# A tile-compressed HDU's structural cards, renamed to the image's, as astropy builds an image header from the table's.
const _ZCARDS = Dict("ZSIMPLE" => "SIMPLE", "ZTENSION" => "XTENSION", "ZBITPIX" => "BITPIX", "ZNAXIS" => "NAXIS", "ZEXTEND" => "EXTEND",
                     "ZBLOCKED" => "BLOCKED", "ZPCOUNT" => "PCOUNT", "ZGCOUNT" => "GCOUNT", "ZHECKSUM" => "CHECKSUM", "ZDATASUM" => "DATASUM")
# the table's own cards (its checksums among them, which the image's ZHECKSUM and ZDATASUM replace) and the compression's
const _TABLE_CARDS = ("XTENSION", "BITPIX", "NAXIS", "PCOUNT", "GCOUNT", "TFIELDS", "THEAP", "CHECKSUM", "DATASUM", "ZIMAGE", "ZCMPTYPE",
                      "ZQUANTIZ", "ZDITHER0", "ZSCALE", "ZZERO", "ZMASKCMP")

# The science header as a Dict, the first card of each keyword: COMMENT, HISTORY and cards without a value (FITSIO's
# `nothing`, taken as absent, so neither a band "nothing" nor a bad value) left out.  A tile-compressed HDU's header, as
# FITSIO reads it, is its compression table's: as astropy does, the image's structural cards take the place of the
# table's (ZNAXIS1 is NAXIS1, ...), the compression's own cards are left out, and CFITSIO's default name
# COMPRESSED_IMAGE is not the image's.
function _header_dict(h)
    z = haskey(h, "ZIMAGE") && h["ZIMAGE"] === true
    d = Dict{String, Any}()
    for (k, v) in zip(keys(h), values(h))
        (isempty(k) || k in ("COMMENT", "HISTORY") || v === nothing) && continue
        if z
            (k in _TABLE_CARDS || (k == "EXTNAME" && v == "COMPRESSED_IMAGE")) && continue
            occursin(r"^(NAXIS|TTYPE|TFORM|TUNIT|TSCAL|TZERO|TNULL|TDIM|ZTILE|ZNAME|ZVAL)\d+$", k) && continue
            # ZBLANK is an integer image's BLANK; a float image's undefined pixels are NaN, and its ZBLANK the compression's
            if k == "ZBLANK"
                haskey(h, "ZBITPIX") && h["ZBITPIX"] isa Integer && h["ZBITPIX"] > 0 || continue
                k = "BLANK"
            end
            m = match(r"^ZNAXIS(\d+)$", k)
            k = m === nothing ? get(_ZCARDS, k, k) : "NAXIS" * m[1]
        end
        haskey(d, k) || (d[k] = v)
    end
    # an extension's structural cards that CFITSIO's compression leaves out (a primary HDU's has SIMPLE instead)
    if z && !haskey(d, "SIMPLE")
        get!(d, "XTENSION", "IMAGE"); get!(d, "PCOUNT", 0); get!(d, "GCOUNT", 1)
    end
    return d
end

# The epoch (UTC MJD) from the header's times, in the scale its TIMESYS states; NaN when it lacks them.  `strict`
# applies to the keywords the caller named.
function _epoch(hdr, path; time_key, start_time_key, exposure_time_key, strict)
    time_key !== nothing && (start_time_key !== nothing || exposure_time_key !== nothing) &&
        throw(ArgumentError("give time_key (the middle of the exposure) or start_time_key and exposure_time_key, not both"))
    scale = haskey(hdr, "TIMESYS") ? strip(String(string(hdr["TIMESYS"]))) : "UTC"
    if time_key !== nothing
        t = _time_tai(hdr, time_key, scale, path, strict)
    elseif start_time_key !== nothing || exposure_time_key !== nothing
        t = _start_plus_half(hdr, something(start_time_key, "DATE-OBS"), something(exposure_time_key, "EXPTIME"), scale, path, strict)
    else
        # the standard keywords, each tried in turn: one that cannot be read (a date without a time, say) is passed over
        t = _time_tai(hdr, "MJD-AVG", scale, path, false)
        isnan(t) && (t = _time_tai(hdr, "DATE-AVG", scale, path, false))
        isnan(t) && (t = _start_plus_half(hdr, "DATE-OBS", "EXPTIME", scale, path, false))
    end
    return isnan(t) ? NaN : _tai_to_utc(t)
end

# The start plus half the length (s), in TAI, which is continuous; NaN without either.
function _start_plus_half(hdr, start_key, length_key, scale, path, strict)
    t = _time_tai(hdr, start_key, scale, path, strict)
    len = _number(hdr, length_key, path; required = false, strict)
    return isnan(t) || len === nothing ? NaN : t + len / 2 / 86400
end

# A time keyword's TAI MJD: a number is an MJD, a string an ISO time, both in `scale`; NaN when the header lacks it, and
# for a value that cannot be read, NaN or (strict) an error naming the keyword.
function _time_tai(hdr, key, scale, path, strict)
    haskey(hdr, key) || return NaN
    v = hdr[key]
    bad() = strict ? throw(ArgumentError("$path: the header's $key = $(repr(v)) is not a time (an MJD, or an ISO time yyyy-mm-ddTHH:MM:SS[.fff])")) : NaN
    if v isa Real && !(v isa Bool)
        isfinite(v) || return bad()
        return _tai_mjd(Float64(v), scale)
    end
    v isa AbstractString || return bad()
    t = _iso_time(v)
    t === nothing && return bad()
    m = _calendar_mjd(t.date, t.secs, scale)
    m === nothing && return bad()
    return _tai_mjd(m, scale)
end

# A number from the header: `nothing` without the keyword unless `required`, then an error naming it; a value that is
# not a finite number an error (or `nothing`, not `strict`).
function _number(hdr, key, path; required::Bool = true, strict::Bool = true, what = "value")
    if !haskey(hdr, key)
        required && throw(ArgumentError("$path has no $what: its header has no $key"))
        return nothing
    end
    v = hdr[key]
    v isa Real && !(v isa Bool) && isfinite(v) && return Float64(v)
    strict || return nothing
    throw(ArgumentError("$path: the header's $key = $(repr(v)) is not a number"))
end

# The effective gain: the product of the values of `keys` (one keyword, or several), which must be positive.
function _gain(hdr, keys, path)
    keys === nothing && throw(ArgumentError("the errors need `gain_key`, the header keyword (or keywords, multiplied) holding the gain in counts per data unit; or poisson = false"))
    ks = keys isa AbstractString ? [keys] : collect(keys)
    g = 1.0
    for k in ks
        v = _number(hdr, k, path; what = "gain")
        v > 0 || throw(ArgumentError("$path: the header's $k = $v; a gain must be positive"))
        g *= v
    end
    return g
end

# A plane the size of the image: an HDU of the open file `f` (by number, or a name it has), or else a file (`{name}` and
# `{band}` replaced), whose first 2-dimensional image is read.
function _read_plane(f, spec, path, md, dims, what)
    a = if spec isa Integer || _find_hdu(f, spec) !== nothing
        _read_image(_science_hdu(f, spec, path))
    else
        occursin("{band}", spec) && md.band === nothing && throw(ArgumentError("$what $(repr(spec)) needs the image's band, which $path does not give"))
        p = replace(spec, "{name}" => md.name, "{band}" => something(md.band, ""))
        isfile(p) || throw(ArgumentError("$what $(repr(spec)) is neither an HDU of $path nor a file$(p == spec ? "" : " ($p)")"))
        FITSIO.FITS(g -> _read_image(_science_hdu(g, nothing, p)), p)
    end
    a = permutedims(a)
    size(a) == dims || throw(DimensionMismatch("$what is $(size(a, 1)) x $(size(a, 2)), but $path's image is $(dims[1]) x $(dims[2])"))
    return a
end

# An image HDU's values as stored, (x, y), in Float64: CFITSIO's null-aware read applies BSCALE and BZERO and gives NaN
# for an integer image's BLANK pixels, which FITSIO's `read` (no null value) returns as ordinary, scaled numbers.
# shortcut: FITSIO's HDU fields `fitsfile` and `ext` (its open file, not reopened, which a gzip file would decompress
# again); use FITSIO's own read once it takes a null value.
function _read_image(hdu)
    a = Array{Float64}(undef, size(hdu))
    CFITSIO.fits_movabs_hdu(hdu.fitsfile, hdu.ext)
    CFITSIO.fits_read_pix(hdu.fitsfile, ntuple(_ -> 1, ndims(a)), length(a), NaN, a)
    return a
end

# The science HDU of an open FITS file: `science` (a 1-based number or an `EXTNAME`), or the first 2-dimensional image.
function _science_hdu(f, science, path)
    hdu = if science === nothing
        i = findfirst(k -> _is_image(f[k]), 1:length(f))
        i === nothing && throw(ArgumentError("$path has no HDU holding a 2-dimensional image"))
        f[i]
    elseif science isa Integer
        1 <= science <= length(f) || throw(ArgumentError("$path has HDUs 1 to $(length(f)), not $science"))
        f[science]
    else
        i = _find_hdu(f, science)
        i === nothing && throw(ArgumentError("$path has no HDU named $(repr(science))"))
        f[i]
    end
    _is_image(hdu) || throw(ArgumentError("$path: HDU $(repr(something(science, 1))) holds no 2-dimensional image"))
    return hdu
end

_is_image(h) = h isa FITSIO.ImageHDU && ndims(h) == 2 && all(>(0), size(h))

# The index of the HDU named `name`, ignoring case as CFITSIO does, or `nothing`.  Every EXTNAME (and ZEXTNAME) card
# counts, for DES's tile-compressed files (.fits.fz), whose HDUs carry two EXTNAME cards, CFITSIO's default
# COMPRESSED_IMAGE first and the image's own name (SCI, MSK, WGT) after it.  FITS allows a keyword once, and FITSIO's
# `haskey(f, name)` and `f[name]` read only the first; a file CFITSIO compresses itself has one EXTNAME, which both
# read.
function _find_hdu(f, name::AbstractString)
    want = uppercase(strip(name))
    for i in 1:length(f)
        h = FITSIO.read_header(f[i])
        any(((k, v),) -> k in ("EXTNAME", "ZEXTNAME") && uppercase(strip(string(v))) == want, zip(keys(h), values(h))) && return i
    end
    return nothing
end

"""
    has_hdu(path, name) -> Bool
    has_hdu(path, n::Integer) -> Bool

Whether the FITS file `path` has an HDU named `name` (its `EXTNAME`, ignoring case), as [`load_image`](@ref) asks of
`bad_pixels` and `errors.map` before taking them for a file's path; or an HDU numbered `n` (from 1).
"""
has_hdu(path::AbstractString, name::AbstractString) = FITSIO.FITS(f -> _find_hdu(f, name) !== nothing, path)
has_hdu(path::AbstractString, n::Integer) = FITSIO.FITS(f -> 1 <= n <= length(f), path)

# A FITS WCS's keywords (WCS Papers I to III, and SIP), with an alternate description's letter: those a product copies
# from its image's header.
const _WCS_KEY = r"^(WCSAXES|WCSNAME|RADESYS|RADECSYS|EQUINOX|LONPOLE|LATPOLE|(CTYPE|CUNIT|CRPIX|CRVAL|CDELT|CROTA)\d+|(CD|PC|PV|PS)\d+_\d+)[A-Z]?$|^(A|B|AP|BP)_(ORDER|DMAX|\d+_\d+)$"

"""
    write_image(path, data; header, meta = Dict()) -> path

An array on an image's pixels (CrowdPhot's `(y, x)` order) as a FITS file: `data` in the primary HDU (as `Float32`),
whose header holds the WCS keywords of `header` (the image's header, as [`load_metadata`](@ref)'s `meta` gives it),
so that the array lines up with the image it came from, the cards of `meta` (keyword => value), and what made the file:
`ORIGIN = 'CrowdPhot'` and `CRPHTVER`, CrowdPhot's version, as [`CrowdPhot.PSF.write_stpsf`](@ref) writes it.
"""
function write_image(path::AbstractString, data::AbstractMatrix; header::AbstractDict, meta::AbstractDict = Dict{String, Any}())
    wcs = sort!([k for k in keys(header) if occursin(_WCS_KEY, k)])
    m = collect(pairs(meta))
    names = vcat(wcs, String.(first.(m)), ["ORIGIN", "CRPHTVER"])
    vals = Any[[header[k] for k in wcs]; last.(m); "CrowdPhot"; string(pkgversion(parentmodule(@__MODULE__)))]
    comments = vcat(fill("", length(wcs) + length(m)), ["the software that made the file", "CrowdPhot version"])
    FITSIO.FITS(f -> write(f, permutedims(Float32.(data)); header = FITSIO.FITSHeader(names, vals, comments)), path, "w")
    return path
end

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :recognizes, :load_metadata, :load_image, :has_hdu, :write_image))
end

end # module GenericFITS
