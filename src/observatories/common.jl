# What every loader module shares (docs/src/cli/images.md, docs/src/cli/loaders/index.md): an image's name, and its times as Modified Julian Dates in
# UTC from the time scale the file states, by ERFA's (and astropy's) conventions.

"""
    image_name(path) -> String

An image's name, by which outputs, records and the command line's `--image` refer to it: its file name without
folders, a compression suffix (`.gz`, `.fz`) or its extension, so `/data/x.fits.gz` is `x` and `y.v2.fits` is `y.v2`.
A file streamed from MAST (`mast:<name>`, [`Roman.is_mast`](@ref CrowdPhot.Roman.is_mast)) is named by its file name the same way.
"""
image_name(path::AbstractString) = first(splitext(replace(basename(replace(path, r"^mast:" => "")), r"\.(gz|fz)$"i => "")))

# The IAU's defining constants of TCG and TCB (IAU 2000 B1.9, IAU 2006 B3): 1977 January 1, 0h TAI (as a TT MJD), where
# TT, TCG and TCB agree; and the rates L_G, L_B and offset TDB0 (s).
const _MJD_T0 = 43144.0003725
const _L_G = 6.969290134e-10
const _L_B = 1.550519768e-8
const _TDB0 = -6.55e-5

# A UTC MJD is ERFA's quasi-Julian date: on a day that ends with a leap second, the day's fraction is its seconds over
# 86401, so 23:59:60.5 has an MJD of its own.  TAI - UTC (s) at the UTC MJD `mjd`, from LeapSeconds.jl (ERFA's table and
# convention, the drift of UTC before 1972 included).
_dat(mjd) = -LeapSeconds.offset_utc_tai(mjd + 2_400_000.5)

# The UTC day starting at MJD `day0`: TAI - UTC at its start, its drift over the day before 1972 (ERFA's dlod), and the
# leap second at its end (dleap), in seconds, as ERFA's utctai and dtf2d find them.
function _utc_day(day0)
    dat0 = _dat(day0)
    dlod = 2 * (_dat(day0 + 0.5) - dat0)
    return (; dat0, dlod, dleap = _dat(day0 + 1) - (dat0 + dlod))
end

# UTC MJD -> TAI MJD (ERFA's utctai), and back (ERFA's taiutc, by iterating it).
function _utc_to_tai(mjd::Real)
    day0 = floor(mjd)
    d = _utc_day(day0)
    fd = (mjd - day0) * (86400 + d.dleap) / 86400 * (86400 + d.dlod) / 86400
    return day0 + fd + d.dat0 / 86400
end
function _tai_to_utc(mjd::Real)
    u = Float64(mjd)
    for _ in 1:3
        u += mjd - _utc_to_tai(u)
    end
    return u
end

"""
    _tai_mjd(mjd, scale) -> Float64

The TAI Modified Julian Date of the time `mjd` in time scale `scale` (a FITS `TIMESYS` or an astropy scale name,
case-insensitive): UTC (a quasi-Julian date, as ERFA's) by the leap seconds; TAI (or IAT); TT (or TDT, ET) by
TAI = TT - 32.184 s; GPS by TAI = GPS + 19 s; TDB as TT, from which it differs by less than 2 ms; TCG and TCB by the
IAU's rate definitions to TT and TDB.  Any other scale (UT1, a local clock) is an error naming it.  TAI is continuous,
so times are averaged in it.
"""
function _tai_mjd(mjd::Real, scale::AbstractString)
    s = lowercase(strip(scale))
    s == "utc" && return _utc_to_tai(mjd)
    s in ("tai", "iat") && return Float64(mjd)
    s in ("tt", "tdt", "et") && return mjd - 32.184 / 86400
    s == "gps" && return mjd + 19 / 86400
    s == "tdb" && return _tai_mjd(mjd, "tt")
    s == "tcg" && return _tai_mjd(mjd - _L_G * (mjd - _MJD_T0), "tt")
    s == "tcb" && return _tai_mjd(mjd - _L_B * (mjd - _MJD_T0) + _TDB0 / 86400, "tdb")
    throw(ArgumentError("the time scale $(repr(String(scale))) is not one CrowdPhot converts to UTC (UTC, TAI, TT, GPS, TDB, TCG or TCB)"))
end

"The UTC MJD (ERFA's quasi-Julian date) of the time `mjd` in time scale `scale` (as [`_tai_mjd`](@ref))."
_utc_mjd(mjd::Real, scale::AbstractString) = lowercase(strip(scale)) == "utc" ? Float64(mjd) : _tai_to_utc(_tai_mjd(mjd, scale))

"""
    _iso_time(s) -> (; date, secs, ms) or nothing

An ISO 8601 time without an offset (`2026-09-29T19:58:33.129`, or with a space for the `T`): its date, its seconds
since the day's start (to the digits given; 23:59:60.x, a leap second, is read here and checked against the day by
`_calendar_mjd`), and those seconds to the millisecond for a `DateTime`.  `nothing` for any other string: the whole string must be the time, so an offset or
anything else after it is not dropped.
"""
function _iso_time(s::AbstractString)
    m = match(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.(\d+))?$", strip(s))
    m === nothing && return nothing
    y, mo, d, h, mi, sec = (parse(Int, m[i]) for i in 1:6)
    (1 <= mo <= 12 && 1 <= d <= Dates.daysinmonth(y, mo) && h <= 23 && mi <= 59 && (sec <= 59 || (sec == 60 && h == 23 && mi == 59))) || return nothing
    frac = m[7] === nothing ? "" : m[7]
    secs = 3600h + 60mi + sec + (isempty(frac) ? 0.0 : parse(Float64, "0." * frac))
    ms = 1000 * (3600h + 60mi + sec) + (isempty(frac) ? 0 : parse(Int, rpad(first(frac, 3), 3, '0')))
    return (; date = Dates.Date(y, mo, d), secs, ms)
end

# The MJD, in its own scale, of a time given as a date and seconds of the day: a UTC day ending with a leap second has
# 86401 of them (ERFA's dtf2d); every other scale's day has 86400.  `nothing` for seconds the day does not have (23:59:60
# on a day without a leap second, or in a scale without them).
function _calendar_mjd(date::Dates.Date, secs::Real, scale::AbstractString)
    day0 = Dates.value(date - Dates.Date(1858, 11, 17))
    len = lowercase(strip(scale)) == "utc" ? 86400 + _utc_day(day0).dleap : 86400
    return secs < len ? day0 + secs / len : nothing
end

# A DateTime of a parsed time, to the millisecond; a time during a leap second (which DateTime cannot hold) as 23:59:59.999.
_datetime(t) = Dates.DateTime(t.date) + Dates.Millisecond(min(t.ms, 86_399_999))

# A loader's PSF calibration for total fluxes (`calibrate_psf`): each node of `psf` (an `ImagePSF`, or a
# `GriddedPSFModel` of them) scaled so that its light within `radius` arcsec of its center on the sky is `ee`, the
# fraction of a star's light the observatory's encircled-energy curve puts there.  The curves are for circles on the sky
# (as on distortion-free images), so each node is measured in its own pixel scales on the image `img` (`_pixel_scales`
# from `img.to_sky`, at the node's position; a constant PSF at the image's center): on an image whose pixels differ in
# x and y, and in size across the field, a circle on the sky is a different ellipse in pixels at each node.  Returns
# the scaled PSF and each node's factor.  A PSF whose stamp does not reach the circle (a bootstrap's of too small a
# `size`) is an error, naming `instrument`.
function _calibrate_nodes(psf, img, radius, ee; instrument)
    nodes, ys, xs = psf isa PSF.GriddedPSFModel ? (psf.psfs, psf.grid_y, psf.grid_x) : ([psf], [(img.ny + 1) / 2], [(img.nx + 1) / 2])
    scales = [_pixel_scales(img.to_sky, y, x) for (y, x) in zip(ys, xs)]
    # each node's stamp must hold the circle: along y and along x, its reach (from its origin to its nearest edge along
    # that axis, as Joint._psf_reach measures it) at least the circle's half-width there in native px
    for (n, (sy, sx)) in zip(nodes, scales)
        ry, rx = _axis_reach(n)
        (ry >= radius / sy && rx >= radius / sx) ||
            throw(ArgumentError("the PSF's stamp reaches $(round(ry; digits = 2)) x $(round(rx; digits = 2)) px (y x) from its center, less than the " *
                                "$(round(radius / sy; digits = 2)) x $(round(radius / sx; digits = 2)) px of the $(round(radius; digits = 4))\" circle " *
                                "$instrument's PSFs are calibrated within; a bootstrap's needs a larger size"))
    end
    sums = [_light_within(n, radius; scale) for (n, scale) in zip(nodes, scales)]
    all(s -> isfinite(s) && s > 0, sums) || throw(ArgumentError("the PSF's light within $radius\" of its center is not positive at every node"))
    node_scale = ee ./ sums
    return (; psf = PSF.scale_nodes(psf, node_scale), node_scale)
end

# A node's reach (native px) from its origin to its stamp's nearest edge, along y and along x
_axis_reach(n) = (min(n.origin.y - 1, size(n.data, 1) - n.origin.y) / n.oversampling[2], min(n.origin.x - 1, size(n.data, 2) - n.origin.x) / n.oversampling[1])

# The sky's arcsec per native px along y and along x at the image's pixel (y, x), from its map `to_sky(y, x) -> (ra,
# dec)` (degrees) by central differences.  The pixels' small skew is left out: each is taken as a rectangle on the sky.
function _pixel_scales(to_sky, y, x)
    # the separation of two nearby points (degrees), its RA difference taken across 0/360
    arcsec(a, b) = 3600 * hypot(((b[1] - a[1] + 540) % 360 - 180) * cosd((a[2] + b[2]) / 2), b[2] - a[2])
    return (arcsec(to_sky(y - 0.5, x), to_sky(y + 0.5, x)), arcsec(to_sky(y, x - 0.5), to_sky(y, x + 0.5)))
end

# A node's light within `r` of its center, in units of the star's flux: each sample's value times the area of its
# cell, 1 / oversampling native px along each axis about the sample, within the circle, by exact overlap (apertures.jl's).
# `scale` is (y, x) the size of a native px in `r`'s units: (1, 1) for `r` in native px, the pixel scales for `r` in
# arcsec, so that a circle on the sky is measured in pixels of any shape.
function _light_within(n, r; scale = (1.0, 1.0))
    osx, osy = n.oversampling
    sy, sx = scale
    oy, ox = n.origin.y, n.origin.x
    # only the samples whose cells can reach the circle
    ry, rx = r / sy, r / sx                # the circle's half-widths in native px
    is = max(firstindex(n.data, 1), floor(Int, oy - ry * osy - 1)):min(lastindex(n.data, 1), ceil(Int, oy + ry * osy + 1))
    js = max(firstindex(n.data, 2), floor(Int, ox - rx * osx - 1)):min(lastindex(n.data, 2), ceil(Int, ox + rx * osx + 1))
    area = sum(n.data[i, j] * _circular_overlap_single_exact((j - ox - 0.5) * sx / osx, (i - oy - 0.5) * sy / osy, (j - ox + 0.5) * sx / osx,
                                                              (i - oy + 0.5) * sy / osy, r) for j in js, i in is; init = 0.0)
    return area / (sx * sy)                # the cells' areas back in native px², in which the samples integrate to the flux
end
