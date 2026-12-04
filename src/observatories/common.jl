# What every loader module shares (docs/src/cli/images.md, docs/src/cli/loaders/index.md): an image's name, and its times as Modified Julian Dates in
# UTC from the time scale the file states, by ERFA's (and astropy's) conventions.

"""
    image_name(path) -> String

An image's name, by which outputs, records and the command line's `--image` refer to it: its file name without
folders, a compression suffix (`.gz`, `.fz`) or its extension, so `/data/x.fits.gz` is `x` and `y.v2.fits` is `y.v2`.
"""
image_name(path::AbstractString) = first(splitext(replace(basename(path), r"\.(gz|fz)$"i => "")))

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
