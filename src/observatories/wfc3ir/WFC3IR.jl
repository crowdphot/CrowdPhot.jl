"""
    CrowdPhot.WFC3IR

The loader of HST WFC3/IR calibrated exposures (`_flt.fits`, from calwf3): their data, errors and DQ, their WCS, and
the photometric calibration of their headers (docs/src/cli/loaders/wfc3ir.md).  Its default PSFs and
calibration tables come from the reference registry ([`CrowdPhot.ReferenceData`](@ref)).  Like every loader module, it
provides `recognizes`, `load_metadata` and `load_image`, which are not exported: call them qualified,
`WFC3IR.load_image`.
"""
module WFC3IR

import FITSIO
using ..CrowdPhot: image_name, _offline
import ..CrowdPhot.GenericFITS
import ..CrowdPhot.PSF
import ..CrowdPhot.ReferenceData
import ..CrowdPhot.Joint

"""
    DQ_FLAGS

calwf3's data-quality bits of a WFC3/IR exposure by name, as hstcal's `wf3dq.h` names them (IR meanings).  In an
`_flt.fits` file, `SATPIXEL` marks a pixel with no usable read (calwf3 sets its data to 0), not one that saturated
partway up the ramp, whose rate is fitted from its reads before saturation.
"""
const DQ_FLAGS = Dict{Symbol, UInt16}(
    :SOFTERR => 1,          # Reed-Solomon decoding error
    :DATALOST => 2,         # data replaced by fill value
    :DETECTORPROB => 4,     # bad detector pixel or beyond aperture
    :BADZERO => 8,          # deviant zero-read pixel
    :HOTPIX => 16,          # hot pixel
    :UNSTABLE => 32,        # unstable pixel (and a ramp of high curvature)
    :WARMPIX => 64,         # warm pixel
    :BADBIAS => 128,        # bad bias value
    :SATPIXEL => 256,       # full-well saturated (no usable read, in a _flt file)
    :BADFLAT => 512,        # bad flat-field value
    :SPIKE => 1024,         # cosmic-ray spike detected in the ramp fit
    :ZEROSIG => 2048,       # zero-read signal correction (not written to a _flt file)
    :DATAREJECT => 8192,    # cosmic ray found by the ramp fit: in an _ima file's reads only, never in a _flt file
    :CROSSTALK => 16384)    # ghost or crosstalk

"""
The DQ flags [`load_image`](@ref) masks by default: the pixels whose value is not a measurement (`SOFTERR`,
`DATALOST`, `DETECTORPROB`, `SATPIXEL`), and those whose value calwf3 marks as unreliable (`BADZERO`, `HOTPIX`,
`UNSTABLE`, `BADBIAS`), as DOLPHOT does.  Masking the latter makes no measurable difference to the photometry
(docs/src/cli/loaders/wfc3ir.md, "Validation").
"""
const DEFAULT_DQ_FLAGS = (:SOFTERR, :DATALOST, :DETECTORPROB, :SATPIXEL, :BADZERO, :HOTPIX, :UNSTABLE, :BADBIAS)

# The header keywords of the epoch: the exposure's start (an MJD, UTC) plus half its length (s)
const TIME_KEYS = (; band_key = "FILTER", time_key = nothing, start_time_key = "EXPSTART", exposure_time_key = "EXPTIME")

"""
    recognizes(path) -> Bool

Whether `path` is a WFC3/IR calibrated exposure: a FITS file whose primary header says `TELESCOP = 'HST'`,
`INSTRUME = 'WFC3'` and `DETECTOR = 'IR'`, with one `SCI` extension, an `ERR` and a `DQ` (a raw or `_ima` file has
one `SCI` per read; a drizzled one has no `ERR`).  Asked before the generic FITS loader, which reads any FITS image.
"""
function recognizes(path::AbstractString)
    GenericFITS.recognizes(path) || return false
    FITSIO.FITS(path) do f
        h = FITSIO.read_header(f[1])
        card(k) = haskey(h, k) ? uppercase(strip(string(h[k]))) : ""
        (card("TELESCOP") == "HST" && card("INSTRUME") == "WFC3" && card("DETECTOR") == "IR") || return false
        names = [uppercase(strip(string(get(FITSIO.read_header(f[i]), "EXTNAME", "")))) for i in 2:length(f)]
        return count(==("SCI"), names) == 1 && "ERR" in names && "DQ" in names
    end
end

"""
    load_metadata(path) -> NamedTuple

The metadata of a WFC3/IR exposure, without its pixels, as [`GenericFITS.load_metadata`](@ref
CrowdPhot.GenericFITS.load_metadata) reads it from the `SCI` extension (which inherits the primary header): `name`,
`ny`, `nx`, `pixel_origin` (1), `to_sky` (its FITS WCS, TAN with SIP), `band` (`FILTER`), `epoch` (`EXPSTART` plus
half of `EXPTIME`, in UTC), `observer` (`nothing`: the files give no position of HST, and the astrometric fit takes
Earth's center, 7000 km from HST at most), and `meta` (the header).  [`load_image`](@ref) returns the same values.
"""
function load_metadata(path::AbstractString)
    FITSIO.FITS(path) do f
        return GenericFITS._metadata(f, GenericFITS._science_hdu(f, "SCI", path), path; TIME_KEYS..., strict = false)
    end
end

"""
    load_image(path; dq_flags = DEFAULT_DQ_FLAGS, mag_system = :ab, reference_set = nothing, offline = CrowdPhot._offline()) -> NamedTuple

Read a WFC3/IR calibrated exposure (`_flt.fits`), full-frame or a subarray, and calibrate it.  calwf3's flat field makes the sky
uniform, which leaves a star's counts depending on the area of the pixels it falls on (up to 4% for WFC3/IR), so the
data and errors are multiplied by STScI's pixel area map, after which the published zeropoints apply (STScI, "Pixel
Area Maps", https://www.stsci.edu/hst/instrumentation/wfc3/data-analysis/pixel-area-maps; ISR WFC3-2010-08).  The map is the reference set's, fetched as any reference file (`offline`, by default
whether `CROWDPHOT_OFFLINE` is set; [`ReferenceData.reference_file`](@ref CrowdPhot.ReferenceData.reference_file)), and a
subarray takes its own region of it, placed by the `SCI` header's `LTV1` and `LTV2`.

- `dq_flags`: the [`DQ_FLAGS`](@ref) names that mask a pixel, by default [`DEFAULT_DQ_FLAGS`](@ref) (`SOFTERR`,
  `DATALOST`, `DETECTORPROB`, `SATPIXEL`, `BADZERO`, `HOTPIX`, `UNSTABLE`, and `BADBIAS`).
- `mag_system`: the magnitudes' system, `:ab` (the default), `:vega` or `:st`.
  - AB and ST come from the exposure's own `PHOTFNU` and `PHOTFLAM`, which calwf3 computes for its date.
  - Vega takes the band's AB - Vega offset, `ABMAG - VEGAMAG` of STScI's published zeropoints, from the reference set.
    The time-dependent calibration scales each filter's throughput by one factor (its pivot wavelength is the same at
    every date), so the offset does not change with time.
- `reference_set`: the name of the WFC3/IR reference set the zeropoints come from, by default the newest
  ([`ReferenceData.reference_set`](@ref CrowdPhot.ReferenceData.reference_set)).

Returns every field of [`load_metadata`](@ref), read by the same code, and:

- `data`: the `SCI` array (e⁻/s) times the pixel area map, `Float32`, 0 wherever `weight` is 0;
- `err`: the `ERR` array times the pixel area map;
- `dq`: `true` where any of `dq_flags` is set;
- `weight`: `1 / err²`, and 0 where `dq` is set, or the data or the error is not finite, or the error is not positive
  (as for a pixel with no reads);
- `flux_unit`, `mag_system`, `zeropoint`, `flux_scale`: fluxes in nJy, `flux_scale` the data units per nJy,
  `1 / (PHOTFNU * 1e9)`; `zeropoint` 31.4 for AB, `31.4 - (ABMAG - VEGAMAG)` for Vega, and for ST
  `1.4 - 2.5 log10(PHOTFLAM / PHOTFNU)`;
- `jy_per_unit`: `PHOTFNU`, Jy per e⁻/s;
- `detector_offset`: `(y, x)`, the full frame's pixels before the image's first (`-LTV2`, `-LTV1`): `(0, 0)` for a
  full-frame exposure, `(379, 379)` for an IRSUB256 subarray.  A PSF in the full frame's pixels (J. Anderson's STDPSFs,
  say) is placed on the image by subtracting it from its nodes' positions;
- `reference_set`: the set's name; `pixel_area_map`: the map's registry name; and `zeropoint_source`: where a Vega
  zeropoint's offset came from (`nothing` for AB and ST).

An exposure whose header reports a problem with it, an `EXPFLAG` other than `NORMAL` (an interrupted exposure, or one
whose guiding is not known) or a `QUALITY` flag (`GSFAIL`, a guide-star acquisition that failed, say), is read with a
warning quoting the header's comments (`QUALCOM1` to `QUALCOM3`): its stars may be trailed, so that no PSF fits them.

These fluxes are those of the PSF the image is fitted with: its normalization decides what they hold.
[`calibrate_psf`](@ref) normalizes a PSF so that they are total fluxes.  A file whose `SCI` is not in `ELECTRONS/S`, or without
`PHOTFNU` (or `PHOTFLAM`, for ST), is an error.
"""
function load_image(path::AbstractString; dq_flags = DEFAULT_DQ_FLAGS, mag_system::Symbol = :ab, reference_set::Union{Nothing, AbstractString} = nothing,
                    offline::Bool = _offline())
    mag_system in (:ab, :vega, :st) || throw(ArgumentError("mag_system must be :ab, :vega or :st, got :$mag_system"))
    bad = setdiff(Symbol.(collect(dq_flags)), keys(DQ_FLAGS))
    isempty(bad) || throw(ArgumentError("unknown WFC3/IR DQ flag$(length(bad) > 1 ? "s" : "") $(join(bad, ", ")); valid: $(join(sort!(collect(keys(DQ_FLAGS))), ", "))"))
    mask = reduce(|, (DQ_FLAGS[Symbol(k)] for k in dq_flags); init = zero(UInt16))
    set_name, set = ReferenceData.reference_set(:wfc3ir, reference_set)
    FITSIO.FITS(path) do f
        md = GenericFITS._metadata(f, GenericFITS._science_hdu(f, "SCI", path), path; TIME_KEYS..., strict = true)
        md.band === nothing && throw(ArgumentError("$path has no band: its header has no FILTER"))
        md.to_sky === nothing && throw(ArgumentError("$path has no WCS in its SCI extension"))
        hdr = md.meta
        _warn_quality(hdr, path)
        unit = strip(string(get(hdr, "BUNIT", "")))
        uppercase(unit) == "ELECTRONS/S" || throw(ArgumentError("$path: its SCI is in $(repr(unit)), not ELECTRONS/S; is it a calwf3 _flt file?"))
        photfnu = GenericFITS._number(hdr, "PHOTFNU", path; what = "photometric calibration (PHOTFNU)")
        plane(name) = permutedims(GenericFITS._read_image(GenericFITS._science_hdu(f, name, path)))
        data = Matrix{Float32}(plane("SCI"))
        err = Matrix{Float32}(plane("ERR"))
        pam_name = set.entries.pixel_area_map
        pam_path = ReferenceData.reference_file(pam_name; loader = :wfc3ir, offline)
        pam = FITSIO.FITS(g -> permutedims(GenericFITS._read_image(GenericFITS._science_hdu(g, nothing, pam_path))), pam_path)
        get(hdr, "SUBARRAY", false) === true || size(pam) == size(data) ||
            throw(DimensionMismatch("$path's SCI is $(size(data, 1)) x $(size(data, 2)), and the pixel area map $pam_name is $(size(pam, 1)) x $(size(pam, 2))"))
        offset = _detector_offset(hdr, path)
        rows, cols = offset[1] .+ (1:size(data, 1)), offset[2] .+ (1:size(data, 2))
        (last(rows) <= size(pam, 1) && last(cols) <= size(pam, 2)) ||
            throw(DimensionMismatch("$path's SCI is $(size(data, 1)) x $(size(data, 2)) at $offset (y, x) in the full frame, beyond the pixel area map $pam_name, $(size(pam, 1)) x $(size(pam, 2))"))
        pam = pam[rows, cols]
        data .*= pam
        err .*= pam
        dq = BitMatrix([((round(Int, d) % UInt16) & mask) != 0 for d in plane("DQ")])     # an int16 DQ's 32768 is negative
        weight = 1 ./ err .^ 2
        usable(q, d, e, w) = !q && isfinite(d) && isfinite(e) && e > 0 && isfinite(w) && w > 0
        out = .!usable.(dq, data, err, weight)
        weight[out] .= 0
        data[out] .= 0                  # an unusable pixel carries no information, and its value stays finite
        source = nothing
        zeropoint = if mag_system === :ab
            31.4                        # 2.5 log10 of 3631 Jy in nJy
        elseif mag_system === :st
            photflam = GenericFITS._number(hdr, "PHOTFLAM", path; what = "photometric calibration (PHOTFLAM)")
            1.4 - 2.5 * log10(photflam / photfnu)
        else
            z = ReferenceData.REGISTRY[set.entries.zeropoints]
            row = get(z.rows, md.band, nothing)
            row === nothing && throw(ArgumentError("$path: the zeropoints of the reference set $set_name ($(set.entries.zeropoints)) have no band $(md.band), so mag_system = :vega is unavailable"))
            source = "ABMAG - VEGAMAG of $(set.entries.zeropoints) (reference set $set_name)"
            31.4 - (row[findfirst(==("ABMAG"), z.columns)] - row[findfirst(==("VEGAMAG"), z.columns)])
        end
        msys = mag_system === :ab ? "AB" : mag_system === :st ? "ST" : "Vega"
        return merge(md, (; data, err, dq, weight, flux_unit = "nJy", mag_system = msys, zeropoint, flux_scale = 1 / (photfnu * 1e9),
                          jy_per_unit = photfnu, reference_set = set_name, pixel_area_map = pam_name, zeropoint_source = source,
                          detector_offset = offset))
    end
end

# The full frame's pixels (y, x) before a subarray's first, from the SCI header's LTV2 and LTV1 (calwf3 writes the
# offset from the full frame's first pixel, 0 for a full-frame exposure); a binned or fractional offset is an error.
function _detector_offset(hdr, path)
    ltv(k) = Float64(get(hdr, k, 0.0))
    all(k -> Float64(get(hdr, k, 1.0)) == 1, ("LTM1_1", "LTM2_2")) || throw(ArgumentError("$path: LTM1_1 and LTM2_2 are not 1, a binned image, which the WFC3/IR loader does not read"))
    y, x = -ltv("LTV2"), -ltv("LTV1")
    (isinteger(y) && isinteger(x) && y >= 0 && x >= 0) || throw(ArgumentError("$path: LTV1 = $(-x), LTV2 = $(-y) do not place it on the full frame's pixels"))
    return (Int(y), Int(x))
end

# A warning when the header reports a problem with the exposure: an EXPFLAG other than NORMAL, or a QUALITY flag, with
# the pipeline's comments on it (QUALCOM1 to QUALCOM3).
function _warn_quality(hdr, path)
    card(k) = strip(string(get(hdr, k, "")))
    expflag, quality = card("EXPFLAG"), card("QUALITY")
    (expflag in ("", "NORMAL") && isempty(quality)) && return nothing
    notes = filter(!isempty, [card("QUALCOM$i") for i in 1:3])
    @warn "$path: the header reports a problem with the exposure (EXPFLAG = $(repr(expflag))$(isempty(quality) ? "" : ", QUALITY = $(repr(quality))"))" *
          (isempty(notes) ? "" : ": " * join(notes, " ")) * "; its stars may be trailed, and its PSF fit poor"
    return nothing
end

# The filters' short-wavelength edges (µm): where each SVO throughput curve (HST/WFC3_IR.<filter>, through
# PhotometricFilters.jl 1.0.3) first reaches 1% of its peak
const BLUE_EDGE = Dict("F098M" => 0.8890, "F105W" => 0.8947, "F110W" => 0.8832, "F125W" => 1.0845, "F126N" => 1.2482, "F127M" => 1.2267,
                       "F128N" => 1.2729, "F130N" => 1.2905, "F132N" => 1.3084, "F139M" => 1.3401, "F140W" => 1.1854, "F153M" => 1.4869,
                       "F160W" => 1.3854, "F164N" => 1.6309, "F167N" => 1.6533)
const APERTURE_DIAMETER = 2.4           # m, HST's primary
const PIXEL_SCALE = 0.1354              # arcsec, the larger pixel axis (x; y is 0.1209), from the FLT files' WCS

"""
    band_limit(filter; pixel_scale = 0.1354) -> Float64

The optical cutoff of a WFC3/IR filter in cycles per native pixel, `D θ / λ`: HST's aperture `D = 2.4` m, the pixel
scale `θ` in radians (`pixel_scale` in arcsec; the larger axis of the pixel, so that no real frequency is cut), and
the filter's short-wavelength edge `λ`, where its throughput first reaches 1% of its peak.  For F160W, 1.14.  As
`Roman.band_limit`, the `band_limit` of the PSF refinement's band prior and of `bootstrap_psf`.
"""
function band_limit(filter; pixel_scale::Real = PIXEL_SCALE)
    λ = get(BLUE_EDGE, uppercase(String(filter)), nothing)
    λ === nothing && throw(ArgumentError("WFC3IR.band_limit knows the filters $(join(sort!(collect(keys(BLUE_EDGE))), ", ")), not $(repr(filter))"))
    return APERTURE_DIAMETER * deg2rad(pixel_scale / 3600) / (λ * 1e-6)
end

"""
    default_psf(band; reference_set = nothing, offline = CrowdPhot._offline()) -> (; path, name)

The path of the reference set's PSF for `band` (J. Anderson's STDPSF), downloaded if it is not cached
([`ReferenceData.reference_file`](@ref CrowdPhot.ReferenceData.reference_file)), and its registry entry's name; a band
without one is an error.
"""
function default_psf(band::AbstractString; reference_set::Union{Nothing, AbstractString} = nothing, offline::Bool = _offline())
    set_name, set = ReferenceData.reference_set(:wfc3ir, reference_set)
    name = get(set.entries.psf, band, nothing)
    name === nothing && throw(ArgumentError("the reference set $set_name has no PSF for the band $band (it has $(join(sort!(collect(keys(set.entries.psf))), ", "))); give one with [photometry.image.psf].file"))
    return (; path = ReferenceData.reference_file(name; loader = :wfc3ir, offline), name)
end

"""
    encircled_energy(path, band, radius) -> Float64

The fraction of a star's light within `radius` (arcsec) in `band`, from STScI's WFC3/IR encircled-energy table at
`path` (`ir_ee_corrections.txt`, whose 6" aperture holds all of it), interpolated linearly in radius.  A radius
outside the table's, or a band it lacks, is an error.
"""
function encircled_energy(path::AbstractString, band::AbstractString, radius::Real)
    lines = filter(!isempty, strip.(readlines(path)))
    head = split(first(lines), '\t')
    radii = [parse(Float64, replace(h, "APER#" => "")) for h in head[3:end]]
    i = findfirst(l -> first(split(l, '\t')) == band, lines)
    i === nothing && throw(ArgumentError("$path has no band $band"))
    ee = parse.(Float64, split(lines[i], '\t')[3:end])
    first(radii) <= radius <= last(radii) || throw(ArgumentError("$path covers radii $(first(radii)) to $(last(radii)) arcsec, not $radius"))
    k = clamp(searchsortedlast(radii, radius), 1, length(radii) - 1)
    t = (radius - radii[k]) / (radii[k + 1] - radii[k])
    return (1 - t) * ee[k] + t * ee[k + 1]
end

# The radius (native px) within which a PSF is normalized for total fluxes: J. Anderson's WFC3/IR STDPSFs sum to 1
# within it, node by node, and on dithered exposures the fluxes so normalized do not depend on where a star falls
# (experiments: wfc3ir_photometric_checks, checks 3 and 4), where those normalized within the fit stamp's 3.95 px did
const NORM_RADIUS = 5.5
# arcsec per pixel: the geometric mean of the two axes (0.13541" x 0.12095", the FLTs' WCS at the detector's center)
const MEAN_PIXEL_SCALE = 0.12797

# A node's light within `r` native px of its center, in units of the star's flux (oversampling is (x, y), origin the
# center's sample).
_within(n, r) = sum(n.data[i, j] for i in axes(n.data, 1), j in axes(n.data, 2)
                    if hypot((i - n.origin.y) / n.oversampling[2], (j - n.origin.x) / n.oversampling[1]) <= r; init = 0.0) / prod(n.oversampling)

"""
    calibrate_psf(psf, img; radius = 5.5, reference_set = img.reference_set, offline = CrowdPhot._offline())
        -> (; psf, calibration)

`psf` (an `ImagePSF`, or a `GriddedPSFModel` of them) normalized so that a flux fitted with it on the image `img` (as
[`load_image`](@ref) returns it; its `band` is used) is the star's total flux: each node scaled so that its light
within `radius` native px of its center is STScI's encircled energy there for the band (the reference set's table,
[`encircled_energy`](@ref), at `radius` times the pixels' mean scale, 0.12797").  Only the PSF's shape within the
radius matters, so its outer wings (J. Anderson's STDPSFs hold about 4% less light beyond 5.5 px than STScI's table)
do not reach the totals.  The default radius is the one J. Anderson's STDPSFs are normalized within: each of their
nodes sums to 1 there, so only the encircled energy changes them.

`calibration` records what was done: `radius`, `encircled_energy`, `table` (the table's registry name), and
`node_scale`, each node's factor, which `PSF.scale_nodes(psf, inv.(node_scale))` undoes.  A PSF whose stamp does not
reach `radius` from its center (a bootstrap's of too small a `size`) is an error.
"""
function calibrate_psf(psf, img; radius::Real = NORM_RADIUS, reference_set::Union{Nothing, AbstractString} = img.reference_set,
                       offline::Bool = _offline())
    nodes = psf isa PSF.GriddedPSFModel ? psf.psfs : [psf]
    reach = Joint._psf_reach(psf)          # from each node's origin to its stamp's nearest edge, as the fitter measures it
    reach >= radius || throw(ArgumentError("the PSF's stamp reaches $(round(reach; digits = 2)) px from its center, less than the $radius px " *
                                           "WFC3/IR's PSFs are calibrated within; a bootstrap's needs a larger size"))
    sums = [_within(n, radius) for n in nodes]
    all(s -> isfinite(s) && s > 0, sums) || throw(ArgumentError("the PSF's light within $radius px of its center is not positive at every node"))
    _, set = ReferenceData.reference_set(:wfc3ir, reference_set)
    table = set.entries.encircled_energy
    ee = encircled_energy(ReferenceData.reference_file(table; loader = :wfc3ir, offline), img.band, radius * MEAN_PIXEL_SCALE)
    node_scale = ee ./ sums
    return (; psf = PSF.scale_nodes(psf, node_scale), calibration = (; radius = Float64(radius), encircled_energy = ee, table, node_scale))
end

@static if VERSION >= v"1.11.0-DEV.469"
    eval(Expr(:public, :recognizes, :load_metadata, :load_image, :band_limit, :default_psf, :encircled_energy, :calibrate_psf,
              :DQ_FLAGS, :DEFAULT_DQ_FLAGS))
end

end # module WFC3IR
