"""
    jansky_per_flux_unit(meta) -> Float64

The factor converting a flux fitted on a Roman WFI Level 2 exposure into janskys,
read from that exposure's own `meta.photometry` block.  An L2 file's data are
in DN/s, or in MJy/sr once romancal's flux step has converted them (by
`conversion_megajanskys`), which the file records as `meta.cal_step.flux =
"COMPLETE"`:

    conversion_megajanskys * 1e6 * pixel_area     # data in DN/s
    1e6 * pixel_area                              # data in MJy/sr (flux step COMPLETE)

`conversion_megajanskys` is in MJy/sr per DN/s and `pixel_area` is in
steradians, so the product converts a flux in L2 data units to Jy.  A `meta`
without `cal_step.flux` is taken to be in DN/s.  Pair it with
[`CrowdPhot.abmag`](@ref) to get AB magnitudes.

!!! warning
    This assumes the pixel area map has already been multiplied into the image, as
    [`load_image`](@ref) does by default.  Roman L2 data are in surface brightness units,
    so a flux fitted to an uncorrected frame is not on the scale this factor assumes,
    and the magnitudes will be wrong by a position-dependent amount.  The map must be
    relative to `meta.photometry.pixel_area`.  A CRDS map as [`load_area`](@ref) reads it
    is relative to its own nominal area (`meta.photometry.pixelarea_steradians` of the
    map file), so multiplying it in by hand needs it rescaled by the ratio of the
    two; `load_image` does that.

# Examples
```jldoctest
julia> using CrowdPhot: Roman

julia> meta = Dict("photometry" => Dict("conversion_megajanskys" => 2.0,
                                        "pixel_area" => 5.0e-13));

julia> Roman.jansky_per_flux_unit(meta)
1.0e-6
```
"""
function jansky_per_flux_unit(meta)
    haskey(meta, "photometry") || throw(ArgumentError(
        "`meta` has no \"photometry\" key; is this the `meta` from a Roman L2 file?"))
    p = meta["photometry"]
    in_mjy_per_sr = _flux_step_complete(meta)
    for k in (in_mjy_per_sr ? ("pixel_area",) : ("conversion_megajanskys", "pixel_area"))
        # The Roman schema types both of these as `anyOf: [number, null]`, so a
        # present-but-null value is a valid file, not a malformed one; it means
        # the exposure was never photometrically calibrated.
        (haskey(p, k) && p[k] !== nothing) || throw(ArgumentError(
            "`meta[\"photometry\"][\"$k\"]` is missing or null; this exposure " *
            "carries no photometric calibration, so fluxes cannot be converted"))
    end
    conversion = in_mjy_per_sr ? 1.0 : Float64(p["conversion_megajanskys"])     # MJy/sr per data unit
    return conversion * 1.0e6 * Float64(p["pixel_area"])
end

# Whether romancal's flux step converted the data to MJy/sr (romancal/flux/flux_step.py multiplies `data` and `err` by
# `conversion_megajanskys`, the variances by its square, and marks `meta.cal_step.flux` "COMPLETE").
function _flux_step_complete(meta)
    c = get(meta, "cal_step", nothing)
    return c isa AbstractDict && haskey(c, "flux") && String(string(c["flux"])) == "COMPLETE"
end

"""
    abvega_offset(path, filter) -> Float64

The AB-Vega magnitude offset of Roman's WFI `filter` (`"F158"`) from the CRDS `abvegaoffset` reference file at `path`:
the AB magnitude of Vega in the band, so that a Vega magnitude is the AB magnitude less it, `m_Vega = m_AB - offset`.
The offsets are the observatory's (each file's `meta.description` says how they were made: by STScI with synphot, from
the WFI effective areas and its default Vega spectrum); CrowdPhot uses no Vega spectrum of its own.  A filter the file
has no offset for (the grism, the prism, the dark) is an error.
"""
function abvega_offset(path::AbstractString, filter)
    afr = _roman_tree(_load_asdf(path), path)
    haskey(afr, "data") || throw(ArgumentError("$path has no roman.data: not an abvegaoffset reference file"))
    entry = get(afr["data"], String(filter), nothing)
    v = entry isa AbstractDict ? get(entry, "abvega_offset", nothing) : nothing
    v isa Real || throw(ArgumentError("$path gives no AB-Vega offset for $(repr(String(filter)))"))
    return Float64(v)
end

"""
    encircled_energy(path, filter, radius) -> Float64

The fraction of a star's light within `radius` (arcsec) in Roman's WFI `filter` (`"F158"`), from the CRDS `apcorr`
reference file at `path` (its `ee_radii` and `ee_fractions`), interpolated linearly in radius.  The files do not
attach units to the radii: their descriptions give them in arcseconds since `apcorr_0019` (as romancal takes them), and
in pixels in older files (`apcorr_0011`).  So a curve putting less than 0.75 of the light within 1" (every Roman filter's
PSF puts 0.87 or more there; a pixel-unit file read as arcseconds, 0.6 or less) is an error, as is a radius outside the
file's, a filter without a curve (the grism, the prism, the dark), or a curve that falls with radius.
"""
function encircled_energy(path::AbstractString, filter, radius::Real)
    afr = _roman_tree(_load_asdf(path), path)
    haskey(afr, "data") || throw(ArgumentError("$path has no roman.data: not an apcorr reference file"))
    entry = get(afr["data"], String(filter), nothing)
    (entry isa AbstractDict && get(entry, "ee_radii", nothing) !== nothing && get(entry, "ee_fractions", nothing) !== nothing) ||
        throw(ArgumentError("$path gives no encircled energy for $(repr(String(filter)))"))
    arr(v) = v isa AbstractArray ? v : v[]         # an ASDF ndarray materialized; a plain list as it is
    radii, ee = Float64.(vec(arr(entry["ee_radii"]))), Float64.(vec(arr(entry["ee_fractions"])))
    (length(radii) == length(ee) >= 2 && issorted(radii)) || throw(ArgumentError("$path: the encircled energy of $filter is not a curve in radius"))
    all(>=(-1e-4), diff(ee)) || throw(ArgumentError("$path: the encircled energy of $filter falls with radius, not an encircled-energy curve"))
    interp(r) = (k = clamp(searchsortedlast(radii, r), 1, length(radii) - 1); t = (r - radii[k]) / (radii[k + 1] - radii[k]); (1 - t) * ee[k] + t * ee[k + 1])
    first(radii) <= 1 <= last(radii) && (e1 = interp(1.0)) < 0.75 &&
        throw(ArgumentError("$path: the encircled energy of $filter is $(round(e1; digits = 3)) within 1\" read in arcseconds, far below any Roman PSF's " *
                            "(0.87 or more): its radii are not in arcseconds (older apcorr files give them in pixels); use a newer CRDS context"))
    first(radii) <= radius <= last(radii) || throw(ArgumentError("$path covers radii $(first(radii)) to $(last(radii)) arcsec, not $radius"))
    return interp(radius)
end

# The radius (arcsec, on the sky) within which a PSF is calibrated for total fluxes: 12 px at the WFI's nominal scale
# (PIXEL_SCALE, the one Roman's reference files quote), the radius Roman's empirical CRDS ePSFs are normalized within
# (unit flux within 12 px)
const NORM_RADIUS = 12 * PIXEL_SCALE

"""
    calibrate_psf(psf, img; radius = 1.32, apcorr = img.apcorr) -> (; psf, calibration)

`psf` (an `ImagePSF`, or a `GriddedPSFModel` of them) normalized so that a flux fitted with it on the image `img` (as
[`load_image`](@ref) returns it; its `band`, size and `to_sky` are used) is the star's total flux: each node scaled so
that its light within `radius` arcsec of its center on the sky is the encircled energy there for the band, from the
CRDS `apcorr` reference file (`apcorr`, by default the one `img` was loaded with; [`encircled_energy`](@ref)).  The
encircled energies are for circles on the sky, so each node is measured in its own pixel scales, from `img.to_sky` at
the node's position.  The default radius is 12 px at the nominal 0.11" scale, the radius Roman's empirical CRDS ePSFs
are normalized within, so that near the detector's center only the encircled energy changes them; the STPSF-made
ones, normalized to the total flux, change by under 1%.

`calibration` records what was done: `radius` (arcsec), `encircled_energy`, `table` (the apcorr file's name), and
`node_scale`, each node's factor, which `PSF.scale_nodes(psf, inv.(node_scale))` undoes.  A PSF whose stamp does not
reach the circle (a bootstrap's of too small a `size`), or an `img` loaded without `apcorr`, is an error.
"""
function calibrate_psf(psf, img; radius::Real = NORM_RADIUS, apcorr = get(img, :apcorr, nothing))
    apcorr === nothing && throw(ArgumentError("calibrating a Roman PSF for total fluxes needs the CRDS apcorr reference file: load_image's `apcorr`"))
    ee = encircled_energy(apcorr, img.band, radius)
    c = _calibrate_nodes(psf, img, radius, ee; instrument = "Roman's WFI")
    return (; psf = c.psf, calibration = (; radius = Float64(radius), encircled_energy = ee, table = basename(apcorr), c.node_scale))
end
