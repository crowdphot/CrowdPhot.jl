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
