# An image's footprint: its size and its map from pixels to the sky, without its pixels.  The loaders read one
# (`Roman.load_footprint`, `load_fits_footprint`); its outline on the sky is a polygon.

"""
    footprint_polygon(fp; n = 9) -> SkyPolygon

The outline on the sky of the image whose footprint is `fp`, `(; ny, nx, to_sky)` with `to_sky(y, x) -> (ra, dec)`
(1-based pixels, degrees): `n` points along each edge of the image's pixels (from 0.5 to `ny + 0.5` and `nx + 0.5`),
through `to_sky`.  The edges between the points are taken as great-circle arcs.
"""
function footprint_polygon(fp; n::Integer = 9)
    n >= 2 || throw(ArgumentError("n must be at least 2 (the corners)"))
    ys, xs = range(0.5, fp.ny + 0.5; length = n), range(0.5, fp.nx + 0.5; length = n)
    # around the boundary, each corner once
    pts = [[(y, xs[1]) for y in ys[1:(end - 1)]]; [(ys[end], x) for x in xs[1:(end - 1)]];
           [(y, xs[end]) for y in reverse(ys)[1:(end - 1)]]; [(ys[1], x) for x in reverse(xs)[1:(end - 1)]]]
    sky = [fp.to_sky(y, x) for (y, x) in pts]
    all(s -> all(isfinite, s), sky) || throw(ArgumentError("the image's WCS gives no sky position at a point of its edge"))
    return SkyPolygon(first.(sky), last.(sky))
end

# Whether a GWCS celestial frame is ICRS, or FK5 at equinox J2000 (as GWCS gives a FITS header's, its defaults and
# legacy keywords resolved): an astropy frame, tagged, with its equinox in Julian years.
function _icrs_like(ref)
    ref === :ICRS && return true
    hasproperty(ref, :tag) && hasproperty(ref, :value) || return false
    occursin(r"/frames/fk5-", string(ref.tag)) || return false
    eq = get(get(ref.value, "frame_attributes", Dict()), "equinox", nothing)
    eq === nothing && return false
    eqv = hasproperty(eq, :value) ? eq.value : eq
    return get(eqv, "format", "") == "jyear" && get(eqv, "value", nothing) == 2000
end

"""
    sky_map(wcs, what) -> to_sky

The map `to_sky(y, x) -> (ra, dec)` (1-based pixels, degrees) of a celestial GWCS, used past its bounding box.  The
WCS's world axes must be right ascension and declination, in either order, in ICRS, or in FK5 at equinox J2000
(which differs from ICRS by tens of milliarcseconds): any other frame, Galactic coordinates or FK4 say, is an error
naming `what`, rather than an area elsewhere on the sky.
"""
function sky_map(wcs, what::AbstractString)
    types = GWCS.world_axis_physical_types(wcs)
    i, j = findfirst(==("pos.eq.ra"), types), findfirst(==("pos.eq.dec"), types)
    (length(types) == 2 && i !== nothing && j !== nothing) ||
        throw(ArgumentError("$what: the WCS's world axes are $(join(types, ", ")), not right ascension and declination"))
    _icrs_like(GWCS.output_frame(wcs).reference_frame) ||
        throw(ArgumentError("$what: the WCS's celestial frame is neither ICRS nor FK5 at equinox J2000"))
    return function to_sky(y, x)
        w = GWCS.pixel_to_world(wcs, x - 1, y - 1; with_bounding_box = false)
        return (w[i], w[j])
    end
end

"""
    load_fits_footprint(path; science = nothing) -> (; ny, nx, to_sky)

The footprint of a FITS image: the size of its science HDU and the map of that HDU's FITS WCS, `to_sky(y, x) ->
(ra, dec)` (1-based pixels, degrees), without reading its pixels.  `science` is the HDU (a 1-based number or an
`EXTNAME`); by default, the first HDU holding a 2-dimensional image.
"""
function load_fits_footprint(path::AbstractString; science::Union{Nothing, Integer, AbstractString} = nothing)
    FITSIO.FITS(path) do f
        hdu = if science === nothing
            i = findfirst(k -> _is_image(f[k]), 1:length(f))
            i === nothing && throw(ArgumentError("$path has no HDU holding a 2-dimensional image"))
            f[i]
        elseif science isa Integer
            1 <= science <= length(f) || throw(ArgumentError("$path has HDUs 1 to $(length(f)), not $science"))
            f[science]
        else
            haskey(f, science) || throw(ArgumentError("$path has no HDU named $(repr(science))"))
            f[science]
        end
        _is_image(hdu) || throw(ArgumentError("$path: HDU $(repr(something(science, 1))) holds no 2-dimensional image"))
        nx, ny = size(hdu)                  # FITS axis 1 is the column
        return (; ny, nx, to_sky = sky_map(GWCS.parse_fits_wcs(hdu), path))
    end
end

_is_image(h) = h isa FITSIO.ImageHDU && ndims(h) == 2 && all(>(0), size(h))
