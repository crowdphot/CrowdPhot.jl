# An image's footprint: its size and its map from pixels to the sky, without its pixels.  The loaders read one
# (`Roman.load_metadata`, `GenericFITS.load_metadata`); its outline on the sky is a polygon.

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

"""
    sky_map(wcs, what) -> to_sky

The map `to_sky(y, x) -> (ra, dec)` (1-based pixels, degrees) of a GWCS with celestial axes, in ICRS, the system
CrowdPhot uses internally: a WCS in any other celestial system GWCS can convert to ICRS
([its celestial systems](https://juliaastro.org/GWCS.jl/stable/pipelines/#Celestial-systems)) is converted, and an
ICRS one is used as it is.  The map is used past the WCS's bounding box.  A WCS without celestial axes, with world
axes other than the two celestial ones, or in a system GWCS cannot convert, is an error naming `what`.
"""
function sky_map(wcs, what::AbstractString)
    # GWCS's errors (the frame's, the conversion's) and ours named alike, with `what`
    icrs, (i, j), (si, sj) = try
        _icrs_wcs(wcs)
    catch err
        err isa ArgumentError || rethrow()
        throw(ArgumentError("$what: $(err.msg)"))
    end
    return function to_sky(y, x)
        w = GWCS.pixel_to_world(icrs, x - 1, y - 1; with_bounding_box = false)
        return (si * w[i], sj * w[j])
    end
end

# Degrees per unit of the angle units a GWCS celestial axis may have.  shortcut: GWCS keeps its own table private; drop
# this once `with_celestial_system` takes a `unit` (JuliaAstro/GWCS.jl#14).
const _DEGREES = Dict("deg" => 1.0, "rad" => rad2deg(1.0), "arcmin" => 1 / 60, "arcsec" => 1 / 3600, "mas" => 1 / 3.6e6, "hourangle" => 15.0)

# The WCS in ICRS (an ICRS one as it is), the world indices of its longitude and latitude, and their degrees per unit:
# a converted WCS keeps its axes' units.
function _icrs_wcs(wcs)
    frame = GWCS.celestial_frame(wcs)
    frame === nothing && throw(ArgumentError("the WCS has no celestial axes"))
    n = GWCS.world_n_dim(wcs)
    n == 2 || throw(ArgumentError("the WCS has $n world axes; an image's has the two celestial ones"))
    icrs = GWCS.celestial_system(frame).system === :icrs ? wcs : GWCS.with_celestial_system(wcs, :icrs)
    f = GWCS.celestial_frame(icrs)
    scale = map(u -> get(_DEGREES, u, nothing), f.unit)
    any(isnothing, scale) && throw(ArgumentError("the WCS's celestial axes are in $(join(f.unit, " and ")), not in angle units"))
    return icrs, f.axes_order, scale
end

"""
    sky_errors(to_sky, y, x, σy, σx, cyx; h = 0.5) -> (ra_err, dec_err, radec_cov)

A position's covariance `[σy² cyx; cyx σx²]`, in the pixels `to_sky` takes, carried to the sky through the map
`to_sky(y, x) -> (ra, dec)` (degrees): `(ra_err, dec_err, radec_cov)` in degrees and degrees², with `ra_err` the
error of α times cos δ, as Gaia's `ra_error`.  The map's Jacobian is taken by central differences of `h` pixels, so
any smooth map serves: a WCS, or one composed with a correction or a frame.  Their error is about (h / L)² relative,
with L the scale over which the map's derivative changes, and rounding adds about 1e-9 for a 0.1″ pixel.  NaN in,
NaN out.  Within about `h` pixels of a celestial pole, where α is undefined, the result is not meaningful.
"""
function sky_errors(to_sky::F, y, x, σy, σx, cyx; h::Real = 0.5) where {F}   # F: the keyword wrapper only passes to_sky on, so Julia would not specialize on it
    (a1, d1), (a0, d0) = to_sky(y + h, x), to_sky(y - h, x)
    (a3, d3), (a2, d2) = to_sky(y, x + h), to_sky(y, x - h)
    c = cosd((d0 + d1) / 2)
    dα(a, b) = rem(a - b, 360, RoundNearest)          # across RA = 0
    J = SMatrix{2, 2}(c * dα(a1, a0), d1 - d0, c * dα(a3, a2), d3 - d2) / 2h
    C = J * SMatrix{2, 2}(σy^2, cyx, cyx, σx^2) * J'
    return sqrt(C[1, 1]), sqrt(C[2, 2]), C[1, 2]
end
