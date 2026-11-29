# An image's astrometric correction: a polynomial added to its pixel coordinates before its file WCS is applied
# (docs/src/cli/photometry_image.md, "astrometry.toml"), and its file.

const ASTROMETRY_FORMAT_VERSION = 1

"The terms ``(i, j)`` of a polynomial of order `k`, by total power and then by falling ``i``: `(0, 0), (1, 0), (0, 1), (2, 0), ...`."
poly_terms(k::Integer) = [(i, n - i) for n in 0:k for i in n:-1:0]
nterms(k::Integer) = (k + 1) * (k + 2) ÷ 2

"""
    AstrometricMap

An image's astrometric correction, as its `astrometry.toml` holds it: the sky position at the image's pixel
``(x, y)`` is the file's WCS at ``(x + \\delta x, y + \\delta y)``, with
```math
\\delta x = \\sum_{(i, j)} c^x_{ij} \\left(\\frac{y - y_0}{h}\\right)^i \\left(\\frac{x - x_0}{h}\\right)^j
```
and ``\\delta y`` likewise, in pixels.  Fields: `image` (its name), `pixel_origin` (the origin of `x0`, `y0` and of the
positions the map takes), `wcs_hash` (the content hash of the WCS it corrects, or `nothing`), `order`, `x0`, `y0`, `h`,
`terms` (``(i, j)``, [`poly_terms`](@ref)), `cx`, `cy`, and `covariance`, the coefficients' covariance in the order
`cx` then `cy`.

`m(x, y)` gives the offsets `(dx, dy)` at a pixel; [`offset_covariance`](@ref) their covariance, [`corrected_to_sky`](@ref)
the image's corrected map to the sky, and [`write_astrometry`](@ref) and [`read_astrometry`](@ref) the file.
"""
struct AstrometricMap
    image::String
    pixel_origin::Int
    wcs_hash::Union{Nothing, String}
    order::Int
    x0::Float64
    y0::Float64
    h::Float64
    terms::Vector{NTuple{2, Int}}
    cx::Vector{Float64}
    cy::Vector{Float64}
    covariance::Matrix{Float64}
    function AstrometricMap(image, pixel_origin, wcs_hash, order, x0, y0, h, terms, cx, cy, covariance)
        p = nterms(order)
        collect(terms) == poly_terms(order) || throw(ArgumentError("the terms of an order-$order map are $(poly_terms(order)), not $(collect(terms))"))
        length(cx) == length(cy) == p || throw(ArgumentError("an order-$order map has $p coefficients per axis, not $(length(cx)) and $(length(cy))"))
        size(covariance) == (2p, 2p) || throw(ArgumentError("the covariance of an order-$order map is $(2p) x $(2p), not $(join(size(covariance), " x "))"))
        h > 0 || throw(ArgumentError("the scale h must be positive, not $h"))
        return new(image, pixel_origin, wcs_hash, order, x0, y0, h, terms, cx, cy, covariance)
    end
end

# The center and scale of an `ny x nx` image's map: its center in `pixel_origin`, and half its larger side.
map_frame(ny, nx, pixel_origin) = (; x0 = pixel_origin + (nx - 1) / 2, y0 = pixel_origin + (ny - 1) / 2, h = max(nx, ny) / 2)

# The basis at the normalized position (qy, qx), in the order of `poly_terms(k)`.
function basis!(b, k, qy, qx)
    t = 0
    for n in 0:k, i in n:-1:0
        b[t += 1] = qy^i * qx^(n - i)
    end
    return b
end
function (m::AstrometricMap)(x::Real, y::Real)
    b = basis!(Vector{Float64}(undef, length(m.cx)), m.order, (y - m.y0) / m.h, (x - m.x0) / m.h)
    return (dot(m.cx, b), dot(m.cy, b))
end

"""
    offset_covariance(m::AstrometricMap, x, y) -> SMatrix{2, 2}

The covariance of the offsets `(dx, dy)` at the pixel `(x, y)` (px²), from the coefficients' covariance: the map's
own error there, which is not in the catalogs' measurement errors.
"""
function offset_covariance(m::AstrometricMap, x::Real, y::Real)
    p = length(m.cx)
    b = basis!(Vector{Float64}(undef, p), m.order, (y - m.y0) / m.h, (x - m.x0) / m.h)
    C = m.covariance; X = 1:p; Y = (p + 1):(2p)
    cxy = dot(b, view(C, X, Y), b)
    return SMatrix{2, 2, Float64, 4}(dot(b, view(C, X, X), b), cxy, cxy, dot(b, view(C, Y, Y), b))
end

"""
    map_error(m::AstrometricMap, ny, nx; n = 17) -> (x, y)

The map's error over the `ny x nx` image: the rms over an `n x n` grid spanning it of the offsets' standard
deviations, in x and in y (px).
"""
function map_error(m::AstrometricMap, ny::Integer, nx::Integer; n::Integer = 17)
    o = m.pixel_origin
    v = [offset_covariance(m, x, y) for y in range(o, o + ny - 1; length = n) for x in range(o, o + nx - 1; length = n)]
    return (x = sqrt(sum(c -> c[1, 1], v) / length(v)), y = sqrt(sum(c -> c[2, 2], v) / length(v)))
end

"""
    corrected_to_sky(m::AstrometricMap, to_sky; wcs_hash = nothing) -> to_sky′

The image's map to the sky with the correction applied: `to_sky′(y, x) = to_sky(y + δy, x + δx)`, with `to_sky` the
file's map `(y, x) -> (ra, dec)` on 1-based pixels (a loader's `to_sky`) and the offsets evaluated at the same pixel in
`m`'s `pixel_origin`.  It is what the joint fit and the catalogs take in place of the file's map: its Jacobian, which
they take by differences, includes the correction's.  With `wcs_hash`, the hash of the WCS `to_sky` comes from, a
map made for another WCS is an error naming the image.
"""
function corrected_to_sky(m::AstrometricMap, to_sky; wcs_hash::Union{Nothing, AbstractString} = nothing)
    wcs_hash === nothing || m.wcs_hash === nothing || wcs_hash == m.wcs_hash ||
        throw(ArgumentError("image $(m.image): its astrometric correction is for the WCS $(m.wcs_hash), not this image's $(wcs_hash) (the file has been reprocessed since it was fitted)"))
    s = m.pixel_origin - 1
    return function (y, x)
        dx, dy = m(x + s, y + s)
        return to_sky(y + dy, x + dx)
    end
end

"""
    write_astrometry(path, m::AstrometricMap)

Write `m` as `astrometry.toml` (docs/src/cli/photometry_image.md): the map and nothing else, in a fixed key order, so
the file's content hash changes only when the map does.  A map without a `wcs_hash` is written without that key.
"""
function write_astrometry(path::AbstractString, m::AstrometricMap)
    d = Dict{String, Any}("format_version" => ASTROMETRY_FORMAT_VERSION, "image" => m.image, "pixel_origin" => m.pixel_origin,
                          "order" => m.order, "x0" => m.x0, "y0" => m.y0, "h" => m.h, "terms" => [collect(t) for t in m.terms],
                          "cx" => m.cx, "cy" => m.cy, "covariance" => [m.covariance[i, :] for i in axes(m.covariance, 1)])
    m.wcs_hash === nothing || (d["wcs_hash"] = m.wcs_hash)
    order = ["format_version", "image", "pixel_origin", "wcs_hash", "order", "x0", "y0", "h", "terms", "cx", "cy", "covariance"]
    open(path, "w") do io
        TOML.print(io, d; sorted = true, by = k -> something(findfirst(==(k), order), length(order) + 1))
    end
    return path
end

"""
    read_astrometry(path) -> AstrometricMap

An `astrometry.toml` written by [`write_astrometry`](@ref).  A file of another format version, or with a key
missing or of the wrong shape, is an error naming the file.
"""
function read_astrometry(path::AbstractString)
    d = TOML.parsefile(path)
    v = get(d, "format_version", nothing)
    v == ASTROMETRY_FORMAT_VERSION || throw(ArgumentError("$path: format_version $(repr(v)), not $ASTROMETRY_FORMAT_VERSION: written by another CrowdPhot"))
    need(k) = haskey(d, k) ? d[k] : throw(ArgumentError("$path: no key $k"))
    try
        cov = need("covariance")
        return AstrometricMap(need("image"), need("pixel_origin"), get(d, "wcs_hash", nothing), need("order"), need("x0"), need("y0"), need("h"),
                              [(Int(t[1]), Int(t[2])) for t in need("terms")], Float64.(need("cx")), Float64.(need("cy")),
                              isempty(cov) ? zeros(0, 0) : Float64.(permutedims(reduce(hcat, cov))))
    catch err
        err isa ArgumentError && !startswith(err.msg, path) ? throw(ArgumentError("$path: $(err.msg)")) : rethrow()
    end
end
