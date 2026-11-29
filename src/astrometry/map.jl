# An image's astrometric correction: a polynomial added to its pixel coordinates before its file WCS is applied, and
# its file, astrometry.toml (docs/src/cli/photometry_image.md), whose metadata are the file's, not the map's.

const ASTROMETRY_FORMAT_VERSION = 1

"The terms ``(i, j)`` of a polynomial of order `k`, by total power and then by falling ``i``: `(0, 0), (1, 0), (0, 1), (2, 0), ...`."
poly_terms(k::Integer) = [(i, n - i) for n in 0:k for i in n:-1:0]
nterms(k::Integer) = (k + 1) * (k + 2) ÷ 2

"""
    AstrometricMap(; cx, cy, x0, y0, h, pixel_origin = 1, covariance = nothing)

An image's astrometric correction: the sky position at the image's pixel ``(x, y)`` is its file WCS at
``(x + \\delta x, y + \\delta y)``, with
```math
\\delta x = \\sum_{(i, j)} c^x_{ij} \\left(\\frac{y - y_0}{h}\\right)^i \\left(\\frac{x - x_0}{h}\\right)^j
```
and ``\\delta y`` likewise, in pixels.  `cx` and `cy` hold the coefficients in the order of [`poly_terms`](@ref), and
their number gives the polynomial's `order`.  `x0`, `y0` and the positions the map takes are in `pixel_origin`.
`covariance` is the coefficients' covariance, in the order `cx` then `cy`, or `nothing` when it is not known; the
map's errors ([`offset_covariance`](@ref), [`map_error`](@ref)) need it.

`m(x, y)` gives the offsets `(dx, dy)` at a pixel, and [`corrected_to_sky`](@ref) the image's corrected map to the sky.
[`write_astrometry`](@ref) and [`read_astrometry`](@ref) write and read it as `astrometry.toml`.
"""
struct AstrometricMap
    pixel_origin::Int
    order::Int
    x0::Float64
    y0::Float64
    h::Float64
    cx::Vector{Float64}
    cy::Vector{Float64}
    covariance::Union{Nothing, Matrix{Float64}}
    function AstrometricMap(pixel_origin, order, x0, y0, h, cx, cy, covariance)
        order >= 0 || throw(ArgumentError("the order must not be negative, not $order"))
        p = nterms(order)
        length(cx) == length(cy) == p || throw(ArgumentError("an order-$order map has $p coefficients per axis, not $(length(cx)) and $(length(cy))"))
        (isfinite(x0) && isfinite(y0)) || throw(ArgumentError("the center must be finite, not ($x0, $y0)"))
        (isfinite(h) && h > 0) || throw(ArgumentError("the scale h must be positive, not $h"))
        (all(isfinite, cx) && all(isfinite, cy)) || throw(ArgumentError("the coefficients must be finite"))
        covariance === nothing || size(covariance) == (2p, 2p) ||
            throw(ArgumentError("the covariance of an order-$order map is $(2p) x $(2p), not $(join(size(covariance), " x "))"))
        return new(pixel_origin, order, x0, y0, h, cx, cy, covariance)
    end
end

function AstrometricMap(; cx, cy, x0, y0, h, pixel_origin = 1, covariance = nothing)
    k = findfirst(k -> nterms(k) == length(cx), 0:20)
    k === nothing && throw(ArgumentError("$(length(cx)) coefficients are no polynomial's: an order k has (k + 1)(k + 2)/2"))
    return AstrometricMap(pixel_origin, k - 1, x0, y0, h, cx, cy, covariance)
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
own error there, which is not in the catalogs' measurement errors.  A map without a covariance is an error.
"""
function offset_covariance(m::AstrometricMap, x::Real, y::Real)
    C = m.covariance
    C === nothing && throw(ArgumentError("the map has no covariance, so its errors are not known"))
    p = length(m.cx)
    b = basis!(Vector{Float64}(undef, p), m.order, (y - m.y0) / m.h, (x - m.x0) / m.h)
    X = 1:p; Y = (p + 1):(2p)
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
    corrected_to_sky(m::AstrometricMap, to_sky) -> to_sky′

The image's map to the sky with the correction applied: `to_sky′(y, x) = to_sky(y + δy, x + δx)`, with `to_sky` the
file's map `(y, x) -> (ra, dec)` on 1-based pixels (a loader's `to_sky`) and the offsets evaluated at the same pixel in
`m`'s `pixel_origin`.  It is what the joint fit and the catalogs take in place of the file's map: its Jacobian, which
they take by differences, includes the correction's.  Whether `m` was fitted to this WCS is the caller's to check.
"""
function corrected_to_sky(m::AstrometricMap, to_sky)
    s = m.pixel_origin - 1
    return function (y, x)
        dx, dy = m(x + s, y + s)
        return to_sky(y + dy, x + dx)
    end
end

"""
    write_astrometry(path, m::AstrometricMap; image, image_hash = nothing)

Write `m` as `astrometry.toml` (docs/src/cli/photometry_image.md) for the image named `image`. `image_hash` is the
content hash of the image file the map was fitted to, its SHA-256 in hex (`open(io -> bytes2hex(SHA.sha256(io)), file)`),
so that the map is not applied to a file reprocessed since; the key is left out when it is `nothing`.  The file holds the
map and nothing else, in a fixed key order, so its content hash changes only when the map does.  The file needs the
map's covariance.
"""
function write_astrometry(path::AbstractString, m::AstrometricMap; image::AbstractString, image_hash::Union{Nothing, AbstractString} = nothing)
    m.covariance === nothing && throw(ArgumentError("astrometry.toml holds the map's covariance, and this map has none"))
    d = Dict{String, Any}("format_version" => ASTROMETRY_FORMAT_VERSION, "image" => String(image), "pixel_origin" => m.pixel_origin,
                          "order" => m.order, "x0" => m.x0, "y0" => m.y0, "h" => m.h, "terms" => [collect(t) for t in poly_terms(m.order)],
                          "cx" => m.cx, "cy" => m.cy, "covariance" => [m.covariance[i, :] for i in axes(m.covariance, 1)])
    image_hash === nothing || (d["image_hash"] = String(image_hash))
    key_order = ["format_version", "image", "pixel_origin", "image_hash", "order", "x0", "y0", "h", "terms", "cx", "cy", "covariance"]
    open(path, "w") do io
        TOML.print(io, d; sorted = true, by = k -> something(findfirst(==(k), key_order), length(key_order) + 1))
    end
    return path
end

"""
    read_astrometry(path) -> (; map, image, image_hash)

An `astrometry.toml` written by [`write_astrometry`](@ref): the [`AstrometricMap`](@ref), the image's name, and the
content hash of the image file it was fitted to (`nothing` when the file has none), which the caller compares with the
image file's before applying the map.  A file of another format version, or with a key missing or of the wrong shape, or terms that are
not its order's, is an error naming the file.
"""
function read_astrometry(path::AbstractString)
    d = TOML.parsefile(path)
    v = get(d, "format_version", nothing)
    v == ASTROMETRY_FORMAT_VERSION || throw(ArgumentError("$path: format_version $(repr(v)), not $ASTROMETRY_FORMAT_VERSION: written by another CrowdPhot"))
    need(k) = haskey(d, k) ? d[k] : throw(ArgumentError("$path: no key $k"))
    try
        k = need("order"); terms = [(Int(t[1]), Int(t[2])) for t in need("terms")]
        terms == poly_terms(k) || throw(ArgumentError("the terms of an order-$k map are $(poly_terms(k)), not $terms"))
        cov = need("covariance")
        m = AstrometricMap(need("pixel_origin"), k, need("x0"), need("y0"), need("h"), Float64.(need("cx")), Float64.(need("cy")),
                             isempty(cov) ? zeros(0, 0) : Float64.(permutedims(reduce(hcat, cov))))
        return (; map = m, image = String(need("image")), image_hash = get(d, "image_hash", nothing))
    catch err
        err isa ArgumentError && !startswith(err.msg, path) ? throw(ArgumentError("$path: $(err.msg)")) : rethrow()
    end
end
