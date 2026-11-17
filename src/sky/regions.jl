# Areas of the sky: polygons and cones, and their union grown by a margin.  Distances are exact angles on the sphere
# (polygon edges are great-circle arcs), so an area of any size works, as long as each polygon is smaller than a
# hemisphere.

const Vec3 = SVector{3, Float64}

function _zphi_vector(z, phi)
    s = sqrt(max(0.0, 1 - z^2))
    sp, cp = sincos(phi)
    return Vec3(s * cp, s * sp, z)
end
"The unit vector toward `(ra, dec)`, in degrees."
function sky_vector(ra::Real, dec::Real)
    sd, cd = sincosd(dec)
    sr, cr = sincosd(ra)
    return Vec3(cd * cr, cd * sr, sd)
end
# The angle between two unit vectors, accurate at every size.
_angle(a::Vec3, b::Vec3) = atan(norm(cross(a, b)), dot(a, b))

"""
    SkyPolygon(ra, dec)

A polygon on the sky: its vertices' right ascensions and declinations (degrees, ICRS), in order, either way round.
Its edges are great-circle arcs.  It must be smaller than a hemisphere.
"""
struct SkyPolygon
    ra::Vector{Float64}
    dec::Vector{Float64}
    vertices::Vector{Vec3}
    normals::Vector{Vec3}        # each edge's great circle's unit normal (zero for an edge of no length)
    center::Vec3
    radius::Float64              # the largest angle from `center` to a vertex
    e1::Vec3                     # the tangent plane at `center`, where the gnomonic projection makes edges straight
    e2::Vec3
    xy::Vector{NTuple{2, Float64}}
    function SkyPolygon(ra::AbstractVector{<:Real}, dec::AbstractVector{<:Real})
        length(ra) == length(dec) || throw(ArgumentError("a polygon needs as many declinations as right ascensions"))
        length(ra) >= 3 || throw(ArgumentError("a polygon needs at least 3 vertices, not $(length(ra))"))
        all(isfinite, ra) && all(isfinite, dec) || throw(ArgumentError("a polygon's vertices must be finite"))
        all(d -> -90 <= d <= 90, dec) || throw(ArgumentError("a declination is -90 to 90 degrees"))
        v = [sky_vector(r, d) for (r, d) in zip(ra, dec)]
        s = sum(v)
        norm(s) > 0 || throw(ArgumentError("the polygon's vertices have no center (they span the sphere)"))
        c = s / norm(s)
        radius = maximum(_angle(c, x) for x in v)
        radius < π / 2 || throw(ArgumentError("a polygon must be smaller than a hemisphere"))
        normals = map(eachindex(v)) do i
            n = cross(v[i], v[mod1(i + 1, length(v))])
            norm(n) > 0 ? n / norm(n) : zero(Vec3)
        end
        e1 = cross(abs(c[3]) < 0.9 ? Vec3(0, 0, 1) : Vec3(1, 0, 0), c)
        e1 /= norm(e1)
        e2 = cross(c, e1)
        xy = [(dot(x, e1) / dot(x, c), dot(x, e2) / dot(x, c)) for x in v]
        return new(Float64.(ra), Float64.(dec), v, normals, c, radius, e1, e2, xy)
    end
end

"""
    SkyCone(ra, dec, radius)

The cone of `radius` around `(ra, dec)`, all in degrees.
"""
struct SkyCone
    ra::Float64
    dec::Float64
    radius::Float64
    center::Vec3
    function SkyCone(ra::Real, dec::Real, radius::Real)
        isfinite(ra) && -90 <= dec <= 90 || throw(ArgumentError("a cone's center must be a right ascension and a declination (-90 to 90 degrees)"))
        0 < radius < 180 || throw(ArgumentError("a cone's radius must be above 0 and below 180 degrees, not $radius"))
        return new(ra, dec, radius, sky_vector(ra, dec))
    end
end

const SkyShape = Union{SkyPolygon, SkyCone}

# Where a point is in a polygon, by a ray in the gnomonic plane, where the polygon's edges are straight lines.
function _inside(p::SkyPolygon, x::Vec3)
    w = dot(x, p.center)
    w > 0 || return false
    u, v = dot(x, p.e1) / w, dot(x, p.e2) / w
    inside = false
    n = length(p.xy)
    for i in 1:n
        (xi, yi), (xj, yj) = p.xy[i], p.xy[mod1(i + 1, n)]
        (yi > v) != (yj > v) && u < xi + (v - yi) * (xj - xi) / (yj - yi) && (inside = !inside)
    end
    return inside
end

# The angle from x to the arc from a to b, whose great circle has unit normal n.
function _arc_distance(a::Vec3, b::Vec3, n::Vec3, x::Vec3)
    iszero(n) && return _angle(a, x)
    q = x - dot(x, n) * n           # x's projection onto the great circle
    if norm(q) > 0 && dot(cross(a, q), n) >= 0 && dot(cross(q, b), n) >= 0
        return _angle(x, q / norm(q))
    end
    return min(_angle(a, x), _angle(b, x))
end

"""
    sky_distance(shape, x::Vec3) -> Float64

The angle (radians) from the unit vector `x` to `shape`: 0 inside it.
"""
sky_distance(c::SkyCone, x::Vec3) = max(0.0, _angle(c.center, x) - deg2rad(c.radius))
function sky_distance(p::SkyPolygon, x::Vec3)
    _inside(p, x) && return 0.0
    d = Inf
    for i in eachindex(p.vertices)
        d = min(d, _arc_distance(p.vertices[i], p.vertices[mod1(i + 1, length(p.vertices))], p.normals[i], x))
    end
    return d
end

# Whether x is within `d` (radians) of the shape, with a cheap test first: no point of a polygon is nearer than its
# center's distance less its radius.
_within(c::SkyCone, x::Vec3, d) = _angle(c.center, x) <= deg2rad(c.radius) + d
_within(p::SkyPolygon, x::Vec3, d) = _angle(p.center, x) - p.radius <= d && sky_distance(p, x) <= d

"""
    SkyArea(shapes; margin = 0.0)

The union of `shapes` (`SkyPolygon`s and `SkyCone`s), each grown by `margin` (degrees): the points within `margin`
of a shape.
"""
struct SkyArea
    shapes::Vector{SkyShape}
    margin::Float64
    function SkyArea(shapes::AbstractVector; margin::Real = 0.0)
        isempty(shapes) && throw(ArgumentError("an area needs at least one shape"))
        all(s -> s isa SkyShape, shapes) || throw(ArgumentError("an area's shapes are SkyPolygons and SkyCones"))
        0 <= margin < 90 || throw(ArgumentError("an area's margin is 0 to 90 degrees, not $margin"))
        return new(collect(SkyShape, shapes), margin)
    end
end
SkyArea(shape::SkyShape; margin::Real = 0.0) = SkyArea([shape]; margin)

"Whether `(ra, dec)` (degrees) is in `area`."
Base.in((ra, dec)::Tuple{Real, Real}, area::SkyArea) = (x = sky_vector(ra, dec); any(s -> _within(s, x, deg2rad(area.margin)), area.shapes))

"""
    healpix_cover(area, level; pad = 0.0) -> Dict{Int, Vector{Int}}

The nested HEALPix pixels at `level` that hold a point of `area` grown by `pad` (degrees), each with the indices of
the area's shapes that come within the margin plus `pad` of the pixel: the only shapes a point in the pixel can be in.
Computed from the 12 base pixels down, keeping at each level the pixels whose center is near enough a shape that
some point of them may be.
"""
function healpix_cover(area::SkyArea, level::Integer; pad::Real = 0.0)
    _check_level(level)
    pad >= 0 || throw(ArgumentError("pad must be 0 or more"))
    reach = deg2rad(area.margin + pad)
    current = Dict(p => collect(eachindex(area.shapes)) for p in 0:11)
    for l in 0:level
        r = healpix_max_radius(l)
        next = Dict{Int, Vector{Int}}()
        for (p, shapes) in current
            x = _zphi_vector(healpix_center(l, p)...)
            near = filter(i -> _within(area.shapes[i], x, reach + r), shapes)
            isempty(near) && continue
            if l == level
                next[p] = near
            else
                for c in (4p):(4p + 3)
                    next[c] = near
                end
            end
        end
        current = next
    end
    return current
end
