# A region of the images fitted as a single tile whose core is the region: the tiling's lattice, ring, snapped
# cutouts and ownership rule, with the core given by the caller.  Design: cutout-design.tex.

"""
    fit_joint_region(images, region; frame = nothing, scale = nothing, overlap = :auto, options = JointLoopOptions(),
                     products = (), coadd_options = (;), product_eltype = Float32, backend = KernelAbstractions.CPU(),
                     T = Float64, show_trace = false, columns = ()) -> NamedTuple

[`fit_joint_multipass`](@ref) on the part of `images` (`JointImage`s) around `region`, reporting the sources in it.
`region` is one of
- `(; image = e, rows, cols)`: a box of image `e`'s pixels, `e` an index into `images`, `rows` and `cols` in its
  parent's pixels (its own plus its `origin`);
- a `SkyArea`, `SkyPolygon` or `SkyCone` (`CrowdPhot.Sky`): an area of the sky;
- `(; rows, cols)`: a rectangle of `frame`, which must then be given.

Without `frame`, the frame is the north-up `TanGrid` just covering the region at `scale` (arcsec per frame pixel),
by default the finest native scale of the images reaching it, as [`TanGrid`](@ref)`(images)` chooses for whole
images.  The region's bounding rectangle on the frame is fitted as a tile's core ([`plan_tiles`](@ref) with
`cores`): padded by `overlap` (frame px; `:auto`, the reach of a core pixel's inputs), each image reaching the
padded rectangle contributes the window covering it, snapped outward to its background boxes ([`cutout`](@ref);
windows without a usable pixel are left out), and the fit runs on the windows with the remaining keywords.  The
ring's sources are fitted, so that their light is modeled, and dropped: a source is kept when its final position
is in the region itself, for a box when its pixel position is within the box's pixel area (`first - 0.5 <= y <
last + 0.5`, through a map of the box), for a sky area when `(ra, dec) in area`, for a frame rectangle as in a
tile's core (`first - 0.5 <= u < last + 0.5`).  Adjacent boxes and rectangles report each source once; a source
on the boundary of two sky areas is in both.

Returns `fit_joint_multipass`'s result with
- `catalog`: its columns, limited to the region, with `u, v` on `frame`, `source_id` renumbered `1:n`;
- `forced`: with `:flux_forced` in `columns`, the region's sources' forced photometry, `image` the index in `images`;
- `maps`: per window, the map from `frame` to its parent's pixels (`maps[i](u, v)`, as `fit_joint_multipass`'s);
- `frame`: the frame, given or made;
- `images`: the indices in `images` of the windows fitted, the order of `maps` and of the per-image products;
- `windows`: per window, its `(; rows, cols)` in its parent's pixels, where its per-image products lie;
- `products`: the per-image products on the windows, the detection maps on `products.grid` (the padded
  rectangle's frame, oversampled).
A region no image reaches, or whose windows have no usable pixel, throws.  `options.psf_refine` is not supported.
"""
function fit_joint_region(images::AbstractVector{<:JointImage}, region; frame::Union{Nothing, TanGrid} = nothing, scale = nothing,
        overlap = :auto, options::JointLoopOptions = JointLoopOptions(), products = (), coadd_options::NamedTuple = (;),
        product_eltype::Type{<:AbstractFloat} = Float32, backend = KA.CPU(), T::Type{<:AbstractFloat} = Float64, show_trace::Bool = false,
        columns = (), initial_catalog = nothing)
    initial_catalog === nothing || throw(ArgumentError("initial_catalog is not supported by fit_joint_region; warm-start fit_joint_multipass"))
    isempty(images) && throw(ArgumentError("no images"))
    (frame === nothing || scale === nothing) || throw(ArgumentError("give `frame` or `scale`, not both: a frame has its own scale"))
    options.psf_refine === nothing || throw(ArgumentError("psf_refine is not supported by fit_joint_region: refine with fit_joint_multipass on cutouts"))
    fps = _footprints(images)
    reg = _region(images, region, frame)
    # the images whose pixels meet the region's rectangle on frame f, by the cells of their pixel lattices as the plan
    # decides which images reach a tile (a superset only to within a 32 px cell); the lattice holds pixel centers, so the
    # rectangle is grown by the frame extent of the half pixel beyond them
    function reaching(f, (cr, cc))
        filter(fps) do fp
            gu, gv = _half_pixel(fp, f)
            _cutout_box(_pixel_lattice(fp, f), (first(cr) - 0.5 - gu, last(cr) + 0.5 + gu, first(cc) - 0.5 - gv, last(cc) + 0.5 + gv), (1, 1), fp.dims) !== nothing
        end
    end
    noreach() = throw(ArgumentError("no image reaches the region $(_describe(region))"))
    if frame === nothing
        # the finest scale of the images reaching the region, found on a frame at the finest of them all
        f0 = _tan_covering(reg.edge, minimum(_native_scale(fp) for fp in fps))
        reach = reaching(f0, (1:f0.ny, 1:f0.nx))
        isempty(reach) && noreach()
        frame = _tan_covering(reg.edge, scale === nothing ? minimum(_native_scale(fp) for fp in reach) : Float64(scale))
    end
    rect = reg.kind === :rect ? reg.rect : _cover_rect(frame, reg.edge)
    # images reaching only the ring would fit sources none of which can be kept
    isempty(reaching(frame, rect)) && noreach()
    plan, _ = _plan_tiles(fps, frame, [im.psf for im in images]; cores = [rect], overlap, options, products, coadd_options, product_eltype, backend, T,
                          columns)
    isempty(plan.tiles) && throw(ArgumentError("no image reaches the region $(_describe(region))"))
    t = only(plan.tiles)
    cuts, idx = _cutouts(images, t)
    isempty(cuts) && throw(ArgumentError("no image has a usable pixel (positive finite weight) around the region $(_describe(region))"))
    R = fit_joint_multipass(cuts, t.frame; backend, T, plan.product_eltype, options = plan.options, show_trace, plan.products, plan.coadd_options,
                            plan.columns)
    c = R.catalog
    c = StructArray(merge(StructArrays.components(c), (; u = c.u .+ t.offset[1], v = c.v .+ t.offset[2])))
    inside = _in_region(reg, frame)
    keep = [inside(c.u[i], c.v[i], c.ra[i], c.dec[i]) for i in eachindex(c.u)]
    catalog = c[keep]
    catalog = StructArray(merge(StructArrays.components(catalog), (; source_id = Int32.(1:length(catalog)))))
    # the forced-photometry rows of the sources kept, renumbered, with the caller's image numbers
    newid = zeros(Int32, length(c)); newid[keep] .= 1:count(keep)
    forced = R.forced === nothing ? nothing : _remap_forced(R.forced, newid, idx)
    maps = [_shift(m, (0, 0), t.offset) for m in R.maps]
    windows = [(; rows = ci.origin[1] .+ axes(ci.data, 1), cols = ci.origin[2] .+ axes(ci.data, 2)) for ci in cuts]
    return merge(R, (; catalog, maps, frame, images = idx, windows, forced))
end

_describe(r::NamedTuple) = repr(r)
_describe(c::SkyCone) = "SkyCone($(c.ra), $(c.dec), $(c.radius)) (degrees)"
_describe(p::SkyPolygon) = "SkyPolygon of $(length(p.ra)) vertices from ($(p.ra[1]), $(p.dec[1]))"
_describe(a::SkyArea) = "SkyArea of $(length(a.shapes)) shapes, the first a $(_describe(first(a.shapes))), margin $(a.margin) degrees"

# The largest frame extent `(u, v)` of half an image pixel, from the image's Jacobian at its corners and center (exact for
# an affine image): how far its pixel area reaches beyond its pixel centers.
function _half_pixel(fp, f)
    (ny, nx) = fp.dims; gu = gv = 0.0
    for (y, x) in ((1, 1), (1, nx), (ny, 1), (ny, nx), ((ny + 1) / 2, (nx + 1) / 2))
        u0, v0 = world_to_grid(f, fp.to_sky(y, x)...); uy, vy = world_to_grid(f, fp.to_sky(y + 1, x)...); ux, vx = world_to_grid(f, fp.to_sky(y, x + 1)...)
        gu = max(gu, (abs(uy - u0) + abs(ux - u0)) / 2); gv = max(gv, (abs(vy - v0) + abs(vx - v0)) / 2)
    end
    return gu, gv
end

# The frame pixels covering sky points `edge`: pixel k spans [k - 0.5, k + 0.5).
function _cover_rect(frame, edge)
    uv = [world_to_grid(frame, p...) for p in edge]
    (umin, umax), (vmin, vmax) = extrema(first, uv), extrema(last, uv)
    return floor(Int, umin + 0.5):ceil(Int, umax - 0.5), floor(Int, vmin + 0.5):ceil(Int, vmax - 0.5)
end

# A region's form: `kind`, the sky points `edge` whose bounds on any gnomonic frame bound it, and what the keep test
# needs.
function _region(images, region::NamedTuple, frame)
    ks = sort(collect(keys(region)))
    if ks == [:cols, :image, :rows]
        e = region.image
        (e isa Integer && checkbounds(Bool, images, e)) || throw(ArgumentError("region.image must be an index into `images` (1:$(length(images))), got $(repr(e))"))
        im = images[e]; rows = UnitRange{Int}(region.rows); cols = UnitRange{Int}(region.cols)
        pr, pc = im.origin[1] .+ axes(im.data, 1), im.origin[2] .+ axes(im.data, 2)
        (!isempty(rows) && !isempty(cols) && issubset(rows, pr) && issubset(cols, pc)) ||
            throw(ArgumentError("region rows $rows, cols $cols must be non-empty and within image $e's pixels (rows $pr, cols $pc of its parent)"))
        f = im.to_sky; r0, c0 = first(rows) - 1, first(cols) - 1
        sky = (i, j) -> f(i + r0, j + c0); dims = (length(rows), length(cols))
        return (; kind = :box, edge = [sky(p...) for p in _edge_points(dims)], sky, dims)
    elseif ks == [:cols, :rows]
        frame === nothing && throw(ArgumentError("a region (; rows, cols) is a rectangle of `frame`: give the frame"))
        rect = (UnitRange{Int}(region.rows), UnitRange{Int}(region.cols))
        (isempty(rect[1]) || isempty(rect[2])) && throw(ArgumentError("region rows and cols must be non-empty"))
        return (; kind = :rect, rect)
    end
    throw(ArgumentError("a region is (; image, rows, cols), (; rows, cols) or a sky area; got keys $(Tuple(ks))"))
end
_region(images, region::Union{SkyPolygon, SkyCone}, frame) = _region(images, SkyArea(region), frame)
function _region(images, area::SkyArea, frame)
    edge = NTuple{2, Float64}[]
    m = area.margin
    for s in area.shapes
        if s isa SkyCone
            append!(edge, _circle_points(s.center, s.radius + m))
        else
            # great circles are straight on a gnomonic frame, so the vertices bound the polygon; its margin: every point
            # within m of an edge is within m + step/2 of one of the edge's points `step` apart
            if m == 0
                append!(edge, zip(s.ra, s.dec))
            else
                for (x, step) in _arc_vectors(s)
                    append!(edge, _circle_points(x, m + step / 2; n = 16))
                end
            end
        end
    end
    return (; kind = :sky, edge, area)
end
_region(images, region, frame) = throw(ArgumentError("a region is (; image, rows, cols), (; rows, cols) or a sky area, not $(typeof(region))"))

# `(ra, dec)` (degrees) of the vertices of the regular `n`-gon circumscribing the small circle of radius `r` (degrees)
# about unit vector `c` (its great-circle edges tangent to the circle, `tan R = tan r / cos(π/n)`): on a gnomonic frame
# the edges are straight, so the vertices' bounds contain the circle's.  From a tangent basis at `c`, poles included.
function _circle_points(c, r; n = 64)
    # a gnomonic frame shows less than a hemisphere, and the formula folds over at 90 degrees
    r < 90 || throw(ArgumentError("a region reaching $(round(r; sigdigits = 4)) degrees from a point (a cone's radius, or a margin) cannot be fitted on one TAN frame: it must stay within 90 degrees"))
    R = atand(tand(r) / cos(π / n))
    e1 = cross(abs(c[3]) < 0.9 ? SVector(0.0, 0.0, 1.0) : SVector(1.0, 0.0, 0.0), c); e1 = e1 / sqrt(sum(abs2, e1)); e2 = cross(c, e1)
    return [(x = cosd(R) * c + sind(R) * (cosd(θ) * e1 + sind(θ) * e2); (mod(atand(x[2], x[1]), 360), asind(clamp(x[3], -1, 1))))
            for θ in range(0, 360; length = n + 1)[1:n]]
end

# Points along a polygon's edges (great-circle arcs), `n` per edge at equal angles, each with that step (degrees).
function _arc_vectors(p; n = 16)
    out = Tuple{SVector{3, Float64}, Float64}[]
    for i in eachindex(p.vertices)
        a = p.vertices[i]; b = p.vertices[mod1(i + 1, length(p.vertices))]
        ω = atan(sqrt(sum(abs2, cross(a, b))), dot(a, b))
        ω > 0 || (push!(out, (a, 0.0)); continue)
        for k in 0:(n - 1)
            t = k / n
            push!(out, ((sin((1 - t) * ω) * a + sin(t * ω) * b) / sin(ω), rad2deg(ω / n)))
        end
    end
    return out
end

# The keep test of a region on `frame`: `(u, v, ra, dec) -> Bool`.
function _in_region(reg, frame)
    if reg.kind === :rect
        (cr, cc) = reg.rect
        return (u, v, ra, dec) -> (first(cr) - 0.5 <= u < last(cr) + 0.5) & (first(cc) - 0.5 <= v < last(cc) + 0.5)
    elseif reg.kind === :box
        pm = PolyMap(reg.sky, reg.dims, frame); ny, nx = reg.dims
        return (u, v, ra, dec) -> (yx = pm(u, v); (0.5 <= yx[1] < ny + 0.5) & (0.5 <= yx[2] < nx + 0.5))
    end
    area = reg.area
    return (u, v, ra, dec) -> (ra, dec) in area
end
