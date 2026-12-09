"""
    graft_psf(core, wings; radius, extent, scale = :ee, blend = 0.5, shape = :square, ee_radius = radius) -> typeof(core)

`core` with `wings` grafted on beyond `radius` native pixels: a model of half-width `extent` native pixels whose
samples are the core's within `radius`, the wings' scaled by `scale` beyond `radius + blend`, and a blend of the two in
between.  It is for a core known well only to some radius, such as an ePSF built from stars, and a model that reaches
farther, such as an optical model's extended PSF, so that bright stars are subtracted to their far wings.

Distances are square by default (`shape = :square`, the larger of `|Δy|` and `|Δx|`), the shape of a table filled to
its edge such as a built ePSF's, or circular (`shape = :circle`) for a core known within a circle, such as one
normalized and tapered beyond a radius.  The blend is linear: the core's weight falls from 1 at `radius` to 0 at
`radius + blend`.  The wings are sampled at the core's sample positions,
interpolated where their centers fall between samples, so the two may have different origins.

`scale` multiplies the wings.  `:ee` (the default) matches the light within a circle of `ee_radius` (by default
`radius`): the wings, a complete PSF model, put on the core's flux scale.  `:edge` matches them to the core at the
join: the ratio of the core's sum to the wings' over the blend's band, from `radius` to `radius + blend` in `shape`'s
distance, so the model is continuous there on average.  It needs nothing of the wings but their level at the join, so
it serves wings that are a halo alone, but it takes the whole wings' level from the core's outermost samples, which
in a core built from stars run high: on Roman F146 and F213, scored by fits to the data, `:ee` did better on both
cores built from the field's stars and CRDS's empirical ones.  A positive number sets the scale directly.  The core
keeps its normalization either way: the grafted model's sum exceeds the core's by the light the wings add.

`core` is an [`ImagePSF`](@ref) or a [`GriddedPSFModel`](@ref) of them, each node grafted with its own scale; `wings`
is one `ImagePSF` of the same oversampling.  The core must reach `radius + blend`, and the wings `extent` plus the two
samples the interpolation stencil reads beyond it.  The result's table holds `extent` and those two samples, keeps the
core's `fill_value` and fit parameters, and has the core's element type.  A warning is given if the wings match the
core's angular structure just inside `radius` better transposed or rotated than as given, a sign of a different array
order.

```jldoctest
julia> using CrowdPhot.PSF: ImagePSF, graft_psf

julia> f(r) = exp(-r^2 / 2) + 1e-3 / (1 + r^2);   # a core and an extended halo

julia> core = ImagePSF([f(hypot(i - 41, j - 41) / 4) for i in 1:81, j in 1:81]; oversampling = 4);     # to 10 px

julia> wings = ImagePSF([2f(hypot(i - 161, j - 161) / 4) for i in 1:321, j in 1:321]; oversampling = 4);  # to 40 px, twice as bright

julia> g = graft_psf(core, wings; radius = 9, extent = 30); size(g.data)
(245, 245)

julia> c = Int(g.origin.y); g.data[c, c + 100] ≈ f(25)   # 25 px out: the wings, matched to the core's level
true
```
"""
function graft_psf(core::ImagePSF{T}, wings::ImagePSF; radius::Real, extent::Real, scale::Union{Symbol, Real} = :ee, blend::Real = 0.5,
                   shape::Symbol = :square, ee_radius::Real = radius) where {T}
    sx, sy = core.oversampling                              # data rows are y, columns x
    sx == sy || throw(ArgumentError("graft_psf: the core's oversampling must be the same on both axes, got $(core.oversampling)"))
    # shortcut: no resampling; a core and wings of different oversamplings would need the wings resampled first
    wings.oversampling == core.oversampling ||
        throw(ArgumentError("graft_psf: the wings' oversampling $(wings.oversampling) differs from the core's $(core.oversampling)"))
    (isfinite(radius) && radius > 0) || throw(ArgumentError("graft_psf: radius must be finite and positive, got $radius"))
    (isfinite(blend) && blend > 0) || throw(ArgumentError("graft_psf: blend must be finite and positive, got $blend"))
    (isfinite(extent) && extent >= radius + blend) ||
        throw(ArgumentError("graft_psf: extent must be at least radius + blend = $(radius + blend) px, got $extent"))
    shape in (:square, :circle) || throw(ArgumentError("graft_psf: shape must be :square or :circle, got $(repr(shape))"))
    (scale in (:edge, :ee) || (scale isa Real && isfinite(scale) && scale > 0)) ||
        throw(ArgumentError("graft_psf: scale must be :edge, :ee or a finite positive number, got $(repr(scale))"))
    os = sx; oy, ox = core.origin.y, core.origin.x; n1, n2 = size(core.data)
    reach = min(oy - 1, n1 - oy, ox - 1, n2 - ox) / os     # the core's square reach from its center (px)
    reach >= radius + blend ||
        throw(ArgumentError("graft_psf: the core reaches $reach px from its center, less than radius + blend = $(radius + blend) px"))
    # the light within ee_radius is summed over the output's samples, so the circle must lie within extent too
    scale === :ee && !(isfinite(ee_radius) && 0 < ee_radius <= min(reach, extent)) &&
        throw(ArgumentError("graft_psf: ee_radius must be positive and within the core's reach ($reach px) and extent ($extent px), got $ee_radius"))
    H = ceil(Int, os * extent) + 2                           # the output's half-width in samples: extent and the stencil's 2
    wy, wx = wings.origin.y, wings.origin.x; m1, m2 = size(wings.data)
    # the wings are read at the core's sample offsets, H samples and their own stencil's 2 beyond the core's center
    wreach = (min(wy - 1, m1 - wy, wx - 1, m2 - wx) - 2) / os
    wreach >= H / os ||
        throw(ArgumentError("graft_psf: the wings reach $(round(wreach; digits = 2)) px from their center, less than the $(H / os) px the graft needs (extent and 2 samples)"))
    # the output's samples: the core's lattice, center row/column i0, j0 (the core's sample nearest its origin)
    i0, j0 = round(Int, oy), round(Int, ox)
    W(i, j) = first(bicubic_interpolate(wings.data, wy + (i - oy), wx + (j - ox)))   # the wings at core sample (i, j)
    d∞(i, j) = (shape === :square ? max(abs(i - oy), abs(j - ox)) : hypot(i - oy, j - ox)) / os
    s = if scale isa Symbol
        # the core's and the wings' sums: over the blend's band (:edge), or within a circle of ee_radius (:ee)
        inside(i, j) = scale === :edge ? radius <= d∞(i, j) <= radius + blend : hypot(i - oy, j - ox) / os <= ee_radius
        num = den = 0.0
        for j in (j0 - H):(j0 + H), i in (i0 - H):(i0 + H)
            inside(i, j) || continue
            num += core.data[i, j]; den += W(i, j)
        end
        den > 0 || throw(ArgumentError("graft_psf: the wings sum to $den $(scale === :edge ? "over the blend ($radius to $(radius + blend) px)" : "within $ee_radius px"), so the core cannot be matched to them"))
        num / den
    else
        Float64(scale)
    end
    _graft_orientation_check(core, W, radius, os)
    out = Matrix{T}(undef, 2H + 1, 2H + 1)
    for j in -H:H, i in -H:H
        ci, cj = i0 + i, j0 + j
        w = clamp((radius + blend - d∞(ci, cj)) / blend, 0.0, 1.0)
        c = w > 0 ? Float64(core.data[ci, cj]) : 0.0       # in range where w > 0: the core reaches radius + blend
        out[i + H + 1, j + H + 1] = T(w * c + (1 - w) * s * W(ci, cj))
    end
    origin = (y = T(oy - (i0 - H) + 1), x = T(ox - (j0 - H) + 1))
    return ImagePSF(out; core.y, core.x, core.flux, core.bkg, origin, core.oversampling, core.fill_value)
end

# Each node grafted with its own scale; grid and fit parameters kept.
graft_psf(core::GriddedPSFModel, wings::ImagePSF; kw...) =
    GriddedPSFModel([graft_psf(n, wings; kw...) for n in core.psfs], core.grid_y, core.grid_x; core.y, core.x, core.flux, core.bkg)

# Warns when the wings, transposed or rotated, follow the core's angular structure between radius - 4 and radius px
# (72 azimuthal bins, each profile's mean removed) better than as given: a different array order, which a graft would
# otherwise join silently.  A margin of 0.2 in correlation leaves alone a nearly symmetric PSF, which matches every way.
function _graft_orientation_check(core::ImagePSF, W, radius, os)
    oy, ox = core.origin.y, core.origin.x; i0, j0 = round(Int, oy), round(Int, ox)
    h = floor(Int, os * radius); lo = max(radius - 4, radius / 2)
    function profile(f)
        a = zeros(72); n = zeros(Int, 72)
        for j in (j0 - h):(j0 + h), i in (i0 - h):(i0 + h)
            dy, dx = (i - oy) / os, (j - ox) / os
            lo <= hypot(dy, dx) <= radius || continue
            b = mod(floor(Int, (atan(dy, dx) + π) / 2π * 72), 72) + 1
            a[b] += f(i, j); n[b] += 1
        end
        v = [n[b] > 0 ? a[b] / n[b] : 0.0 for b in 1:72]
        return v .- sum(v) / 72
    end
    pc = profile((i, j) -> Float64(core.data[i, j]))
    corr(p) = (d = sqrt(sum(abs2, p) * sum(abs2, pc)); d > 0 ? sum(p .* pc) / d : 0.0)
    # the transforms about the core's center sample, in sample offsets
    T_(g) = (i, j) -> (u = g(i - i0, j - j0); W(i0 + u[1], j0 + u[2]))
    as_given = corr(profile(W))
    others = (transposed = corr(profile(T_((a, b) -> (b, a)))), rotated_90 = corr(profile(T_((a, b) -> (-b, a)))),
              rotated_180 = corr(profile(T_((a, b) -> (-a, -b)))))
    best = argmax(others)
    others[best] > as_given + 0.2 &&
        @warn "graft_psf: the wings match the core's angular structure between $lo and $radius px better $(replace(String(best), '_' => ' ')) (correlation $(round(others[best]; digits = 2))) than as given ($(round(as_given; digits = 2))); check the two arrays' order"
    return nothing
end
