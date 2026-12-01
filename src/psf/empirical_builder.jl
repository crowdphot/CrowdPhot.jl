# ==============================================================================
# Empirical ePSF Builder — Anderson & King (2000) iterative residual-stacking
#
# [`build_epsf`](@ref) implements the single-image ePSF construction method of
# [Anderson2000](@cite): extract star cutouts, project normalized pixels onto an
# oversampled grid, robustly combine, fill holes, smooth, recenter, normalize,
# and iteratively refit star parameters against the evolving ePSF until centroids
# converge.
# ==============================================================================

# ------------------------------------------------------------------------------
# Smoothing kernel — Anderson & King (2000) Eq. 8
# ------------------------------------------------------------------------------

"""The quartic smoothing kernel of [Anderson2000](@cite) (Eq. 8) used by default when `smooth=true` in `fit_psf(ImagePSF, ...)`."""
const _QUARTIC_SMOOTHING_KERNEL = (
    (0.041632, -0.080816, 0.078368, -0.080816, 0.041632),
    (-0.080816, -0.019592, 0.200816, -0.019592, -0.080816),
    (0.078368, 0.200816, 0.441632, 0.200816, 0.078368),
    (-0.080816, -0.019592, 0.200816, -0.019592, -0.080816),
    (0.041632, -0.080816, 0.078368, -0.080816, 0.041632),
)

# ------------------------------------------------------------------------------
# Utility helpers
# ------------------------------------------------------------------------------

@inline function _round_half_away(x)
    return x ≥ zero(x) ? floor(Int, x + oftype(x, 0.5)) : ceil(Int, x - oftype(x, 0.5))
end

@inline function _pixel_wholly_inside(i, j, y, x, r)
    return (abs(j - x) + 0.5)^2 + (abs(i - y) + 0.5)^2 ≤ r^2
end

# ------------------------------------------------------------------------------
# EmpiricalStar — per-star cutout metadata
# ------------------------------------------------------------------------------

"""
    EmpiricalStar{T}

Internal per-star record for the ePSF builder. Holds the pixel cutout, current
centroid / flux / background estimates, and convergence diagnostics. Immutable;
updated via `ConstructionBase.setproperties`.
"""
struct EmpiricalStar{T}
    inds::Tuple{UnitRange{Int}, UnitRange{Int}}
    pixels::Vector{CartesianIndex{2}}
    x::T
    y::T
    flux::T
    bkg::T
    used::Bool
    converged::Bool
    cost::T
end

ConstructionBase.getproperties(star::EmpiricalStar) =
    (y = star.y, x = star.x, flux = star.flux, bkg = star.bkg)

function ConstructionBase.setproperties(star::EmpiricalStar{T}, patch::NamedTuple) where {T}
    x = haskey(patch, :x) ? T(patch.x) : star.x
    y = haskey(patch, :y) ? T(patch.y) : star.y
    flux = haskey(patch, :flux) ? T(patch.flux) : star.flux
    bkg = haskey(patch, :bkg) ? T(patch.bkg) : star.bkg
    used = haskey(patch, :used) ? patch.used : star.used
    converged = haskey(patch, :converged) ? patch.converged : star.converged
    cost = haskey(patch, :cost) ? T(patch.cost) : star.cost
    return EmpiricalStar{T}(star.inds, star.pixels, x, y, flux, bkg, used, converged, cost)
end

# ------------------------------------------------------------------------------
# BuilderState — grid geometry and algorithm configuration
# ------------------------------------------------------------------------------

"""
    BuilderState{T}

Immutable configuration bundle carrying the oversampled ePSF grid geometry and
all algorithm toggles for one `build_epsf` run.
"""
struct BuilderState{T}
    shape::Tuple{Int, Int}
    origin::NamedTuple{(:y, :x), Tuple{T, T}}
    oversampling::Tuple{Int, Int}
    sigma_clip::T
    sample_clip::T
    smooth::Bool
    recenter::Symbol          # :equal_split, :centroid or :none
    stack::Symbol             # :nearest or :local_linear
    clip_negative::Bool
    anchor_centroids::Bool
    fill_value::T
end

function BuilderState(
        oversampling, psf_radius, stars;
        sigma_clip, sample_clip, smooth, recenter, clip_negative, anchor_centroids, fill_value, stack = :nearest
    )
    T = typeof(stars[1].x)
    os = _as_oversampling(oversampling)
    stack in (:nearest, :local_linear) || throw(ArgumentError("`stack` must be :nearest or :local_linear, got $(repr(stack))"))
    recenter = recenter === true ? :centroid : recenter === false ? :none : recenter
    recenter in (:equal_split, :centroid, :none) ||
        throw(ArgumentError("`recenter` must be :equal_split, :centroid, true (:centroid) or false, got $(repr(recenter))"))
    # Choose an odd supersampled PSF grid with a central origin.
    radius = if isnothing(psf_radius)
        maximum(stars) do star
            maximum(max(abs(idx[2] - star.x), abs(idx[1] - star.y)) for idx in star.pixels)
        end
    else
        T(psf_radius)
    end
    nx = 2 * ceil(Int, radius * os[1]) + 1
    ny = 2 * ceil(Int, radius * os[2]) + 1
    shape = (max(ny, 5), max(nx, 5))
    isodd(shape[1]) || (shape = (shape[1] + 1, shape[2]))
    isodd(shape[2]) || (shape = (shape[1], shape[2] + 1))
    # Central pixel is the geometric origin so (shape+1)/2 is exact.
    origin = (y = T((shape[1] + 1) / 2), x = T((shape[2] + 1) / 2))
    return BuilderState{T}(
        shape, origin, os,
        T(sigma_clip), T(sample_clip), smooth, recenter, stack,
        clip_negative, anchor_centroids, T(fill_value)
    )
end

# ==============================================================================
# Phase: Star extraction
# ==============================================================================

"""
    estimate_local_sky(image, inds; badmask = nothing)

Use finite edge pixels of a cutout as a simple local sky estimate (those `badmask` marks left out).
"""
function estimate_local_sky(image, inds; badmask = nothing)
    yr, xr = inds
    vals = Float64[]
    for i in yr, j in xr
        if i == first(yr) || i == last(yr) || j == first(xr) || j == last(xr)
            v = image[i, j]
            isfinite(v) && (badmask === nothing || !badmask[i, j]) && push!(vals, float(v))
        end
    end
    return isempty(vals) ? zero(float(eltype(image))) : median(vals)
end

"""
    estimate_initial_star_params(star, image; rad = nothing, local_bkg = true, badmask = nothing) -> EmpiricalStar

Estimate a star's background from the cutout edge (or 0 with `local_bkg = false`) and its flux from a
winsorized (98th-percentile-capped) aperture sum of background-subtracted
pixels: within the circle of radius `rad` about the star (exact pixel overlap),
or the whole cutout without one. Pixels `badmask` marks are left out of both, as the builder leaves them out of the
stack. Returns a new `EmpiricalStar` with updated `bkg` and `flux`.
"""
function estimate_initial_star_params(star::EmpiricalStar{T}, image; rad = nothing, local_bkg::Bool = true, badmask = nothing) where {T}
    ok(i) = badmask === nothing || !badmask[i]
    bkg = local_bkg ? estimate_local_sky(image, star.inds; badmask) : zero(T)
    # The pixels as they are, negative ones included: clipping them at zero would add the noise's positive half over
    # the whole aperture (for a faint star in a 31 x 31 px cutout, several times its flux).  The circle of the builder's
    # fit_rad keeps that noise to the star's core.
    vals = T[]; ws = T[]
    if rad === nothing
        for idx in star.pixels
            v = image[idx]
            isfinite(v) && ok(idx) && (push!(vals, T(v - bkg)); push!(ws, one(T)))
        end
    else
        ap = CircularAperture(star.y, star.x, rad)
        yr, xr = clipped_axes(ap, image)
        yr, xr = intersect(yr, star.inds[1]), intersect(xr, star.inds[2])     # within the star's cutout only
        for j in xr, i in yr
            w = T(aperture_weight(ap, i, j, ExactOverlap()))
            v = image[i, j]
            w > 0 && isfinite(v) && ok(CartesianIndex(i, j)) && (push!(vals, T(v - bkg)); push!(ws, w))
        end
    end
    # Winsorize the brightest pixels so hot defects do not set the aperture flux.
    srt = sort(vals)
    cap = isempty(srt) ? zero(T) : srt[clamp(ceil(Int, 0.98 * length(srt)), 1, length(srt))]
    flux = sum((w * min(v, cap) for (v, w) in zip(vals, ws)); init = zero(T))
    # Fall back to a peak estimate if the aperture sum is unusable (with negative pixels kept, it can be <= 0); the peak of
    # the cutout's finite pixels, and without any, a flux of eps, which leaves the star out of the stack.
    if !(isfinite(flux) && flux > eps(T))
        pk = maximum((T(image[i] - bkg) for i in CartesianIndices(star.inds) if isfinite(image[i]) && ok(i)); init = T(-Inf))
        flux = max(eps(T), pk)
    end
    return ConstructionBase.setproperties(star, (bkg = T(bkg), flux = T(flux)))
end

function _normalize_cutout_inds(inds)
    # Treat one `(yrange, xrange)` tuple as a single cutout, not two cutouts.
    if inds isa Tuple && length(inds) == 2 && inds[1] isa AbstractUnitRange && inds[2] isa AbstractUnitRange
        return (inds,)
    end
    return Tuple(inds)
end

"""
    extract_stars(image, y, x, psf_rad; drop_edge=false, rad=nothing, local_bkg=true, badmask=nothing) -> Vector{EmpiricalStar}

Build per-star cutouts from an image and initial detector-pixel coordinates
`y` and `x` (row and column, respectively).  The cutout bounding box extends
±`psf_rad` around each star center; all pixels within that box are stored for
ePSF construction. Each cutout gets initial centroid, flux, and background
estimates, the flux within radius `rad` ([`estimate_initial_star_params`](@ref), the pixels `badmask` marks left out).
"""
function extract_stars(image, y, x, psf_rad; drop_edge::Bool, rad = nothing, local_bkg::Bool = true, badmask = nothing)
    ys = collect(y)
    xs = collect(x)
    length(xs) == length(ys) || throw(ArgumentError("`x` and `y` must have the same length"))
    T = promote_type(eltype(image), eltype(xs), eltype(ys), typeof(psf_rad))
    T = T <: Integer ? Float64 : float(T)
    ay, ax = axes(image)
    stars = EmpiricalStar{T}[]
    for k in eachindex(xs, ys)
        xk, yk = T(xs[k]), T(ys[k])
        xlo = floor(Int, xk - psf_rad)
        xhi = ceil(Int, xk + psf_rad)
        ylo = floor(Int, yk - psf_rad)
        yhi = ceil(Int, yk + psf_rad)
        inside = first(ax) ≤ xlo && xhi ≤ last(ax) && first(ay) ≤ ylo && yhi ≤ last(ay)
        if !inside
            drop_edge && continue
            throw(ArgumentError("fit cutout for star $k extends outside the image"))
        end

        # Include all pixels in the cutout for ePSF construction.
        pix = vec(collect(CartesianIndices((ylo:yhi, xlo:xhi))))
        isempty(pix) && throw(ArgumentError("`psf_rad` leaves no usable pixels for star $k"))
        star = EmpiricalStar((ylo:yhi, xlo:xhi), pix, xk, yk, one(T), zero(T), true, false, T(Inf))
        star = estimate_initial_star_params(star, image; rad, local_bkg, badmask)
        push!(stars, star)
    end
    isempty(stars) && throw(ArgumentError("no usable stars remain after cutout extraction"))
    return stars
end

"""
    extract_stars(image, inds; x=nothing, y=nothing, rad=nothing, local_bkg=true, badmask=nothing) -> Vector{EmpiricalStar}

Build per-star cutouts from explicit pixel ranges. `inds` may be one cutout
`(yrange, xrange)` or an iterable of such cutouts. If `x` and `y` are omitted,
each initial center is the midpoint of its cutout.
"""
function extract_stars(image, inds; x = nothing, y = nothing, rad = nothing, local_bkg::Bool = true, badmask = nothing)
    cutouts = _normalize_cutout_inds(inds)
    n = length(cutouts)
    if !isnothing(x) || !isnothing(y)
        (isnothing(x) || isnothing(y)) && throw(ArgumentError("`x` and `y` must be provided together"))
        length(x) == n && length(y) == n || throw(ArgumentError("`x` and `y` must match `inds` length"))
    end
    T = promote_type(eltype(image), isnothing(x) ? Float64 : eltype(x), isnothing(y) ? Float64 : eltype(y))
    T = T <: Integer ? Float64 : float(T)
    stars = EmpiricalStar{T}[]
    for k in 1:n
        c = cutouts[k]
        length(c) == 2 || throw(ArgumentError("each cutout must be a tuple of two ranges"))
        yr = Int(first(c[1])):Int(last(c[1]))
        xr = Int(first(c[2])):Int(last(c[2]))
        first(axes(image, 1)) ≤ first(yr) && last(yr) ≤ last(axes(image, 1)) ||
            throw(ArgumentError("first range for cutout $k is outside the image"))
        first(axes(image, 2)) ≤ first(xr) && last(xr) ≤ last(axes(image, 2)) ||
            throw(ArgumentError("second range for cutout $k is outside the image"))
        xk = isnothing(x) ? T((first(xr) + last(xr)) / 2) : T(x[k])
        yk = isnothing(y) ? T((first(yr) + last(yr)) / 2) : T(y[k])
        pix = vec(collect(CartesianIndices((yr, xr))))
        star = EmpiricalStar((yr, xr), pix, xk, yk, one(T), zero(T), true, false, T(Inf))
        star = estimate_initial_star_params(star, image; rad, local_bkg, badmask)
        push!(stars, star)
    end
    isempty(stars) && throw(ArgumentError("`inds` must contain at least one cutout"))
    return stars
end

# ==============================================================================
# Phase: Grid infill utilities
# ==============================================================================

function _robust_location(vals::Vector{T}, sigma_clip) where {T}
    isempty(vals) && return T(NaN)
    med = median(vals)
    if length(vals) < 4 || isnothing(sigma_clip)
        return med
    end
    # Sigma-clip around the median when there are enough samples.
    σ = T(1.4826) * median(abs.(vals .- med))
    if !(isfinite(σ) && σ > eps(T))
        return med
    end
    keep = T[]
    c = T(sigma_clip) * σ
    for v in vals
        abs(v - med) ≤ c && push!(keep, v)
    end
    return isempty(keep) ? med : median(keep)
end

"""
    nearest_finite_samples(data, i, j; along_x::Bool)

Search outward from `(i, j)` along one axis until four finite samples are found.
"""
function nearest_finite_samples(data, i, j; along_x::Bool)
    n = along_x ? size(data, 2) : size(data, 1)
    center = along_x ? j : i
    candidates = Int[]
    for r in 0:n
        for sgn in (-1, 1)
            idx = center + sgn * r
            1 ≤ idx ≤ n || continue
            if r == 0 && sgn == 1
                continue
            end
            v = along_x ? data[i, idx] : data[idx, j]
            if isfinite(v)
                push!(candidates, idx)
                length(candidates) == 4 && return candidates
            end
        end
    end
    return candidates
end

"""
    has_finite_support_on_both_sides(data, i, j; along_x::Bool)

Check whether `data` has finite samples on both sides of `(i, j)` along one
axis, so infill can interpolate rather than extrapolate.
"""
function has_finite_support_on_both_sides(data, i, j; along_x::Bool)
    n = along_x ? size(data, 2) : size(data, 1)
    center = along_x ? j : i
    has_lo = false
    has_hi = false
    for idx in 1:n
        idx == center && continue
        v = along_x ? data[i, idx] : data[idx, j]
        isfinite(v) || continue
        has_lo |= idx < center
        has_hi |= idx > center
        has_lo && has_hi && return true
    end
    return false
end

"""
    cubic_lagrange_interpolate(xs, ys, x0)

Evaluate the cubic Lagrange interpolant through four arbitrary `(xs, ys)`
samples at `x0` (constructs the unique cubic polynomial that passes
through the four points and evaluates it at `x0`).
This is useful when the underlying data grid is irregular
or has missing values, as there is no constraint on the spacing of the
`xs`, `ys` values. Used during grid hole-filling when the finite
support does not form a contiguous stencil for bicubic interpolation.
"""
function cubic_lagrange_interpolate(xs, ys, x0)
    T = promote_type(eltype(xs), eltype(ys), typeof(x0))
    out = zero(T)
    for k in 1:4
        w = one(T)
        xk = T(xs[k])
        for m in 1:4
            m == k && continue
            w *= (T(x0) - T(xs[m])) / (xk - T(xs[m]))
        end
        out += T(ys[k]) * w
    end
    return out
end

"""
    fill_grid_holes!(data; maxiter::Int = 6))

Fill non-finite holes in an empirical ePSF stack in place. Interior holes are
filled first with bracketed separable cubic interpolation, unsupported border
holes then use a local exponential radial extrapolation
(see 4.2.1 of [Anderson2000](@citet)) and any remaining holes fall back to a
local median if possible, and zero fill otherwise. `stack_epsf_grid` uses
this after robustly combining stellar samples into the *initial* oversampled grid
and before smoothing, recentering, and normalization. `maxiter` controls the
maximum number of passes for the bicubic and median stages; six is a reasonable
default to allow infill growth without risking infinite loops.
"""
function fill_grid_holes!(data; maxiter::Int = 6)
    T = eltype(data)
    ny, nx = size(data)
    n_holes = count(!isfinite, data)
    n_holes == 0 && return data
    if n_holes / (nx * ny) > 0.1
        @warn "more than 10% of the ePSF grid is missing; infill may be unreliable"
    end

    fillable = falses(ny, nx)
    for j in 1:nx, i in 1:ny
        if !isfinite(data[i, j])
            fillable[i, j] = has_finite_support_on_both_sides(data, i, j; along_x = true) &&
                has_finite_support_on_both_sides(data, i, j; along_x = false)
        end
    end

    # First: fill interior holes with separable cubic interpolation where possible
    for _ in 1:maxiter
        changed = false
        old = copy(data)
        for j in 1:nx, i in 1:ny
            isfinite(old[i, j]) && continue
            fillable[i, j] || continue
            yinds = nearest_finite_samples(old, i, j; along_x = false)
            length(yinds) == 4 || continue
            any(yy -> yy < i, yinds) && any(yy -> yy > i, yinds) || continue
            row_vals = T[]
            good_y = Int[]
            for yy in yinds
                has_finite_support_on_both_sides(old, yy, j; along_x = true) || continue
                xinds = nearest_finite_samples(old, yy, j; along_x = true)
                length(xinds) == 4 || continue
                any(xx -> xx < j, xinds) && any(xx -> xx > j, xinds) || continue
                vals = T[old[yy, xx] for xx in xinds]
                push!(row_vals, cubic_lagrange_interpolate(xinds, vals, j))
                push!(good_y, yy)
            end
            if length(row_vals) == 4
                data[i, j] = cubic_lagrange_interpolate(good_y, row_vals, i)
                changed = true
            end
        end
        changed || break
    end

    # Extrapolate border holes with Anderson's local exponential radial tail.
    cx = T((nx + 1) / 2)
    cy = T((ny + 1) / 2)
    old = copy(data)
    for j in 1:nx, i in 1:ny
        isfinite(old[i, j]) && continue
        fillable[i, j] && continue
        rs = T[]
        logs = T[]
        vals = T[]
        for jj in max(1, j - 2):min(nx, j + 2), ii in max(1, i - 2):min(ny, i + 2)
            v = old[ii, jj]
            if isfinite(v) && v > zero(T)
                push!(rs, hypot(T(jj) - cx, T(ii) - cy))
                push!(logs, log(T(v)))
                push!(vals, T(v))
            end
        end
        length(rs) ≥ 2 || continue

        rmean = sum(rs) / length(rs)
        lmean = sum(logs) / length(logs)
        denom = sum(abs2, r - rmean for r in rs; init = zero(T))
        denom > eps(T) || continue
        slope = sum(
            (rs[k] - rmean) * (logs[k] - lmean) for k in eachindex(rs);
            init = zero(T)
        ) / denom
        slope < zero(T) || continue
        intercept = lmean - slope * rmean

        target_r = hypot(T(j) - cx, T(i) - cy)
        target_r ≥ minimum(rs) || continue
        value = exp(intercept + slope * target_r)
        if isfinite(value) && zero(T) < value ≤ maximum(vals)
            data[i, j] = value
        end
    end

    # Fill remaining holes with local neighbor medians.
    for _ in 1:maxiter
        changed = false
        old = copy(data)
        for j in 1:nx, i in 1:ny
            isfinite(old[i, j]) && continue
            vals = T[]
            for jj in max(1, j - 2):min(nx, j + 2), ii in max(1, i - 2):min(ny, i + 2)
                isfinite(old[ii, jj]) && push!(vals, old[ii, jj])
            end
            if !isempty(vals)
                data[i, j] = median(vals)
                changed = true
            end
        end
        changed || break
    end
    for idx in eachindex(data)
        isfinite(data[idx]) || (data[idx] = zero(T))
    end
    return data
end

# ==============================================================================
# Phase: ePSF grid stacking pipeline
# ==============================================================================

"""
    project_star_pixels_to_grid(image, stars, state, badmask) -> cells

Project each valid, normalized stellar pixel onto the oversampled ePSF grid (each sample to its nearest cell),
returning per-cell sample lists: `cells.v[k]` holds the samples of cell `k`, and for `state.stack = :local_linear`,
`cells.dy[k]` and `cells.dx[k]` hold each sample's offset from the cell's center (in cells, within ±1/2).
"""
function project_star_pixels_to_grid(image, stars, state::BuilderState{T}, badmask) where {T}
    ny, nx = state.shape
    v_ = [T[] for _ in 1:(nx * ny)]
    offs = state.stack === :local_linear
    dy_ = offs ? [T[] for _ in 1:(nx * ny)] : nothing; dx_ = offs ? [T[] for _ in 1:(nx * ny)] : nothing
    sx, sy = state.oversampling
    ox, oy = state.origin.x, state.origin.y
    for star in stars
        star.used || continue
        isfinite(star.flux) && star.flux > eps(T) || continue
        for idx in star.pixels
            isnothing(badmask) || !badmask[idx] || continue
            v = image[idx]
            isfinite(v) || continue
            ux = T(ox) + T(sx) * (T(idx[2]) - star.x); uy = T(oy) + T(sy) * (T(idx[1]) - star.y)
            gx = _round_half_away(ux)
            gy = _round_half_away(uy)
            1 ≤ gx ≤ nx && 1 ≤ gy ≤ ny || continue
            sample = T(v - star.bkg) / star.flux
            if abs(sample) > state.sample_clip
                continue
            end
            k = gy + (gx - 1) * ny
            push!(v_[k], sample)
            offs && (push!(dy_[k], uy - gy); push!(dx_[k], ux - gx))
        end
    end
    return (; v = v_, dy = dy_, dx = dx_)
end

"""
    robust_combine_grid_cells(cells, state) -> AbstractMatrix

Combine each ePSF cell's samples, returning a grid with NaN markers for unfilled cells. With `state.stack =
:nearest`, the cell is the samples' sigma-clipped median. With `:local_linear`, it is a sigma-clipped least-squares
fit of the samples against their offsets within the cell (a value plus a slope in y and x), evaluated at the cell's
center. Each sample sits up to half a cell from the center, which on a steep core shifts a median by the slope times
the offsets' imbalance, and the fit removes that to first order. It falls back to the median with too few samples, or
with offsets too bunched to give a slope.
"""
function robust_combine_grid_cells(cells, state::BuilderState{T}) where {T}
    ny, nx = state.shape
    data = fill(T(NaN), ny, nx)
    Threads.@threads for gx in 1:nx                         # independent cells
        for gy in 1:ny
            k = gy + (gx - 1) * ny; vals = cells.v[k]
            isempty(vals) && continue
            data[gy, gx] = state.stack === :local_linear ? _robust_local_linear(vals, cells.dy[k], cells.dx[k], state.sigma_clip) :
                                                           _robust_location(vals, state.sigma_clip)
        end
    end
    return data
end

# The value at a cell's center of a sigma-clipped linear fit of its samples `v` against their offsets (dy, dx): clipped
# first about the median (as _robust_location), then about the fit, up to three times
function _robust_local_linear(v::Vector{T}, dy::Vector{T}, dx::Vector{T}, sigma_clip) where {T}
    n = length(v)
    n < 8 && return _robust_location(v, sigma_clip)
    med = median(v); σ = T(1.4826) * median(abs.(v .- med))
    keep = (isnothing(sigma_clip) || !(isfinite(σ) && σ > eps(T))) ? trues(n) : abs.(v .- med) .<= T(sigma_clip) * σ
    a = med
    for _ in 1:3
        m = count(keep); m < 8 && return _robust_location(v, sigma_clip)
        X = hcat(ones(T, m), dy[keep], dx[keep])
        A = X' * X
        # the offsets must spread in both directions to give slopes (a near-singular design: the median instead)
        LinearAlgebra.eigmin(LinearAlgebra.Symmetric(A)) > T(1e-3) * m || return _robust_location(v, sigma_clip)
        β = A \ (X' * v[keep]); a = β[1]
        isnothing(sigma_clip) && break
        r = v .- (β[1] .+ β[2] .* dy .+ β[3] .* dx)
        s = T(1.4826) * median(abs.(r[keep]))
        (isfinite(s) && s > eps(T)) || break
        newkeep = abs.(r) .<= T(sigma_clip) * s
        newkeep == keep && break
        keep = newkeep
    end
    return a
end

"""
    smooth_grid_quartic!(data)

Return a quartic-smoothed copy of an empirical ePSF grid using the fixed
5×5 kernel from [Anderson2000](@citet). Boundary samples are extended by
clamping to the nearest valid grid cell.
"""
function smooth_grid_quartic!(data::AbstractMatrix{T}) where {T}
    ny, nx = size(data)
    out = similar(data)
    for j in 1:nx, i in 1:ny
        acc = zero(T)
        for kj in 1:5, ki in 1:5
            ii = clamp(i + kj - 3, 1, ny)
            jj = clamp(j + ki - 3, 1, nx)
            acc += T(_QUARTIC_SMOOTHING_KERNEL[kj][ki]) * data[ii, jj]
        end
        out[i, j] = acc
    end
    return out
end

"""
    recenter_grid_to_origin!(data, origin, oversampling; method = :equal_split)

Return a bicubic-shifted copy of an empirical ePSF grid whose center is moved to `origin`. With `method = :equal_split`
the center is defined so that a star on the edge between two neighboring pixels, halfway between their centers, puts
equal flux in each of them, along each axis: the ePSF's values half a pixel either side of the center, on its row and
on its column, are equal. It depends
only on the core, so the nodes of a spatially varying PSF are centered alike whatever their wings. With
`method = :centroid` it is the positive mass-weighted centroid of the whole grid, wings included. Very small shifts
are skipped, and shifts larger than two detector pixels in oversampled coordinates are ignored as likely failed stacks.
"""
function recenter_grid_to_origin!(data, origin, oversampling; method::Symbol = :equal_split)
    T = eltype(data)
    if method === :equal_split
        cy, cx = _equal_split_center(data, T(origin.y), T(origin.x), oversampling)
        isfinite(cy) && isfinite(cx) || return data
    else
        weights = max.(data, zero(T))
        s = sum(weights)
        s > eps(T) || return data
        cx = zero(T)
        cy = zero(T)
        for j in axes(data, 2), i in axes(data, 1)
            w = weights[i, j]
            cx += T(j) * w
            cy += T(i) * w
        end
        cx /= s
        cy /= s
    end
    dx = cx - T(origin.x)
    dy = cy - T(origin.y)
    if abs(dx) < T(1.0e-6) && abs(dy) < T(1.0e-6)
        return data
    end
    # Ignore large shifts; those usually signal a bad stack, not a recentering need.
    if abs(dx) > T(2 * oversampling[1]) || abs(dy) > T(2 * oversampling[2])
        return data
    end
    out = similar(data)
    for j in axes(data, 2), i in axes(data, 1)
        out[i, j], _, _ = bicubic_interpolate(data, T(i) + dy, T(j) + dx; fill_value = zero(T))
    end
    return out
end

"""
The equal-split center of a grid near `(oy, ox)` (array coordinates): the root of ψ(c_y, c_x - h_x) - ψ(c_y, c_x + h_x)
in c_x and of ψ(c_y - h_y, c_x) - ψ(c_y + h_y, c_x) in c_y, with h half a native pixel in samples and ψ the grid's
bicubic interpolant, by alternating Newton steps; NaN if it does not settle within a pixel.
"""
function _equal_split_center(data, oy::T, ox::T, oversampling) where {T}
    hx = T(oversampling[1]) / 2; hy = T(oversampling[2]) / 2
    cy, cx = oy, ox
    for _ in 1:30
        vl, _, dl = bicubic_interpolate(data, cy, cx - hx); vr, _, dr = bicubic_interpolate(data, cy, cx + hx)
        dx = (dl - dr) == 0 ? zero(T) : -(vl - vr) / (dl - dr)
        cx += clamp(dx, -hx, hx)
        vb, db, _ = bicubic_interpolate(data, cy - hy, cx); va, da, _ = bicubic_interpolate(data, cy + hy, cx)
        dy = (db - da) == 0 ? zero(T) : -(vb - va) / (db - da)
        cy += clamp(dy, -hy, hy)
        (abs(cx - ox) > 2hx || abs(cy - oy) > 2hy) && return T(NaN), T(NaN)
        abs(dx) < T(1e-7) && abs(dy) < T(1e-7) && break
    end
    return cy, cx
end

"""
    normalize_grid_to_oversampling_area!(data, oversampling; clip_negative::Bool, origin = nothing)

Normalize an empirical ePSF grid in place so that each sub-pixel phase bank (the samples whose offsets from `origin`,
by default the grid's center, agree modulo the oversampling) sums to one, and so the whole grid to
`oversampling[1] * oversampling[2]`, the `ImagePSF` convention for a unit-flux star. Every phase bank of an ePSF has
the same sum: a star at any sub-pixel position puts its whole flux on the pixels (the pixel response's transform
vanishes at every nonzero integer frequency). When `clip_negative` is true, negative cells are set to zero first.
"""
function normalize_grid_to_oversampling_area!(data, oversampling; clip_negative::Bool, origin = nothing)
    T = eltype(data)
    if clip_negative
        for idx in eachindex(data)
            data[idx] = max(zero(T), data[idx])
        end
    end
    s = sum(data)
    if !(isfinite(s) && s > eps(T))
        throw(ArgumentError("empirical PSF stack has non-positive finite sum"))
    end
    sx, sy = oversampling
    oy, ox = origin === nothing ? ((size(data, 1) + 1) / 2, (size(data, 2) + 1) / 2) : (origin.y, origin.x)
    bank(i, j) = (mod(i - round(Int, oy), sy) + 1, mod(j - round(Int, ox), sx) + 1)
    sums = zeros(T, sy, sx)
    for j in axes(data, 2), i in axes(data, 1); sums[bank(i, j)...] += data[i, j]; end
    all(b -> isfinite(b) && b > eps(T), sums) || throw(ArgumentError("empirical PSF stack has a sub-pixel phase bank with a non-positive sum"))
    for j in axes(data, 2), i in axes(data, 1); data[i, j] /= sums[bank(i, j)...]; end
    return data
end

"""
    stack_epsf_grid(image, stars, state; badmask=nothing)

Run the full ePSF stacking pipeline: project star pixels → robustly combine →
fill holes → optionally smooth → optionally recenter → normalize each sub-pixel phase bank to one.
"""
function stack_epsf_grid(image, stars, state::BuilderState; badmask = nothing)
    cells = project_star_pixels_to_grid(image, stars, state, badmask)
    data = robust_combine_grid_cells(cells, state)
    fill_grid_holes!(data)
    if state.smooth === true || state.smooth === :quartic
        data = smooth_grid_quartic!(data)
    elseif !(state.smooth === false || isnothing(state.smooth))
        throw(ArgumentError("`smooth` must be true, false, `:quartic`, or `nothing`"))
    end
    state.recenter === :none || (data = recenter_grid_to_origin!(data, state.origin, state.oversampling; method = state.recenter))
    normalize_grid_to_oversampling_area!(data, state.oversampling; clip_negative = state.clip_negative, state.origin)
    return data
end

"""
    polish_epsf_grid(data, image, stars, state, passes; badmask=nothing) -> data

Correct a stacked ePSF grid by a perturbation built in `passes` passes of residuals, with the stars' positions,
fluxes, and backgrounds held fixed. Each pass evaluates every star
pixel's residual against the grid plus the current perturbation at the pixel's exact offset, so only the residual, not
the steep profile, is placed approximately. Each grid point then takes the clipped mean of the residuals of the pixels
within half a pixel of it along each axis, one from each star, and the perturbation becomes the smoothed sum of the old
one and that mean, zero beyond 5 px. Only the perturbation is smoothed, and nothing is renormalized between passes.
The phase banks of a stamp-truncated PSF do not have equal sums, so renormalizing them each pass injects a pattern that
repeats every pixel, which the half-pixel gather cannot see and so never corrects. The center and normalization are
reset once at the end.
"""
function polish_epsf_grid(data::AbstractMatrix{T}, image, stars, state::BuilderState{T}, passes::Integer; badmask = nothing) where {T}
    ny, nx = state.shape
    sx, sy = state.oversampling
    ox, oy = state.origin.x, state.origin.y
    ref = data; q = zeros(T, ny, nx)
    for _ in 1:passes
        data = ref .+ q
        r_ = [T[] for _ in 1:(nx * ny)]
        for star in stars
            star.used || continue
            isfinite(star.flux) && star.flux > eps(T) || continue
            for idx in star.pixels
                isnothing(badmask) || !badmask[idx] || continue
                v = image[idx]
                isfinite(v) || continue
                ux = T(ox) + T(sx) * (T(idx[2]) - star.x); uy = T(oy) + T(sy) * (T(idx[1]) - star.y)
                m, _, _ = bicubic_interpolate(data, uy, ux; fill_value = zero(T))
                r = T(v - star.bkg) / star.flux - m
                # the grid points within half a pixel: sx (sy) of them along each axis, the pixel nearest each
                for gx in (floor(Int, ux - T(sx) / 2) + 1):(floor(Int, ux + T(sx) / 2)), gy in (floor(Int, uy - T(sy) / 2) + 1):(floor(Int, uy + T(sy) / 2))
                    1 ≤ gx ≤ nx && 1 ≤ gy ≤ ny || continue
                    push!(r_[gy + (gx - 1) * ny], r)
                end
            end
        end
        Δ = zeros(T, ny, nx)
        Threads.@threads for gx in 1:nx                     # independent cells
            for gy in 1:ny
                k = gy + (gx - 1) * ny
                isempty(r_[k]) || (Δ[gy, gx] = _clipped_mean(r_[k], state.sigma_clip))
            end
        end
        q = q .+ Δ
        (state.smooth === true || state.smooth === :quartic) && (q = smooth_grid_quartic!(q))
        # shortcut: a fixed 5 px suits Roman and HST pixels; scale it with the PSF if other instruments need it
        for gx in 1:nx, gy in 1:ny
            hypot((gy - T(oy)) / sy, (gx - T(ox)) / sx) > 5 && (q[gy, gx] = zero(T))
        end
    end
    data = ref .+ q
    state.recenter === :none || (data = recenter_grid_to_origin!(data, state.origin, state.oversampling; method = state.recenter))
    normalize_grid_to_oversampling_area!(data, state.oversampling; clip_negative = state.clip_negative, state.origin)
    return data
end

# The mean of `r` after clipping at `sigma_clip` times the MAD scale about the median
function _clipped_mean(r::Vector{T}, sigma_clip) where {T}
    (length(r) < 4 || isnothing(sigma_clip)) && return mean(r)
    med = median(r); σ = T(1.4826) * median(abs.(r .- med))
    (isfinite(σ) && σ > eps(T)) || return mean(r)
    keep = abs.(r .- med) .<= T(sigma_clip) * σ
    return mean(r[keep])
end

# ==============================================================================
# Phase: Per-star fitting against the current ePSF
# ==============================================================================

function finite_unmasked_pixels(star, image, badmask, fit_rad)
    pix = CartesianIndex{2}[]
    for idx in star.pixels
        isnothing(badmask) || !badmask[idx] || continue
        isfinite(image[idx]) || continue
        if !isnothing(fit_rad)
            _pixel_wholly_inside(idx[1], idx[2], star.y, star.x, fit_rad) || continue
        end
        push!(pix, idx)
    end
    return pix
end

"""
    fit_star_against_epsf(star, psf, image; kwargs...) -> EmpiricalStar

Fit a single star's centroid, flux, and optionally background against the
current ePSF using LM/IRLS. Returns a new `EmpiricalStar` with updated
parameters. If the fit fails, returns the star with `used=false`.
"""
function fit_star_against_epsf(
        star::EmpiricalStar{T},
        psf::ImagePSF,
        image;
        badmask = nothing,
        reweight = TukeyLoss(),
        star_max_iter::Integer = 100,
        fit_bkg::Bool = false,
        show_trace::Bool = false,
        fit_rad = nothing,
        kwargs...
    ) where {T}

    pix = finite_unmasked_pixels(star, image, badmask, fit_rad)
    nparams = fit_bkg ? 4 : 3
    if length(pix) <= nparams
        return ConstructionBase.setproperties(star, (used = false, converged = false))
    end
    x0 = fit_bkg ? T[star.y, star.x, star.flux, star.bkg] : T[star.y, star.x, star.flux]
    star_bkg = star.bkg  # capture before closure for fixed-bkg mode

    function accum!(A::AbstractMatrix{FT}, b::AbstractVector{FT}, residuals::AbstractVector{FT}, x::AbstractVector{FT}, weights) where {FT}
        fill!(A, zero(FT))
        fill!(b, zero(FT))
        cost = zero(FT)
        model = ImagePSF(
            psf.data; y = x[1], x = x[2], flux = x[3],
            bkg = fit_bkg ? x[4] : star_bkg, origin = psf.origin,
            oversampling = psf.oversampling, fill_value = psf.fill_value
        )
        @inbounds for k in eachindex(pix)
            idx = pix[k]
            w = isnothing(weights) ? one(FT) : FT(weights[k])
            fval, g = evaluate_fg(model, idx)
            r = FT(fval) - FT(image[idx])
            residuals[k] = r
            wr = w * r
            cost = muladd(wr, r, cost)
            for j in 1:nparams
                gj = FT(g[j])
                b[j] = muladd(wr, gj, b[j])
                for i in 1:nparams
                    A[i, j] = muladd(w * FT(g[i]), gj, A[i, j])
                end
            end
        end
        return cost
    end

    problem = LMProblem(x0, length(pix), accum!)
    result = lm_irls(
        problem;
        max_iter = star_max_iter,
        reweight,
        show_trace,
        kwargs...
    )
    p = result.minimizer
    if all(isfinite, p) && p[3] > eps(T)
        return ConstructionBase.setproperties(
            star, (
                y = T(p[1]), x = T(p[2]), flux = T(p[3]),
                bkg = fit_bkg ? T(p[4]) : star.bkg,
                converged = result.converged,
                cost = T(result.minimum),
                used = result.converged,
            )
        )
    else
        return ConstructionBase.setproperties(star, (used = false, converged = false, cost = T(Inf)))
    end
end

# ==============================================================================
# Phase: Iterative ePSF builder
# ==============================================================================

function fit_all_stars(
        stars, psf, image; badmask = nothing, reweight = TukeyLoss(),
        star_max_iter::Integer = 100, fit_bkg::Bool = false, show_trace::Bool = false,
        fit_rad = nothing, kwargs...
    )
    Threads.@threads for k in eachindex(stars)          # independent fits, each to its own slot
        stars[k].used || continue
        stars[k] = fit_star_against_epsf(
            stars[k], psf, image;
            badmask, reweight, star_max_iter, fit_bkg, show_trace, fit_rad, kwargs...
        )
    end
    return stars
end

"""
    remove_centroid_drift(stars, old_centroids) -> stars

Compute the median centroid shift across all surviving stars and subtract it
from each star's centroid. This breaks the global degeneracy between the PSF
shape and the absolute centroid reference frame in the single-image ePSF
building loop.
"""
function remove_centroid_drift(stars, old_centroids)
    T = typeof(stars[1].x)
    dxs = T[]
    dys = T[]
    for k in eachindex(stars)
        stars[k].used || continue
        push!(dxs, stars[k].x - old_centroids[k][1])
        push!(dys, stars[k].y - old_centroids[k][2])
    end
    if !isempty(dxs)
        dx_med = median(dxs)
        dy_med = median(dys)
        for k in eachindex(stars)
            stars[k].used || continue
            stars[k] = ConstructionBase.setproperties(stars[k], (x = stars[k].x - dx_med, y = stars[k].y - dy_med))
        end
    end
    return stars
end

function build_result(stars, psf, iterations)
    T = typeof(stars[1].x)
    return ImagePSFBuildResult(
        psf,
        T[s.y for s in stars],
        T[s.x for s in stars],
        T[s.flux for s in stars],
        T[s.bkg for s in stars],
        BitVector(s.used for s in stars),
        BitVector(s.converged for s in stars),
        iterations,
        T[s.cost for s in stars],
    )
end

"""
    build_epsf(image, stars; kwargs...) -> (psf, result)

Build a single empirical ePSF from per-star cutouts, after the iterative method of Anderson & King (2000)
([Anderson2000](@cite)), stacking the normalized samples themselves rather than their residuals.

The algorithm:
1. Projects normalized star pixels onto an oversampled grid (each pixel's nearest cell).
2. Robustly combines samples (sigma-clipped median), fills holes, optionally
   smooths and recenters, then normalizes each sub-pixel phase bank to one.
3. Fits each star's centroid and flux against the current ePSF using LM/IRLS.
4. Removes the median centroid drift to break the PSF/centroid degeneracy.
5. Restacks the ePSF grid from the updated star parameters.
6. Repeats 3–5 until centroid shifts fall below `centroid_tol`.

`recenter` sets where the ePSF's center is, which is where the positions measured with it place a star
([`recenter_grid_to_origin!`](@ref)). `:centroid`, the default, centers on the grid's center of light, wings included,
as photutils' builder does. `:equal_split` centers on the core: a star on the edge between two neighboring pixels,
halfway between their centers, puts equal flux in each of them, along each axis. `false` does not recenter (`true` is
`:centroid`).

`stack` sets how each cell combines its samples. `:nearest`, the default, takes their clipped median. `:local_linear`
fits a value and a slope to them by their offsets within the cell, which removes most of the error of placing each
sample at its cell's center ([`robust_combine_grid_cells`](@ref CrowdPhot.PSF.robust_combine_grid_cells)). The fit
needs at least 8 samples in a cell, so about 8 stars for each sub-pixel phase (8 × 16 at oversampling 4); a cell with
fewer takes the median.

`polish = n` corrects the final stack by `n` passes of residuals with the stars held, after Anderson's PSF perturbation
([`polish_epsf_grid`](@ref CrowdPhot.PSF.polish_epsf_grid)); 9 passes are typical, and 0, the default, skips it. In
our tests on simulated and real Roman images, `stack = :local_linear` with `polish = 9` gave the most accurate ePSFs.
"""
function build_epsf(
        image::AbstractMatrix,
        stars::Vector{EmpiricalStar{T}};
        oversampling = 1,
        psf_radius = nothing,
        fit_rad = nothing,
        maxiters::Integer = 6,
        centroid_tol::Real = 1.0e-3,
        sigma_clip = 4.0,
        sample_clip = 2.0,
        smooth = true,
        recenter::Union{Bool, Symbol} = :centroid,
        stack::Symbol = :nearest,
        polish::Integer = 0,
        anchor_centroids::Bool = true,
        clip_negative::Bool = true,
        fill_value = 0,
        badmask = nothing,
        fit_bkg::Bool = false,
        reweight = TukeyLoss(),
        star_max_iter::Integer = 100,
        show_trace::Bool = false,
        kwargs...
    ) where {T}
    if !isnothing(badmask)
        size(badmask) == size(image) ||
            throw(ArgumentError("`badmask` must have the same size as `image`"))
    end
    state = BuilderState(
        oversampling, psf_radius, stars;
        sigma_clip, sample_clip, smooth, recenter,
        clip_negative, anchor_centroids, fill_value, stack
    )

    # Phase 1: Initial ePSF stack from current star estimates.
    data = stack_epsf_grid(image, stars, state; badmask)
    psf = ImagePSF(
        data; origin = state.origin, oversampling = state.oversampling,
        fill_value = state.fill_value
    )

    # Phase 2–N: Iteratively refit stars and restack.
    iterations = 0
    for iter in 1:maxiters
        iterations = iter
        old_centroids = [(s.x, s.y) for s in stars]
        stars = fit_all_stars(
            stars, psf, image;
            badmask, reweight, star_max_iter, fit_bkg, show_trace, fit_rad, kwargs...
        )
        # Capture fitted centroids before anchoring so the convergence
        # check reflects the actual fit improvement, not the anchoring step.
        fitted_centroids = [(s.x, s.y) for s in stars]
        if anchor_centroids
            stars = remove_centroid_drift(stars, old_centroids)
        end
        count(s -> s.used, stars) ≥ 2 ||
            throw(ArgumentError("too few stars survived empirical PSF fitting"))
        data = stack_epsf_grid(image, stars, state; badmask)
        psf = ImagePSF(
            data; origin = state.origin, oversampling = state.oversampling,
            fill_value = state.fill_value
        )
        # Convergence uses pre-anchoring shifts so the loop does not
        # exit before the ePSF has a chance to improve.
        max_shift = zero(T)
        for k in eachindex(stars)
            stars[k].used || continue
            max_shift = max(
                max_shift, hypot(
                    fitted_centroids[k][1] - old_centroids[k][1],
                    fitted_centroids[k][2] - old_centroids[k][2],
                )
            )
        end
        max_shift ≤ T(centroid_tol) && break
    end
    # Polish: refit the stars against the stack, correct it by a perturbation with the stars held, then refit the stars
    # so the result's positions match the returned ePSF. One round: repeating it with refit stars diverged in tests (the
    # stars and the perturbation trade along the per-phase degeneracy, and the noise in the perturbation accumulates).
    if polish > 0
        stars = fit_all_stars(stars, psf, image; badmask, reweight, star_max_iter, fit_bkg, show_trace, fit_rad, kwargs...)
        data = polish_epsf_grid(data, image, stars, state, polish; badmask)
        psf = ImagePSF(data; origin = state.origin, oversampling = state.oversampling, fill_value = state.fill_value)
        stars = fit_all_stars(stars, psf, image; badmask, reweight, star_max_iter, fit_bkg, show_trace, fit_rad, kwargs...)
    end
    return psf, build_result(stars, psf, iterations)
end

# ==============================================================================
# Public API
# ==============================================================================

"""
    fit_psf(ImagePSF, image, y, x; psf_rad, fit_rad=psf_rad, local_bkg=true, kwargs...) -> (psf, result)

Build a single empirical ePSF from stars in `image`, starting from initial
detector-pixel coordinates `y` and `x`. `kwargs` are passed to the ePSF builder
`build_epsf`.

`psf_rad` controls the cutout extent (±`psf_rad` around each star center);
all pixels in the cutout are used for ePSF construction.  `fit_rad` controls
the circular aperture (pixel-wholly-inside test) used when fitting each star's
centroid and flux against the current ePSF; defaults to `psf_rad`.

Each cell of the oversampled grid is a sigma-clipped median of the stars'
flux-normalized samples, so every star has one vote whatever its S/N (as in
[Anderson2000](@cite)): bright stars cannot dominate, and stars whose profiles
depend on their brightness (brighter-fatter, non-linearity) weigh no more than
the rest.  Without S/N weighting, faint stars add noise without adding much information;
give only stars well above the noise (on simulated images, S/N above about 100
gave an ePSF within a few percent of the truth, and stars down to S/N 10
doubled its error).

Each star's background is the median of its cutout's edge pixels (at `psf_rad`), held fixed while its position and
flux are fitted.  That edge holds the star's own wings and, in a crowded field, unresolved stars, so the estimate is
too high and the ePSF's wings come out too low (on a crowded Roman image they vanished beyond about 3.5 px, and their
light went into the core).  For an image whose background has already been subtracted, `local_bkg = false` sets each
star's background to 0.  `fit_bkg = true` fits each star's background in its cutout instead, which absorbs part of the
PSF's wings (on simulated images the ePSF then held 75% of the light).
"""
function fit_psf(
        ::Type{ImagePSF}, image::AbstractMatrix, y, x;
        psf_rad::Real,
        fit_rad::Real = psf_rad,
        drop_edge::Bool = true,
        local_bkg::Bool = true,
        badmask = nothing,
        kwargs...
    )
    # the mask applies from the start: a masked pixel in the aperture would otherwise set the initial flux
    badmask === nothing || size(badmask) == size(image) || throw(ArgumentError("`badmask` must have the same size as `image`"))
    stars = extract_stars(image, y, x, psf_rad; drop_edge, rad = fit_rad, local_bkg, badmask)
    return build_epsf(image, stars; psf_radius = psf_rad, fit_rad, badmask, kwargs...)
end

function fit_psf(
        ::Type{ImagePSF}, image::AbstractMatrix, inds;
        x = nothing, y = nothing, psf_rad::Real,
        fit_rad::Real = psf_rad,
        local_bkg::Bool = true,
        badmask = nothing,
        kwargs...
    )
    badmask === nothing || size(badmask) == size(image) || throw(ArgumentError("`badmask` must have the same size as `image`"))
    stars = extract_stars(image, inds; x, y, rad = fit_rad, local_bkg, badmask)
    return build_epsf(image, stars; psf_radius = psf_rad, fit_rad, badmask, kwargs...)
end
