# Shared pipeline for multi-pass photometry.
#
# Iterated background -> detect -> fit -> prune, in the spirit of crowdsource's
# `fit_im`, written as a pipeline of functions that take values and return
# values.  Fitters plug into it through `AbstractMultipassFitter`: the simultaneous one in
# `psf_photometry_simultaneous_multipass.jl` and the sequential one in
# `psf_photometry_sequential_multipass.jl`.  They differ only in `fit_pass` and
# `source_errors`; every other stage lives here.
#
# The organizing principle is dataflow rather than lifetime.  Every stage is a
# function whose output is the next stage's input:
#
#     bkg     = estimate_background_multipass(image, model, pass, o)
#     det     = detect_sources(catalog, disc, bkg, model, pass, o)
#     geom    = stamp_geometry(catalog, w, R_fit, ny, nx)
#     fit     = fit_pass(fitter, data, w, geom, catalog, psf, plan, o, state)
#     catalog = drop!(disc, fit.catalog, keep, reasons, pass)
#
# so the pass body is a straight line and the only mutable things that outlive
# one stage are the two things that accumulate: `disc` (an append-only
# discard log) and `history` (the per-pass reports).
#
# This design eliminates bug classes a mutable struct-based
# implementation would have to mitigate with invariants and comments:
#
#   * No buffer is shared between passes.  Every array `fit_pass` works in is
#     allocated inside `fit_pass`, eliminating the possibility of stale entries
#     being orphaned by an earlier pass over a different source set.
#   * No in-place compaction.  `Catalog` is subset by `catalog[keep]`, after
#     pruning, which copies.
#   * No shared free-parameter plan duplicated into the fit state.  `FitPlan`
#     is built once from `(psf, fixed)` and passed by value.
#
# The cost is allocation: per-source stamps and image-sized work vectors are
# reallocated every pass rather than resized in place.  While theoretically
# sub-optimal, the run is dominated by PSF rendering and gradient evaluation,
# so in practice these re-allocations cost little.

# ==============================================================================
# Result type
# ==============================================================================

"""
    MultiPassPhotResult{T, M, V}

Photometry returned by [`fit_all_stars_multipass`](@ref) and
[`fit_all_stars_simultaneous_multipass`](@ref), as their `phot` field.  All
per-source vectors have the same length, the size of the final catalog, and are
index aligned.  `M` is the element type of `morphology` and `V` its container,
both inferred from the vector passed in.

# Fields

- `y`, `x`: fitted centroid positions.
- `y_err`, `x_err`: 1-sigma centroid errors (`zero(T)` if positions were fixed).
- `flux`: fitted flux.
- `flux_err`: 1-sigma flux error.
- `bkg`: fitted local pedestal on top of the global background model; zero
  unless [`fit_all_stars_multipass`](@ref) was asked to fit one.
- `bkg_err`: 1-sigma pedestal error (`zero(T)` when not fit).
- `n_failed::Int`: sources dropped because they had too few usable pixels or
  non-finite or non-positive parameters.
- `failure_msgs::Vector{String}`: descriptions of the first few such drops.
- `residual::Matrix{T}`: `image - background - model`, with every source's
  pedestal-free model subtracted over its `model_rad` box.
- `morphology::V`: per-source shape measurements, one entry
  per source in catalog order, measured on each source's neighbor-subtracted
  cutout so the moments are not contaminated by its neighbors' light.  Each
  entry is a [`measure_star_shape_ref`](@ref) result with `pixel`,
  `significance` and `flux` merged in; see that function for the fields.

  A `StructArray`, so it indexes as the vector of `NamedTuple`s it reads as
  (`morphology[j].core.compactness_core`) *and* exposes each field as a column
  with no copy (`morphology.core.compactness_core` is a `Vector`).  The nesting
  is unwrapped all the way down, so `morphology.psf_ref.aperture.fwhm.y` is a
  column too.  Use the column form when building tables.

  !!! note
      A run that ends with no sources returns an empty `Vector{NamedTuple}`
      here instead, since there is no measurement from which to infer the
      column types.  Guard with `isempty` before taking columns.

# Goodness-of-fit diagnostics

All are computed after the terminal pass, over each source's fitting box, with
the fit weights: `inv_var` when it was supplied, and the background-only
weights from the RMS map otherwise.  A source with non-positive flux gets `NaN`.

- `chisq::Vector{T}`: final reduced χ² for each source.  Uses squared residuals (L2 norm), so a
  single bad pixel (cosmic ray, hot pixel) can dominate.  Best for catching
  single-pixel excursions.
- `qfit::Vector{T}`: sum of absolute residuals over valid-weight pixels in the
  fitting aperture divided by flux.  Uses L1 norm, so it is robust to single-pixel
  outliers and sensitive to persistent misfit across many pixels (PSF mismatch,
  extended sources).  Same statistic as in
  ``\\texttt{hst1pass}``, see [Anderson2022hst1pass](@citet) page 10.
- `qfit_expected::Vector{T}`: expected `qfit` under the noise model
  ``\\left(\\sqrt{2/\\pi} \\sum \\sigma_i \\,/\\, \\mathrm{F}\\right)``.
  The difference and/or ratio between `qfit` and `qfit_expected` can be used to
  identify stars whose fits are worse than the noise model predicts, though `qfit_z`
  is likely to be more informative.
- `qfit_z::Vector{T}`: noise-standardized excess absolute residual:
  ```math
  q_{\\rm fit,z} =
  \\frac{\\sum |r_i| - \\sqrt{\\frac{2}{\\pi}(1 - p/N)} \\sum \\sigma_i}
  {\\sqrt{(1 - \\frac{2}{\\pi})(1 - p/N) \\sum \\sigma_i^2}},
  \\qquad
  r_i = P_i - s - F\\psi_i .
  ```
  where ``p`` is the number of free parameters and ``N`` is the number of
  valid-weight pixels in the fitting aperture.  The ``\\sqrt{1 - p/N}``
  factors correct for the reduction in residual variance due to fitting:
  with ``p`` parameters estimated from ``N`` data points, each residual's
  variance is reduced by approximately ``(1 - p/N)`` (average leverage
  ``h_{ii} \\approx p/N``).  The expectation of ``|r_i|`` for a half-normal
  scales with the standard deviation, so both the numerator expectation and
  the denominator standard deviation are multiplied by ``\\sqrt{1 - p/N}``.
  Under the null hypothesis, ``q_{\\rm fit,z} \\sim \\mathcal{N}(0,1)`` to
  within ``\\mathcal{O}(p^2/N^2)``.  Large positive values indicate
  structured residuals inconsistent with pure noise.  `NaN` when the aperture
  has no more valid-weight pixels than free parameters.
- `crowding::Vector{T}`: DOLPHOT-like blend-contamination diagnostic:
  ``2.5 \\log_{10}(F_{\\rm dirty} / F_{\\rm clean})`` where ``F_{\\rm clean}``
  is measured on the neighbor-subtracted image and ``F_{\\rm dirty}`` is
  measured on the original image with all neighbors present.  Values near zero
  indicate an isolated source; positive values indicate contamination by
  neighbor light.
- `spread_model::Vector{T}`: SExtractor star/galaxy discriminant:
  ```math
  \\mathrm{spread\\_model} = \\frac{\\boldsymbol{G}^\\mathsf{T} \\mathbf{W} \\boldsymbol{p}}
  {\\boldsymbol{\\phi}^\\mathsf{T} \\mathbf{W} \\boldsymbol{p}}
  - \\frac{\\boldsymbol{\\phi}^\\mathsf{T} \\mathbf{W} \\boldsymbol{G}}
  {\\boldsymbol{\\phi}^\\mathsf{T} \\mathbf{W} \\boldsymbol{\\phi}}
  ```
  where ``\\boldsymbol{p}`` is the neighbor-subtracted background-subtracted image,
  ``\\boldsymbol{\\phi}`` the unit-flux local PSF, ``\\boldsymbol{G}`` the PSF
  convolved with a circular exponential disk of scalelength ``\\rm FWHM/16``,
  and ``\\mathbf{W}`` the fit weights.  Near zero for point sources,
  positive for extended sources, negative for detections sharper than the PSF
  (e.g. cosmic rays).
- `spread_model_err::Vector{T}`: 1-sigma uncertainty on `spread_model` from
  pixel-noise propagation of the weighted estimator.
"""
struct MultiPassPhotResult{T, M <: NamedTuple, V <: AbstractVector{M}}
    y::Vector{T}
    x::Vector{T}
    y_err::Vector{T}
    x_err::Vector{T}
    flux::Vector{T}
    flux_err::Vector{T}
    bkg::Vector{T}
    bkg_err::Vector{T}
    chisq::Vector{T}
    qfit::Vector{T}
    qfit_expected::Vector{T}
    qfit_z::Vector{T}
    crowding::Vector{T}
    spread_model::Vector{T}
    spread_model_err::Vector{T}
    n_failed::Int
    failure_msgs::Vector{String}
    residual::Matrix{T}
    morphology::V
end

# ==============================================================================
# Source catalog seeding
# ==============================================================================

# Shared helper: build the internal params matrix from per-star initial values.
# `overrides` is a NamedTuple mapping field-name → Vector of per-star values
# for the fields we want to set from the source catalog.  Rows for other PSF
# fields are filled from the PSF model defaults and are identical across stars.
function _build_params_matrix(psf, overrides::NamedTuple, T::Type)
    defaults = ConstructionBase.getproperties(psf)
    prop_names = collect(keys(defaults))
    n_params = length(prop_names)
    n_stars = length(first(values(overrides)))
    params = Matrix{T}(undef, n_params, n_stars)
    errors = Matrix{T}(undef, n_params, n_stars)
    for (k, name) in enumerate(prop_names)
        vals = if haskey(overrides, name)
            T.(getfield(overrides, name))
        else
            fill(T(getfield(defaults, name)), n_stars)
        end
        params[k, :] .= vals
        errors[k, :] .= T(NaN)
    end
    return params, errors
end

"""
    _extract_source_catalog(sources::Vector{<:NamedTuple}, psf, T)

Extract initial source parameters from the output of
[`measure_star_shapes`](@ref).  Uses `centroid.y`, `centroid.x`,
`flux` as the initial flux guess; `bkg` defaults to zero.
"""
function _extract_source_catalog(sources::Vector{<:NamedTuple}, psf, ::Type{T}) where {T}
    n = length(sources)
    y  = T[s.centroid.y for s in sources]
    x  = T[s.centroid.x for s in sources]
    flux = T[s.flux for s in sources]
    bkg = zeros(T, n)
    return _build_params_matrix(psf, (; y, x, flux, bkg), T)
end

"""
    _extract_source_catalog(sources::NamedTuple, psf, T)

Extract initial source parameters from a `NamedTuple` with fields `:y` and
`:x` (required).  Optional fields `:flux` (defaults to 1) and `:bkg`
(defaults to 0).
"""
function _extract_source_catalog(sources::NamedTuple, psf, ::Type{T}) where {T}
    n = length(sources.y)
    y  = T.(sources.y)
    x  = T.(sources.x)
    flux = haskey(sources, :flux) ? T.(sources.flux) : fill(T(1), n)
    bkg  = haskey(sources, :bkg)  ? T.(sources.bkg)  : zeros(T, n)
    return _build_params_matrix(psf, (; y, x, flux, bkg), T)
end

"""
    _extract_source_catalog(mf::MatchedFilterResult, psf, T)

Extract initial source parameters from a [`MatchedFilterResult`](@ref).
Uses `Tuple.(peaks)` for pixel-center `(y, x)`, `peak_fluxes` for initial
flux, and zero background.
"""
function _extract_source_catalog(mf::MatchedFilterResult, psf, ::Type{T}) where {T}
    n = length(mf.peaks)
    y  = T[Tuple(p)[1] for p in mf.peaks]
    x  = T[Tuple(p)[2] for p in mf.peaks]
    flux = T.(mf.peak_fluxes)
    bkg = zeros(T, n)
    return _build_params_matrix(psf, (; y, x, flux, bkg), T)
end

# ==============================================================================
# Model radii and rendering
# ==============================================================================

# Morton (Z-order) key of a 2D integer coordinate: interleave the bits of `y`
# and `x` so that sorting by the key visits points along a locality-preserving
# space-filling curve.  Coordinates are image indices (>= 1, well under 2^32).
function _morton2d(y::Integer, x::Integer)
    spread(v::UInt64) = begin
        v &= 0x00000000ffffffff
        v = (v | (v << 16)) & 0x0000ffff0000ffff
        v = (v | (v << 8))  & 0x00ff00ff00ff00ff
        v = (v | (v << 4))  & 0x0f0f0f0f0f0f0f0f
        v = (v | (v << 2))  & 0x3333333333333333
        v = (v | (v << 1))  & 0x5555555555555555
        v
    end
    return spread(UInt64(y)) | (spread(UInt64(x)) << 1)
end

"""
    _model_radii(psf, model_rad, nsigma, R_fit, R_cap, w, flux_init) -> Vector{Int}

Calculates per-source model-stamp half-width.  The
model stamp is the box each star's PSF is rendered/subtracted over (distinct from
the `fit_rad` Jacobian/cost box); making it per-source keeps faint stars cheap
while still subtracting bright stars' wings far enough out that neighbors' cores
are clean (DAOPHOT's FITRAD vs PSFRAD split).

- A scalar `model_rad` returns one value (rounded up, clamped to `[R_fit, R_cap]`)
  for every source.
- `model_rad === :auto`: the half-width is the smallest integer `r` at which the
  source's annular-mean wing surface brightness `flux_init * <SB_PSF(r)>` drops
  below `nsigma * sigma_bg`, where `<SB_PSF>` comes from the PSF's own curve of
  growth and `sigma_bg` is the background noise estimated from the inverse weight
  vector `w`.  Clamped to `[R_fit, R_cap]`.
"""
function _model_radii(psf, model_rad, nsigma, R_fit::Int, R_cap::Int,
                      w::AbstractVector, flux_init::AbstractVector{FT}) where {FT}
    n = length(flux_init)
    n == 0 && return Int[]  # every source was dropped; `_w` below would be empty
    model_rad isa Real &&
        return fill(clamp(round(Int, round(model_rad, RoundUp)), R_fit, R_cap), n)
    sb, thresh = _model_radius_table(psf, nsigma, R_cap, w, FT)
    out = Vector{Int}(undef, n)
    for j in 1:n
        F = max(flux_init[j], zero(FT))
        r = R_fit
        while r < R_cap && F * sb[r] > thresh
            r += 1
        end
        out[j] = r
    end
    return out
end

"""
    _model_radius_table(psf, nsigma, R_cap, w, FT) -> (sb, thresh)

The `:auto` rule of [`_model_radii`](@ref) as data: the unit PSF's annular-mean surface
brightness `sb[r]` for `r in 1:R_cap` and the threshold `nsigma * sigma_bg`.  A source of flux
`F` gets the smallest `r >= R_fit` with `F * sb[r] <= thresh` (or `R_cap`).  Shared with the
joint fitter, which evaluates the rule in a kernel.
"""
function _model_radius_table(psf, nsigma, R_cap::Int, w::AbstractVector, ::Type{FT}) where {FT}
    # Quick, conservative background noise estimate from the inverse weight vector.
    # High w (inverse variance) = low noise so sigma_bg estimate will be low,
    # leading to a conservatively large model_rad estimate.
    step = max(1, length(w) ÷ 65536) # downsample to ~65k for speed, still robust
    _w = w[1:step:end]
    _w = _w[(_w .> 0) .& isfinite.(_w)]
    # A fixed stride can miss every valid pixel on a periodically masked frame,
    # and `quantile` of an empty vector errors.  Rescanning the whole map is the
    # expensive path this stride exists to avoid, so take it only when the cheap
    # sample came up empty.
    isempty(_w) && (_w = w[(w .> 0) .& isfinite.(w)])
    w_val = isempty(_w) ? zero(FT) : FT(quantile(_w, 0.84))
    sigma_bg = w_val > 0 ? FT(sqrt(1 / w_val)) : one(FT)
    unit = ConstructionBase.setproperties(psf,
        (; y = zero(FT), x = zero(FT), flux = one(FT), bkg = zero(FT)))
    cog = curve_of_growth(unit, FT.(1:R_cap))
    ee = cog.flux ./ cog.flux[end]
    sb = Vector{FT}(undef, R_cap)
    prev = zero(FT)
    for r in 1:R_cap
        sb[r] = max((ee[r] - prev) / (FT(π) * (r^2 - (r - 1)^2)), zero(FT))
        prev = ee[r]
    end
    return sb, FT(nsigma) * sigma_bg
end

"""
    _render_model!(model_img, model_template, free_names_val, fixed, θ, p,
                   model_R, anchor_y, anchor_x, ny, nx, live, render_buf, render_scratch)

Render every live star at its current `θ` and scatter-add the result into the
flat image `model_img`.  Each star is rendered over its own `model_R[j]` box
into `render_buf` (sized to the largest such box) by [`PSF.render!`](@ref);
`render_scratch` comes from [`PSF._render_scratch`](@ref) and selects the
render path for `model_template`'s type.

The scatter is a separate plain loop because stamps of different stars alias
the same image pixel.  Off-image pixels are rendered (harmless, the buffer is
scratch) but not scattered.
"""
function _render_model!(
        model_img::AbstractVector{FT}, model_template, free_names_val, fixed,
        θ, p, model_R, anchor_y, anchor_x, ny::Int, nx::Int,
        live, render_buf::AbstractMatrix{FT}, render_scratch
    ) where {FT}
    fill!(model_img, zero(FT))
    return _accum_model!(model_img, model_template, free_names_val, fixed, θ, p, model_R,
        anchor_y, anchor_x, ny, nx, live, render_buf, render_scratch, one(FT))
end

"""
    _accum_model!(model_img, model_template, free_names_val, fixed, θ, p, model_R,
                  anchor_y, anchor_x, ny, nx, live, render_buf, render_scratch, coef)

The accumulating half of [`_render_model!`](@ref): add `coef` times each `live`
source's render into `model_img` *without* clearing it first.  `coef = -1`
removes a subset of sources from a model that is already rendered, which costs
`O(n_subset * model_R^2)` instead of the `O(n_active * model_R^2)` of a full
re-render, used by `subtract_sources!`.
"""
function _accum_model!(
        model_img::AbstractVector{FT}, model_template, free_names_val, fixed,
        θ, p, model_R, anchor_y, anchor_x, ny::Int, nx::Int,
        live, render_buf::AbstractMatrix{FT}, render_scratch, coef::FT
    ) where {FT}
    n_active = length(anchor_y)
    @inbounds for a in 0:(n_active - 1)
        live[a + 1] || continue
        base = a * p
        m = PSF.model_from_vector(model_template, free_names_val, view(θ, base + 1:base + p), fixed)
        ay = anchor_y[a + 1]
        ax = anchor_x[a + 1]
        R = model_R[a + 1]
        S = 2R + 1
        PSF.render!(render_buf, m, (ay - R):(ay + R), (ax - R):(ax + R), render_scratch)
        for jj in 1:S, ii in 1:S
            gy = ay - R + ii - 1
            gx = ax - R + jj - 1
            (1 <= gy <= ny) & (1 <= gx <= nx) || continue
            model_img[gy + (gx - 1) * ny] += coef * render_buf[ii, jj]
        end
    end
    return model_img
end

function _cost!(model_img, data, w, union_pix)
    cost = zero(eltype(data))
    @inbounds for q in union_pix
        r = model_img[q] - data[q]
        cost += w[q] * r * r
    end
    return cost
end

# ==============================================================================
# Separation grid
# ==============================================================================

"""
    _SepGrid{T}(sep, ys, xs)
    _sep_grid(T, sep, ys, xs)

Uniform-bucket spatial index answering "is there a point within `sep` of this
position?" Used within the multi-pass loop for detection dedup against
live and discarded positions, mutual dedup within a batch of new peaks, and the
close-pair prune.

The constructor returns an *empty* grid sized for the coordinates it is given;
points are added with `_insert!`, which is what the greedy "accept this
one, then reject anything too close to it" passes require.  `_sep_grid` builds
a `_SepGrid` calls `insert!` for each (y, x) pair.
Sizing from the coordinates rather than from the
image keeps the grid independent of any frame, so every call site can build one
from the vectors it already has.

A KD-tree would be the general tool, but every query here is a fixed-radius
neighbor test in two dimensions at roughly uniform density -- the uniform grid's
best case -- and a KD-tree cannot be built incrementally, which the greedy passes
need.

# Cell size

`cell` is the larger of two floors:

- `sep`, below which the 3x3 scan would stop covering the query radius; and
- the mean nearest-neighbor spacing `sqrt(area / 4n)`, below which the grid
  would be almost entirely empty cells.

The second floor is what bounds the memory.  Sized at `sep` alone, a
`sep = 0.05` grid over a 4000^2 frame would be 6.4e9 cells (25 GB); the spacing
floor holds `head` at `4 * _SEPGRID_CELLS_PER_POINT` bytes per point for *any*
`sep`.  It is also faster when the catalog is sparser than `sep`, since the
candidate count per query is already near zero and only the grid overhead
changes.

# Fields

- `sep2`: `sep^2`, the distance test applied to every candidate.
- `inv_cell`: `1 / cell`.
- `ncy`, `ncx`: grid dimensions.
- `head`: `ncy x ncx` (flattened) index of the first point in each cell, `0` if
  empty.
- `next`: per point, the next point in the same cell, `0` at the end.  Together
  with `head` this is an intrusive singly-linked list per cell -- no hashing and
  no per-cell allocation, measured ~5x faster and ~4x smaller than the
  `Dict`-of-vectors it replaced, whose cell occupancy is near 1 at whole-frame
  source counts (one vector allocated per source, ~10 tuple hashes per query).
- `y`, `x`: inserted coordinates, in insertion order.

!!! note
    Cell indices are clamped into range, so points and queries outside the
    coordinate extent need no bounds check.  That is exact, not an
    approximation, because `cell >= sep` means an in-range query can only be within
    `sep` of an out-of-range point while it sits in the first cell or two, and
    clamping moves such a point inwards by exactly one cell -- which the 3x3 window
    absorbs.  The `sep2` test still runs on every candidate, so a distant
    out-of-range point folded into an edge cell is rejected as it would be
    anywhere else.

Non-finite coordinates are never inserted and never match.
"""
struct _SepGrid{T}
    sep2::T
    inv_cell::T
    ncy::Int
    ncx::Int
    head::Vector{Int32}
    next::Vector{Int32}
    y::Vector{T}
    x::Vector{T}
end

# Cells per point once the catalog is sparser than `sep`.  Sets both the
# expected candidates per 3x3 query (9 / this) and `head`'s footprint
# (4 bytes * this, per point).
const _SEPGRID_CELLS_PER_POINT = 4

function _SepGrid{T}(sep::Real, ys, xs) where {T}
    n = 0
    ymax = one(T)
    xmax = one(T)
    for i in eachindex(ys, xs)
        (isfinite(ys[i]) && isfinite(xs[i])) || continue
        n += 1
        ymax = max(ymax, T(ys[i]))
        xmax = max(xmax, T(xs[i]))
    end
    cell = max(T(sep), sqrt(ymax * xmax / T(_SEPGRID_CELLS_PER_POINT * max(n, 1))))
    ncy = ceil(Int, ymax / cell) + 1
    ncx = ceil(Int, xmax / cell) + 1
    g = _SepGrid{T}(T(sep)^2, inv(cell), ncy, ncx, zeros(Int32, ncy * ncx), Int32[], T[], T[])
    sizehint!(g.next, n)
    sizehint!(g.y, n)
    sizehint!(g.x, n)
    return g
end

@inline function _cell(g::_SepGrid, y, x)
    cy = clamp(floor(Int, y * g.inv_cell) + 1, 1, g.ncy)
    cx = clamp(floor(Int, x * g.inv_cell) + 1, 1, g.ncx)
    return (cy, cx)
end

function _insert!(g::_SepGrid{T}, y, x) where {T}
    (isfinite(y) && isfinite(x)) || return g
    push!(g.y, T(y))
    push!(g.x, T(x))
    cy, cx = _cell(g, y, x)
    c = cy + (cx - 1) * g.ncy
    @inbounds push!(g.next, g.head[c])
    @inbounds g.head[c] = Int32(length(g.y))
    return g
end

function _has_neighbor(g::_SepGrid, y, x)
    (isfinite(y) && isfinite(x)) || return false
    cy, cx = _cell(g, y, x)
    @inbounds for dx in -1:1, dy in -1:1
        a = cy + dy
        b = cx + dx
        (1 <= a <= g.ncy && 1 <= b <= g.ncx) || continue
        i = g.head[a + (b - 1) * g.ncy]
        while i != 0
            ((g.y[i] - y)^2 + (g.x[i] - x)^2) <= g.sep2 && return true
            i = g.next[i]
        end
    end
    return false
end

function _sep_grid(::Type{T}, sep::Real, ys, xs) where {T}
    g = _SepGrid{T}(sep, ys, xs)
    for i in eachindex(ys, xs)
        _insert!(g, ys[i], xs[i])
    end
    return g
end



# ==============================================================================
# Catalog
# ==============================================================================

"""
    Catalog{T}

The evolving source list.  Seven parallel vectors and nothing else: no discard
memory (that is `Discards`) and no methods that mutate it in place.

Subsetting is `catalog[keep]`, which copies.  This functional design means
a prune produces a *new* catalog rather than compacting one in place.

# Fields

- `y`, `x`, `flux`: current parameter estimates.
- `bkg`: current local pedestal, fit per source over its fitting box on top of
  the global background.  Always zero unless the fitter fits it (only
  [`fit_all_stars_multipass`](@ref) can); never part of the rendered model.
- `flux_snr`: signed significance `flux * sqrt(H_ff)`, with `H_ff` the flux
  diagonal entry of the source's Hessian, from the last linearization's stamp
  fill and flux from after its step,
  which is what [`prune_mask`](@ref) cuts on.  `NaN` until a fit
  has run.  Deliberately not `flux / flux_err`: it uses only the Hessian's flux
  diagonal entry rather than the inverted per-source block, so it ignores the
  flux-position covariance and runs optimistic.
- `pass`: pass on which each source was detected (`0` for warm-start sources).
- `damping`: the LM damping factor each source's last fit ended at, `NaN` before
  its first fit.  Only [`fit_all_stars_multipass`](@ref) uses it, as the next
  fit's starting damping (see there).

The five-argument constructor `Catalog{T}(y, x, flux, flux_snr, pass)` starts
every `bkg` at zero and every `damping` at `NaN`.
"""
struct Catalog{T}
    y::Vector{T}
    x::Vector{T}
    flux::Vector{T}
    flux_snr::Vector{T}
    pass::Vector{Int}
    bkg::Vector{T}
    damping::Vector{T}
end

Catalog{T}(y, x, flux, flux_snr, pass) where {T} =
    Catalog{T}(y, x, flux, flux_snr, pass, zeros(T, length(y)), fill(T(NaN), length(y)))
Catalog{T}() where {T} = Catalog{T}(T[], T[], T[], T[], Int[])

Base.length(catalog::Catalog) = length(catalog.y)
Base.isempty(catalog::Catalog) = isempty(catalog.y)

Base.getindex(catalog::Catalog{T}, I) where {T} = Catalog{T}(catalog.y[I], catalog.x[I],
    catalog.flux[I], catalog.flux_snr[I], catalog.pass[I], catalog.bkg[I], catalog.damping[I])

"""
    Catalog{T}(sources, psf) → Catalog{T}

Seed a catalog from any format `_extract_source_catalog` accepts, or
return an empty one for `sources === nothing`.  The detection pass is recorded
as `0`.  A row with a non-finite position is rejected with a warning, since the
caller would otherwise see a shorter catalog with no explanation.
"""
function Catalog{T}(sources, psf) where {T}
    sources === nothing && return Catalog{T}()
    params, _ = _extract_source_catalog(sources, psf, T)
    prop_names = collect(keys(ConstructionBase.getproperties(psf)))
    ry, rx, rf = findfirst(==(:y), prop_names), findfirst(==(:x), prop_names), findfirst(==(:flux), prop_names)
    (ry === nothing || rx === nothing || rf === nothing) &&
        throw(ArgumentError("PSF model must have `y`, `x` and `flux` fields"))
    a = append_sources(Catalog{T}(), view(params, ry, :), view(params, rx, :),
                       view(params, rf, :), 0)
    n_input = size(params, 2)
    a.n_added == n_input ||
        @warn "$(n_input - a.n_added) of $n_input supplied sources have non-finite " *
              "positions and were rejected"
    return a.catalog
end

"""
    Discards{T}

Append-only log of sources removed from the catalog: where they were, on which
pass, and why (`:snr`, `:close`, `:no_pixels`, `:nonfinite`).

Detection reads it so a discarded position is not re-detected forever, and the
final result reads it for `n_failed` / `failure_msgs`.  It is the one piece of
per-run state that genuinely accumulates, so it is the one thing here that is
mutated in place.

"Rejected" and "discarded" are not interchangeable: a *peak* is rejected when a
detection pass declines to add it; a *source* is discarded when it leaves the
catalog.  Landing on a discarded position is one of the reasons a peak is
rejected, so overloading one word made the trace unreadable.
"""
struct Discards{T}
    y::Vector{T}
    x::Vector{T}
    pass::Vector{Int}
    reason::Vector{Symbol}
end

Discards{T}() where {T} = Discards{T}(T[], T[], Int[], Symbol[])
Base.length(d::Discards) = length(d.y)

"""
    drop!(disc, catalog, keep, reason, pass) → Catalog

Remove the sources where `keep` is `false` from `catalog`, logging each one on
`disc` with `pass` and its reason, and return a new catalog with only the kept sources.

`reason` is either a single `Symbol` for the whole drop or a vector indexed like
`keep` (read only where `keep` is `false`).

This is the *only* way a source leaves the catalog, which is what keeps the
discard log complete.
"""
function drop!(disc::Discards, catalog::Catalog, keep::AbstractVector{Bool}, reason, pass::Integer)
    length(keep) == length(catalog) ||
        throw(ArgumentError("keep mask length $(length(keep)) != catalog length $(length(catalog))"))
    all(keep) && return catalog
    @inbounds for j in eachindex(keep)
        keep[j] && continue
        push!(disc.y, catalog.y[j])
        push!(disc.x, catalog.x[j])
        push!(disc.pass, Int(pass))
        push!(disc.reason, reason isa Symbol ? reason : reason[j])
    end
    return catalog[keep]
end

# Morton key of the rounded anchor.  Clamped at 1 only for the key: a source
# that has drifted off the top/left edge would otherwise fail `UInt64(::Int)`.
# Such sources are dropped as `:no_pixels` by `stamp_geometry`, but the sort
# runs first.
_anchor_key2(y, x) = _morton2d(max(1, isfinite(y) ? round(Int, y) : 1),
                               max(1, isfinite(x) ? round(Int, x) : 1))

"""
    sort_morton(catalog) → Catalog

Reorder the catalog into Morton (Z-order) order of the rounded `(y, x)` anchor.
Returns a new catalog, does not modify the original.

This is a cache-locality heuristic for the scatter/gather in
[`apply_J!`](@ref) / [`apply_JT!`](@ref), which the Krylov solve issues 20-40
times per pass, so the sort costs about 1% of the work it accelerates.
"""
function sort_morton(catalog::Catalog)
    length(catalog) > 1 || return catalog
    keys_ = [_anchor_key2(catalog.y[j], catalog.x[j]) for j in eachindex(catalog.y)]
    return catalog[sortperm(keys_)]
end

"""
    append_sources(catalog, y, x, flux, pass; min_separation = 0)
        → (; catalog, n_added)

Append sources to catalog, then re-sort into Morton order.

`min_separation` deduplicates *within the incoming batch* only (greedy, in the
order given).  Deduplication against the existing catalog and against discarded
positions is done in `detect_sources`, because it reports the two
rejection reasons separately.  Non-finite positions are always rejected.
"""
function append_sources(catalog::Catalog{T}, y, x, flux, pass::Integer;
                        min_separation::Real = 0) where {T}
    grid = min_separation > 0 ? _SepGrid{T}(min_separation, y, x) : nothing
    ys, xs, fs = T[], T[], T[]
    for i in eachindex(y, x, flux)
        yi, xi = T(y[i]), T(x[i])
        (isfinite(yi) && isfinite(xi)) || continue
        if grid !== nothing
            _has_neighbor(grid, yi, xi) && continue
            _insert!(grid, yi, xi)
        end
        push!(ys, yi)
        push!(xs, xi)
        push!(fs, T(flux[i]))
    end
    n_added = length(ys)
    n_added == 0 && return (; catalog, n_added)
    nan = fill(T(NaN), n_added)
    out = Catalog{T}(vcat(catalog.y, ys), vcat(catalog.x, xs), vcat(catalog.flux, fs),
                     vcat(catalog.flux_snr, nan), vcat(catalog.pass, fill(Int(pass), n_added)),
                     vcat(catalog.bkg, zeros(T, n_added)), vcat(catalog.damping, nan))
    return (; catalog = sort_morton(out), n_added)
end



# ==============================================================================
# Bookkeeping: Free-parameter plan
# ==============================================================================

"""
    FitPlan(psf, fixed) -> FitPlan

The free-parameter plan, resolved once from the PSF's property order and the
`fixed` NamedTuple and then passed by value to everything that needs it.

It describes the *rendered* model, which is `(y, x, flux)` with `bkg` pinned to
zero for both fitters.  A local pedestal fit by
[`fit_all_stars_multipass`](@ref) is not part of it; that fitter carries the
flag itself, and the pedestal never enters `theta` or the model image.

Holding it in one place is what keeps the property-order convention -- gradients
follow the PSF struct's own field order, `y` before `x` -- from being restated
at each site that indexes a gradient or a `theta` slice.

# Fields

- `free_names`: the free parameters, in PSF property order.  Always a subset of
  `(:y, :x, :flux)` here; `flux` is required.
- `free_names_val`: `Val(free_names)`, for [`PSF.model_from_vector`](@ref).
- `p`: parameters per source, `length(free_names)`; the `theta` stride.
- `grad_col[k]`: which gradient component free parameter `k` reads, `1` = `dy`,
  `2` = `dx`, `3` = `dflux`.
- `k_y`, `k_x`, `k_flux`: index of each parameter within a source's `theta`
  slice (`nothing` when fixed).
- `row_y`, `row_x`, `row_flux`, `row_bkg`: index of each parameter within the
  PSF's *full* property tuple, which is what `evaluate_fg`'s gradient is
  indexed by.
- `fixed`: the fixed-parameter NamedTuple, with `bkg` pinned to zero.
"""
struct FitPlan{FN, F <: NamedTuple}
    free_names::Vector{Symbol}
    free_names_val::Val{FN}
    p::Int
    grad_col::Vector{Int}
    k_y::Union{Nothing, Int}
    k_x::Union{Nothing, Int}
    k_flux::Int
    row_y::Int
    row_x::Int
    row_flux::Int
    row_bkg::Union{Nothing, Int}
    fixed::F
end

function FitPlan(psf, fixed::NamedTuple)
    free_names, free_idx, _ = PSF.free_params(psf, fixed)
    isempty(free_idx) && throw(ArgumentError("all model parameters are fixed; nothing to fit"))
    offenders = setdiff(free_names, (:y, :x, :flux))
    isempty(offenders) || throw(ArgumentError(
        "each multi-pass fitter fits only (y, x, flux) per star, plus an optional local " *
        "`bkg` in `fit_all_stars_multipass`; got free parameters $(offenders). " *
        "Fix all shape parameters."))

    prop_names = collect(keys(ConstructionBase.getproperties(psf)))
    row_y = findfirst(==(:y), prop_names)
    row_x = findfirst(==(:x), prop_names)
    row_flux = findfirst(==(:flux), prop_names)
    row_y === nothing && throw(ArgumentError("PSF model has no `y` field"))
    row_x === nothing && throw(ArgumentError("PSF model has no `x` field"))
    row_flux === nothing && throw(ArgumentError("PSF model has no `flux` field"))

    p = length(free_idx)
    grad_col = [nm === :y ? 1 : (nm === :x ? 2 : 3) for nm in free_names]
    k_flux = findfirst(==(3), grad_col)
    k_flux === nothing && throw(ArgumentError(
        "`flux` must be free: the multi-pass loop prunes on flux significance"))
    return FitPlan(collect(Symbol, free_names), Val(Tuple(free_names)), p, grad_col,
        findfirst(==(1), grad_col), findfirst(==(2), grad_col), k_flux,
        row_y, row_x, row_flux, findfirst(==(:bkg), prop_names), fixed)
end

"""
    theta_from_catalog(catalog, plan) -> Vector

Flatten the catalog into the fit's parameter vector, `p` entries per source in
`plan.free_names` order.
"""
function theta_from_catalog(catalog::Catalog{FT}, plan::FitPlan) where {FT}
    p = plan.p
    theta = Vector{FT}(undef, p * length(catalog))
    @inbounds for j in eachindex(catalog.y), k in 1:p
        nm = plan.free_names[k]
        theta[(j - 1) * p + k] = nm === :y ? catalog.y[j] : (nm === :x ? catalog.x[j] : catalog.flux[j])
    end
    return theta
end

# ==============================================================================
# Background
# ==============================================================================

"""
    estimate_background_multipass(image, model, pass, o) -> NamedTuple

Estimate the background level, RMS, weight maps, and detection residual for one
pass, from `image - model`.

When the level and RMS meshes are the same size (every fine pass under the
defaults), one `Background2D` call gives both maps; otherwise each comes from its
own call.  Both take the RMS about the `bkg_estimator` location.  The coarse →
fine level schedule (`pass <= coarse_passes`
uses the coarse mesh) lives here, so it is one branch in one function rather
than a condition threaded through the pass body.

# Returns

- `background`, `rms`: full-resolution level and RMS maps.
- `detect_inv_var`: `1 / rms^2`, zeroed wherever `o.fixed_inv_var` is zero,
  negative or non-finite.  Background-only and smooth; never source-inclusive.
- `fit_inv_var`: the LM weights, `o.fixed_inv_var` when supplied and
  `detect_inv_var` otherwise (the same array, not a copy -- nothing writes to
  it).
- `resid`: `image - background - model`, the detection image.
- `coarse`, `box`: which level mesh this pass used.
"""
function estimate_background_multipass(image::AbstractMatrix, model::AbstractMatrix{FT},
        pass::Integer, o) where {FT}
    work = @. FT(image) - model
    coarse = pass <= o.bkg_coarse_passes
    box = coarse ? o.bkg_box_size_coarse : o.bkg_box_size
    common = merge((; mask = o.bkg_mask, coverage_mask = o.coverage_mask), o.bkg_kws)
    level = Background2D(work, box; estimator = o.bkg_estimator, rms_estimator = o.bkg_rms_estimator, common...)
    # One mesh serves both maps when the scales agree, which is every fine pass by default.
    rms = if o.bkg_rms_box_size == box
        level.background_rms
    else
        Background2D(work, o.bkg_rms_box_size; estimator = o.bkg_estimator,
            rms_estimator = o.bkg_rms_estimator, common...).background_rms
    end
    background = level.background

    fx = o.fixed_inv_var
    detect_inv_var = Matrix{FT}(undef, size(background))
    @inbounds for i in eachindex(detect_inv_var)
        r = rms[i]
        iv = (isfinite(r) && r > 0) ? inv(r * r) : zero(FT)
        # The `inv_var` contract: a zero weight excludes the pixel from detection
        # as well as from the fit.  Without this a DQ-flagged or saturated pixel
        # could raise a detection that is then pruned, permanently blinding that
        # position through the discard log.
        if fx !== nothing
            wv = fx[i]
            (isfinite(wv) && wv > 0) || (iv = zero(FT))
        end
        detect_inv_var[i] = iv
    end
    # `work` has served its purpose and `Background2D` returns freshly upsampled
    # maps rather than views of its input, so it can become the residual.  The
    # subtraction is re-done from `image` rather than as `work - background`:
    # the two associate differently in floating point, and matching the order
    # keeps the detection stream identical to a full re-derivation.
    resid = work
    @. resid = FT(image) - background - model
    return (; background, rms, detect_inv_var,
              fit_inv_var = fx === nothing ? detect_inv_var : fx, resid, coarse, box)
end

"""
    pass_weights(image, bkg, FT) -> (data, w)

The background-subtracted data vector and the weight vector the LM fit sees,
both flat and length `npix`.  A non-finite datum is zeroed and given zero
weight, which is the same "ignore this pixel" convention `inv_var` already uses.
"""
function pass_weights(image::AbstractMatrix, bkg, ::Type{FT}) where {FT}
    npix = length(image)
    data = Vector{FT}(undef, npix)
    w = Vector{FT}(undef, npix)
    @inbounds for i in 1:npix
        d = FT(image[i]) - bkg.background[i]
        wv = bkg.fit_inv_var[i]
        wv = (isfinite(wv) && wv > 0) ? FT(wv) : zero(FT)
        if !isfinite(d)
            d = zero(FT)
            wv = zero(FT)
        end
        data[i] = d
        w[i] = wv
    end
    return data, w
end


# The window shared by the seeding and finalization moment measurements, built
# from `o.psf_fwhm`.  `GaussianWindow` throws on a non-finite or non-positive
# FWHM, so a PSF with no usable width falls back to a unit-FWHM taper and the
# moments still evaluate.
_morph_window(psf_fwhm::T) where {T} =
    isfinite(psf_fwhm) && psf_fwhm > 0 ? GaussianWindow(psf_fwhm) : GaussianWindow(one(T))

# ==============================================================================
# Detection
# ==============================================================================

"""
    detect_sources(catalog, disc, bkg, model, pass, o) -> NamedTuple

Correlate the residual, optionally gate against the rendered model, reject peaks
that land on a catalog source or a discarded position, seed the survivors with
[`measure_star_shapes`](@ref), and append them.

Rejection of peaks that land on a catalog source means that only newly detected
sources are seeded: existing sources already have better parameters
from the fit, and the full morphology pass runs once at the end.  The cutouts
come from the residual, where a new source's flux is still present.

Returns the new catalog plus every counter the pass report wants
(`n_peaks`, `n_blend_rejected`, `n_dup_catalog`, `n_dup_discarded`, `n_new`) and
the `MatchedFilterResult`.
"""
function detect_sources(catalog::Catalog{FT}, disc::Discards{FT}, bkg, model,
                        pass::Integer, o) where {FT}
    # Run detection on *current residual image*
    mfr = matched_filter(bkg.resid, o.kernel; inv_var = bkg.detect_inv_var,
                         normalize_zerosum = o.normalize_zerosum, sigma = o.detect_sigma)
    surv = collect(eachindex(mfr.peaks))
    n_peaks = length(surv)
    n_blend_rejected = 0
    n_dup_catalog = 0
    n_dup_discarded = 0

    # The model threshold gate can change per pass, and a `nothing` threshold
    # means no gate on this pass.  Neither
    # knob is a master switch, so "strict early, none afterwards"
    # (the standard configuration) is easily expressible.
    thr = pass <= o.blend_passes ? o.blend_threshold_initial : o.blend_threshold
    if thr !== nothing && !isempty(surv)
        # `peak_fluxes` is the amplitude `a` such that `source ~ a * kernel`,
        # so the detected source's peak pixel is `a * maximum(kernel)`, in the
        # same units as `model`.  Clamping at zero keeps the gate monotone in
        # `thr` if a source fits to negative flux.
        amp = FT(maximum(o.kernel))
        keep = [amp * mfr.peak_fluxes[i] > thr * max(model[mfr.peaks[i]], zero(FT))
                for i in surv]
        n_blend_rejected = count(!, keep)
        surv = surv[keep]
    end

    # Deduplication: remove newly detected sources that are too close to existing catalog sources or discarded positions.
    sep = o.min_separation
    if sep > 0 && !isempty(surv)
        py = [FT(Tuple(mfr.peaks[i])[1]) for i in surv]
        px = [FT(Tuple(mfr.peaks[i])[2]) for i in surv]
        gl = _sep_grid(FT, sep, catalog.y, catalog.x)
        keep = [!_has_neighbor(gl, py[a], px[a]) for a in eachindex(surv)]
        n_dup_catalog = count(!, keep)
        surv, py, px = surv[keep], py[keep], px[keep]
        if !isempty(surv)
            gd = _sep_grid(FT, sep, disc.y, disc.x)
            keep = [!_has_neighbor(gd, py[a], px[a]) for a in eachindex(surv)]
            n_dup_discarded = count(!, keep)
            surv = surv[keep]
        end
    end

    isempty(surv) && return (; catalog, mfr, n_peaks, n_blend_rejected, n_dup_catalog,
                               n_dup_discarded, n_new = 0)

    # mfr contains only new sources detected this iteration; get estimates of their
    # centroids and fluxes from measure_star_shapes to seed fitting, then append them to the catalog.
    # The window is passed explicitly to avoid the fallback in `measure_star_shapes`
    # that builds one from the *detection kernel's* effective FWHM. Seeding and finalization taper identically.
    shapes = measure_star_shapes(mfr; peaks = surv, half_width = o.morph_half_width,
                                 window = _morph_window(o.psf_fwhm))
    a = append_sources(catalog, [s.centroid.y for s in shapes], [s.centroid.x for s in shapes],
                       [s.flux for s in shapes], pass; min_separation = sep)
    return (; catalog = a.catalog, mfr, n_peaks, n_blend_rejected, n_dup_catalog, n_dup_discarded,
              n_new = a.n_added)
end



# ==============================================================================
# Stamp geometry
# ==============================================================================

"""
    stamp_geometry(catalog, w, R, ny, nx; min_pixels = 1) -> NamedTuple

The fixed `(2R + 1)^2` stamp footprint, each source's rounded anchor, the
flat image index of every stamp pixel (`0` for off-image or zero-weight), and
`union_pix`, the sorted flat indices of every pixel in at least one stamp -- the
support over which the fitters evaluate the cost and residual.

`ok[j]` is `false` for a source with non-finite parameters or fewer than
`min_pixels` usable pixels.  The caller drops those and calls this again rather than compacting the
columns in place: dropping is rare (edge and fully masked sources), the rebuild
is one pass over the catalog, and it removes any possibility of the pixel
columns disagreeing with the catalog they were built from.

# Returns

`anchor_y`, `anchor_x`, `dy_off`, `dx_off`, `pixels` (`S2 x n`), `union_pix`, `S2`, `ok`.
"""
function stamp_geometry(catalog::Catalog, w::AbstractVector, R::Int, ny::Int, nx::Int;
                        min_pixels::Integer = 1)
    S = 2R + 1
    S2 = S * S
    dy_off = Vector{Int}(undef, S2)
    dx_off = Vector{Int}(undef, S2)
    m = 0
    for dx in -R:R, dy in -R:R
        m += 1
        dy_off[m] = dy
        dx_off[m] = dx
    end

    n = length(catalog)
    pixels = zeros(Int32, S2, n)
    anchor_y = Vector{Int}(undef, n)
    anchor_x = Vector{Int}(undef, n)
    ok = trues(n)
    # A length-`npix` mask (not a growing vector + sort) keeps `union_pix` linear in
    # the stamp count and cheap in memory even at whole-frame sizes.
    touched = falses(ny * nx)
    @inbounds for j in 1:n
        yj, xj, fj = catalog.y[j], catalog.x[j], catalog.flux[j]
        if !(isfinite(yj) && isfinite(xj) && isfinite(fj))
            ok[j] = false
            anchor_y[j] = 1
            anchor_x[j] = 1
            continue
        end
        ay = round(Int, yj)
        ax = round(Int, xj)
        anchor_y[j] = ay
        anchor_x[j] = ax
        n_pix = 0
        for mi in 1:S2
            gy = ay + dy_off[mi]
            gx = ax + dx_off[mi]
            if 1 <= gy <= ny && 1 <= gx <= nx
                fi = gy + (gx - 1) * ny
                if w[fi] > 0
                    pixels[mi, j] = fi
                    touched[fi] = true
                    n_pix += 1
                end
            end
        end
        ok[j] = n_pix >= min_pixels
    end
    return (; anchor_y, anchor_x, dy_off, dx_off, pixels, union_pix = findall(touched), S2, ok)
end

# ==============================================================================
# Model subtraction
# ==============================================================================

"""
    subtract_sources!(fit, psf, plan, drop_mask, ny, nx) -> model

Remove the sources marked `true` in `drop_mask` from `fit.model`, in place.

Called with the pruned mask while `fit` still lines up with the pre-prune
catalog. The dropped sources are rendered at exactly the `theta`, anchors, and
`model_R` they were rendered with, so subtracting them reproduces the model of
the surviving catalog for `O(n_dropped * model_R^2)` instead of the
`O(n_catalog * model_R^2)` of a full re-render.

!!! note
    Exact in exact arithmetic but not bitwise identical to re-rendering the
    survivors: `sum(all) - sum(dropped)` and `sum(survivors)` round differently.
    The gap is at the last ulp of the model image and reaches the next pass
    through the background.
"""
function subtract_sources!(fit, psf, plan::FitPlan, drop_mask::AbstractVector{Bool},
                           ny::Int, nx::Int)
    FT = eltype(fit.model)
    any(drop_mask) || return fit.model
    _accum_model!(vec(fit.model), psf, plan.free_names_val, plan.fixed, fit.theta, plan.p,
        fit.model_R, fit.geom.anchor_y, fit.geom.anchor_x, ny, nx, drop_mask,
        fit.render_buf, fit.render_scratch, -one(FT))
    return fit.model
end



# ==============================================================================
# Pruning
# ==============================================================================

"""
    prune_mask(catalog, snr_min, separation) -> (; keep, reasons, n_snr, n_close)

Which sources survive the post-fit cuts, and why the others do not.

Two cuts, in order: `catalog.flux_snr` below `snr_min`, then, of any surviving pair
closer than `separation`, the lower-SNR one (greedy by descending SNR, so the
brighter member is inserted first and survives).

Returns a mask rather than a modified catalog: the caller needs the same mask
for [`subtract_sources!`](@ref) as for [`drop!`](@ref), and separating "decide"
from "apply" is what lets both see the same indexing.
"""
function prune_mask(catalog::Catalog{T}, snr_min::Real, separation::Real) where {T}
    n = length(catalog)
    keep = trues(n)
    reasons = fill(:none, n)
    n_snr = 0
    for j in 1:n
        s = catalog.flux_snr[j]
        if !(isfinite(s) && s >= T(snr_min))
            keep[j] = false
            reasons[j] = :snr
            n_snr += 1
        end
    end
    n_close = 0
    if separation > 0
        order = sort(findall(keep); by = j -> -catalog.flux_snr[j])
        grid = _SepGrid{T}(separation, catalog.y, catalog.x)
        for j in order
            if _has_neighbor(grid, catalog.y[j], catalog.x[j])
                keep[j] = false
                reasons[j] = :close
                n_close += 1
            else
                _insert!(grid, catalog.y[j], catalog.x[j])
            end
        end
    end
    return (; keep, reasons, n_snr, n_close)
end



# ==============================================================================
# Trace
# ==============================================================================

# Quantiles of the map `m` computed from a strided ~65k-element sample of its finite
# entries.  Only used for the informative trace, *does not enter any real computation*, 
# so an estimate is enough and an exact sort of a whole-frame matrix is wasted cost.
function _sample_quantiles(m::AbstractArray, qs, ::Type{FT}) where {FT}
    step = max(1, length(m) ÷ 65536)
    s = FT[]
    sizehint!(s, cld(length(m), step))
    @inbounds for i in 1:step:length(m)
        v = FT(m[i])
        isfinite(v) && push!(s, v)
    end
    isempty(s) && return map(_ -> FT(NaN), qs)
    return FT.(quantile(sort!(s), qs; sorted = true))
end

function _trace_pass_header(pass, max_iter, last_pass)
    label = last_pass ? "terminal pass" : "pass $pass / $max_iter"
    println("---- ", label, " ", "-"^max(0, 62 - length(label)))
    return nothing
end

function _trace_background(r::NamedTuple)
    println("  background   level box: ", lpad(r.bkg_box, 3), " pix (", r.bkg_coarse ? "coarse" : "fine",
        ")   rms box: ", lpad(r.bkg_rms_box, 3), " pix")
    println("               median ", @sprintf("%.4e", r.bkg_median),
        "   rms median ", @sprintf("%.4e", r.rms_median),
        "  [p10 ", @sprintf("%.2e", r.rms_p10), ", p90 ", @sprintf("%.2e", r.rms_p90), "]")
    return nothing
end

function _trace_detection(r::NamedTuple)
    println("  detection    ", r.n_peaks, " peaks above threshold")
    if r.n_blend_rejected > 0
        println("               rejected: ", r.n_blend_rejected, " blend-gated")
    end
    println("               rejected: ", r.n_dup_catalog, " already in catalog, ",
        r.n_dup_discarded, " previously discarded")
    println("               -> ", r.n_new, " new")
    println("               catalog ", r.n_catalog, " sources")
    return nothing
end

function _trace_fit_step(pass, lin, trial, cost, cost_cand, lambda, status)
    pct = cost > 0 ? 100 * (cost_cand - cost) / cost : zero(cost)
    println("  lin ", lpad(lin, 2), " trial ", lpad(trial, 2),
        " | cost ", @sprintf("%.4e", cost), " -> ", @sprintf("%.4e", cost_cand),
        " (", @sprintf("%+.2f%%", pct), ")",
        " | damping ", @sprintf("%.1e", lambda), " | ", status)
    return nothing
end

function _trace_prune(r::NamedTuple)
    println("  prune        dropped: ", r.n_pruned_snr, " low SNR, ", r.n_pruned_close,
        " close pairs, ", r.n_pruned_nopix, " no pixels")
    frac = r.n_new > 0 ? 100 * r.n_new_surviving / r.n_new : 0.0
    println("               of ", r.n_new, " new this pass, ", r.n_new_surviving,
        " survived (", @sprintf("%.1f%%", frac), ")")
    println("               catalog ", r.n_catalog, " sources")
    return nothing
end

function _trace_timing(r::NamedTuple)
    println("  timing       bkg ", @sprintf("%.2fs", r.t_background),
        "  detect ", @sprintf("%.2fs", r.t_detect),
        "  geom ", @sprintf("%.2fs", r.t_geom),
        "  fit ", @sprintf("%.2fs", r.t_fit),
        "  prune ", @sprintf("%.2fs", r.t_prune),
        "  render ", @sprintf("%.2fs", r.t_render))
    println("  fit detail   ", _timing_fields(r.fit_timing))
    return nothing
end

# Three decimals, unlike the 2 the pass-level timings use: this is a breakdown of
# one of those steps, so at 2 every field of a fast pass reads `0.00s`.
# Iterated rather than named, so each fitter's own steps print with no
# per-fitter printer.
_timing_fields(t::NamedTuple) =
    join((string(k, " ", @sprintf("%.3fs", v)) for (k, v) in pairs(t)), "  ")

function _trace_setup(t_setup)
    println("---- setup ", "-"^58)
    println("  timing       ", @sprintf("%.2fs", t_setup))
    return nothing
end

function _trace_finalize(t_finalize)
    println("---- finalize ", "-"^55)
    println("  timing       ", @sprintf("%.2fs", t_finalize),
        "   (errors, morphology, diagnostics)")
    return nothing
end

function _trace_summary(history, converged, criterion, t_setup, t_finalize)
    println("==== multipass summary ", "-"^45)
    println("  pass      new    pruned   catalog     time")
    println("  ", lpad("setup", 4), lpad("-", 9), lpad("-", 10), lpad("-", 10),
        @sprintf("%9.2fs", t_setup))
    total_new = 0
    total_pruned = 0
    total_time = t_setup + t_finalize
    for r in history
        pruned = r.n_pruned_snr + r.n_pruned_close + r.n_pruned_nopix
        t = r.t_background + r.t_detect + r.t_geom + r.t_fit + r.t_prune + r.t_render
        total_new += r.n_new
        total_pruned += pruned
        total_time += t
        label = r.last_pass ? "term" : string(r.pass)
        println("  ", lpad(label, 4), lpad(r.n_new, 9), lpad(pruned, 10),
            lpad(r.n_catalog, 10), @sprintf("%9.2fs", t))
    end
    println("  ", lpad("final", 4), lpad("-", 9), lpad("-", 10), lpad("-", 10),
        @sprintf("%9.2fs", t_finalize))
    println("  passes run ", length(history), ", detected ", total_new, ", pruned ", total_pruned,
        ", final catalog ", isempty(history) ? 0 : last(history).n_catalog)
    # Where the fitting time went over the whole run.  Every pass of a run reports
    # the same steps, so these add field-wise.
    isempty(history) ||
        println("  fit detail ", _timing_fields(reduce((a, b) -> map(+, a, b),
                                                       (r.fit_timing for r in history))))
    println("  ", converged ? "converged" : "stopped", " (", criterion, ")   total ",
        @sprintf("%.2fs", total_time), "  [setup ", @sprintf("%.2fs", t_setup),
        ", finalize ", @sprintf("%.2fs", t_finalize), "]")
    return nothing
end

# Documentation shared by the two public multi-pass functions, which take the
# same pipeline keywords through `_fit_all_stars_multipass`.  Interpolated into
# both docstrings so the two cannot drift apart.
const _MULTIPASS_DOC_LOOP = """
Each *pass* re-estimates the background from the current residual, detects new
sources on that residual, merges them into the working catalog, re-fits the whole
catalog, and prunes unreliable sources.  Passes repeat until a pass (from the third
on) grows the catalog by less than the fraction `min_growth` or `max_iter` is
reached, followed by one terminal pass that re-fits without detecting or pruning.
"""

const _MULTIPASS_DOC_ARGUMENTS = """
# Arguments

- `image::AbstractMatrix`: the **raw** (not background-subtracted) image.  The
  background is re-estimated every pass and is part of the returned result.
- `psf::AbstractPSFModel`: PSF model shared by all sources.
- `sources`: optional initial catalog, or `nothing` (the default) to start
  empty and let the first detection pass build the catalog from scratch.
  Accepted formats: the `Vector{<:NamedTuple}` output of
  [`measure_star_shapes`](@ref); a `NamedTuple` with `y` and `x` fields and an
  optional `flux`; or a [`MatchedFilterResult`](@ref).  A supplied catalog is
  a warm start only: pass 1 still runs its own detection and appends anything
  the supplied catalog missed (existing entries suppress duplicates via
  `min_separation`).
- `fit_rad::Real`: fitting radius in detector pixels.  Each source is fit over
  the `(2 ceil(fit_rad) + 1)^2` box around its rounded position.
"""

const _MULTIPASS_DOC_PIPELINE = """
## Background

- `bkg_box_size::Integer = 20`: mesh size for the background *level* once the
  model is good enough to trust a fine mesh.
- `bkg_box_size_coarse::Integer = 8 * bkg_box_size`: mesh size for the level
  during the first `bkg_coarse_passes` passes, meant to keep unsubtracted starlight
  from being absorbed into a fine mesh and over-subtracted.
- `bkg_coarse_passes::Integer = 0`: number of leading passes using the coarse mesh.
  Off by default: a coarse mesh cannot follow background structure on scales below
  its box, so faint stars there are fitted against the wrong level, pruned on flux
  significance, and then blocked from re-detection for the rest of the run by the
  discard log (see `min_separation`).
- `bkg_rms_box_size::Integer = bkg_box_size`: mesh size for the RMS map.  No special
  per-pass scheduling as the RMS map wants a fine mesh throughout, since its job is to track
  small-scale confusion noise, and over-subtraction is not a failure mode for it.
- `bkg_estimator = SExtractorBackground()`: background level estimator.
- `bkg_rms_estimator = MADStdRMS()`: background RMS estimator.
- `bkg_kws::NamedTuple = (;)`: extra keyword arguments merged into (and
  overriding) the defaults for both `Background2D` calls, e.g.
  `(; filter_size = (5, 5), sigma = (2.0, 5.0))`.
- `bkg_mask::Union{Nothing, AbstractMatrix{Bool}} = nothing`: `true` marks pixels
  excluded from the **background and RMS mesh statistics** only.  Mesh cells are
  interpolated across them, so a masked pixel still receives a background and RMS
  value and still takes part in detection and in the fit.  Use it to keep bright
  stars, extended sources, etc. from biasing the sky estimate. This is **not** a
  bad-pixel mask -- set `inv_var` to zero at pixels that should be
  excluded from detection and fitting.  Those are folded into this mask
  automatically, so a pixel masked by `inv_var` is kept out of the sky estimate as
  well, and a genuinely bad pixel only needs to be given once, to `inv_var`.
- `coverage_mask`: forwarded to `Background2D` (see its docstring); `true` marks
  pixels outside the data region, whose mesh cells are filled rather than
  interpolated.

## Detection

- `detection_kernel::Union{Nothing, AbstractMatrix} = nothing`: matched-filter
  kernel.  `nothing` renders `psf` over a `±kernel_rad` box at the image center.
- `kernel_rad::Integer = 5`: half-width of the rendered detection kernel.
- `detect_sigma::Real = 5.0`: detection threshold, in units of the significance map.
- `normalize_zerosum::Bool = true`: forwarded to [`matched_filter`](@ref).  Kept
  `true` even though this function owns the background and detects on
  `image - background - model` -- this would typically make a zero-sum kernel
  unnecessary, but err on the side of eliminating bias at the cost of some sensitivity
  by default.

  Setting `normalize_zerosum=false` increases sensitivity as `kernel_norm` rises from
  `sqrt(sum(P^2) - sum(P)^2 / N)` to `sqrt(sum(P^2))`, worth 2-9% in SNR over
  plausible FWHM/`kernel_rad` combinations (worst when the kernel box is tight
  around the PSF).  That cost is uniform and predictable -- a couple of hundredths
  of a magnitude of depth, everywhere, which an artificial-star completeness test
  measures correctly.

  It costs pedestal sensitivity: a uniform residual background error `delta`
  shifts the significance map by `delta * sum(P) / sqrt(sum(P^2))`, which is 3-6
  sigma per 1 sigma of pedestal for typical PSFs (independent of `kernel_rad`,
  since `sum(P) = 1` for a normalized PSF).  That cost is **spatially correlated
  with crowding**: the mesh background is biased high by unsubtracted starlight
  exactly where the field is dense, so `image - background` is biased low there,
  and the effective detection threshold tightens in the crowded core while
  staying put in the outskirts.  For a crowded-field luminosity function that is
  the worst available failure mode -- it recovers fewer faint sources where it is
  dense, which mimics the astrophysical signal, and a completeness correction
  only partly absorbs it because the bias tracks the local background *error*
  rather than local density.

  A stable threshold beats a nominally deeper but spatially variable one, so we
  choose to take the few-percent loss in sensitivity to gain the spatial stability
  by default.

  !!! note
      With `bkg_coarse_passes > 0` the first passes detect on a deliberately
      coarse background, so the image `matched_filter` sees there is *not* well
      subtracted and the zero-sum kernel is doing real work.  On the simulated
      field in `test/photometry/psf_photometry_simultaneous_multipass.jl` with
      two coarse passes, `false` raised the spurious rate from 3% to 60% (median
      over 20 seeds), every one of them seeded on a coarse pass; with the
      default `bkg_coarse_passes = 0` it is 5% against 2% for `true`.  The
      zero-sum kernel also has a crowding-correlated cost of its own (it
      subtracts neighboring starlight as if it were background: on an HST/ACS
      field the plain-to-zero-sum significance ratio measured 1.88 within 12 px
      of bright stars against 1.16 far from them), so `false` is worth trying on
      a field whose background is genuinely flat.
- `min_separation::Real = 1.5`: a new peak is rejected when it falls within this
  distance (pixels) of a source already in the catalog, or of a position
  discarded on an earlier pass.

## Blend gating (off by default)

crowdsource has a feature that compares each candidate peak's significance against the
significance of the *current model* at the same pixel, to avoid splitting a
poorly-modeled bright star into fragments.  

In our implementation, the gate compares the candidate peak's own flux estimate
against the *rendered model* at the same pixel, keeping a peak at pixel `p` only
when

```
A_resid(p) > t * M(p)

A_resid(p) = peak_fluxes(p) * maximum(P)
```

where `M` is the current model image, `P` is the detection kernel before
normalization, and `t` is the threshold active on this pass.  `peak_fluxes` is
the amplitude `a` that fits `source ≈ a * P`, so `a * maximum(P)` is the peak
pixel of the detected residual source, in the units of the model `M`.

Both sides are image units per pixel, so **`t` is a residual-to-model light
ratio**, not a number of sigma: `t = 0.25` means "the light left over here must
be at least a quarter of the model's own light here".  The gate is therefore
only effective near modeled sources -- where nothing is modeled, `M ≈ 0` and
every peak passes.

Gating is a **per-pass** property. On each pass the effective threshold is

```
t = pass <= blend_passes ? blend_threshold_initial : blend_threshold
```

and `t === nothing` means no gate on that pass (the extra correlation is skipped).
The following combinations are expressible:

| `blend_threshold` | `blend_threshold_initial` | passes `1:blend_passes` | later passes |
|---|---|---|---|
| `nothing` | `nothing` | off | off |
| `0.2` | `2.0` | `2.0` | `0.2` |
| `nothing` | `2.0` | `2.0` | **off** |
| `0.2` | `nothing` | off | `0.2` |

The third row is worth knowing about: the gate's *benefit* is largest early,
when a bright star's own fit is worst and its residual is therefore biggest, and
decays as the fit converges, while its *cost* -- rejecting genuine faint
companions, which sit exactly where `S_model` is large -- does not decay. That
argues for annealing the gate off rather than leaving a floor in place forever.

- `blend_threshold::Union{Nothing, Real} = nothing`: the `t` active from pass
  `blend_passes + 1` onward; `nothing` means those passes are not gated.
- `blend_threshold_initial::Union{Nothing, Real}`: the `t` on passes
  `1:blend_passes`; `nothing` means those passes are not gated. Defaults to
  `nothing` when `blend_threshold` is `nothing` (so the gate is off by default,
  entirely) and to `2.0` otherwise -- larger than a typical `blend_threshold`,
  i.e. **stricter**, demanding more leftover light before admitting a neighbor,
  so it splits less.
- `blend_passes::Integer = 2`: how many leading passes use
  `blend_threshold_initial`.

  !!! note
      Pass 1 can never gate anything, whatever the thresholds. `model` is all
      zeros when pass 1 detects -- the loop starts it at zero and the first fit
      has not run yet, warm-start catalog or not -- so `M = 0` everywhere
      and every peak clears any finite `t`. `blend_passes = 2` therefore starts the
      strict threshold on pass 2.

Tuning, if bright stars fragment:

1. Check `n_blend_rejected` in `pass_history` first. It is `0` under the
   defaults (both thresholds `nothing`), so the gate is not active and the cause
   is elsewhere -- most likely the PSF model itself, whose wing residual at a
   bright star is what detection is finding. Fragments landing within
   `min_separation` of the star are already rejected as duplicates; the gate is
   only for fragments further out than that.
2. Enable it by setting a threshold and raise it until the fragments go, watching
   `n_blend_rejected` climb. On an HST/ACS field with a 3%-of-peak ePSF wing
   residual, `t = 0.25` rejected few, `t = 2` cut the brightest star's companions
   within 10 px from 14 to 9, and `t = 100` to 3.
3. If fragments appear only on the first passes -- the usual case -- set
   `blend_threshold_initial` and `blend_passes` and leave `blend_threshold` at
   `nothing`. That puts the strict bar in place only while the model is bad and
   stops gating entirely once it is good, rather than leaving a floor that keeps
   rejecting real companions for the rest of the run.

The cost of raising `t` is real companions: a true source one FWHM from a bright
star sits exactly where `M` is large. That cost is partly recoverable --
a blend-gated peak is rejected **for that pass only** and is *not* added to the
discard list, so it can be detected again on a later pass once the bright star
subtracts more cleanly. This is what makes the pass-scheduled threshold safe,
and it is why the gate is preferable to raising `min_separation`, whose
rejections are permanent.

## Pruning

- `prune::Bool = true`: drop unreliable sources from the catalog after each fit.
- `prune_snr_min::Real = 3 * detect_sigma / 5`: minimum **signed**
  significance, `flux * sqrt(H_ff)`, with `H_ff` the flux diagonal entry of the Hessian.
  This is proportional to but not equal to
  `flux / flux_err`: it uses only the Hessian's flux diagonal entry, so this threshold
  runs optimistic. Note that the final `flux_err` reported by the fitter uses a more
  complete error accounting. This is signed, not absolute, so it will also prune sources
  that fit with negative flux.
- `prune_separation::Real = 1.0`: if two sources are closer than this, drop the
  one with lower SNR.

## Morphology

- `morph_half_width::Union{Nothing, Integer} = nothing`: cutout half-width for
  the final per-source morphology pass, and for the seeding measurement on new
  stars detected each pass.  Resolved once when the options are built, so both steps
  use the same box.  `nothing` uses `max(3, ceil(3 * sigma_psf))`, three standard
  deviations of the PSF's Gaussian-effective width (`1.27 * FWHM`), floored at a
  window size of 7x7.
"""

const _MULTIPASS_DOC_FIT_COMMON = """
- `inv_var::Union{Nothing, AbstractMatrix} = nothing`: inverse variance for the
  LM fit.  A matrix (e.g., built from the calibrated `err` array) is used
  unchanged for every pass and is interpreted as the **total inverse variance**.
  `nothing` derives background-only weights from the pass's RMS map, and so
  will overstate the precision of bright stars and is only supported for testing
  purposes; it is not recommended for actual science measurements.
  The final errors treat these weights as known: they are not rescaled by the
  fit's reduced χ².
  This also serves as the bad pixel mask; set `inv_var` to zero at
  every pixel that should be excluded from detection and fitting.  Such pixels are
  also excluded from the background and RMS mesh statistics, so they do not need
  to be repeated in `bkg_mask`.
- `max_iter::Integer = 10`: maximum number of *detection* passes.  A run performs
  at most `max_iter` of them and then one additional terminal pass, so at most
  `max_iter + 1` passes in total.  `max_iter = 1` therefore means one detection
  pass with pruning, followed by the terminal pass.  Must be at least 1.
- `min_growth::Real = 0.01`: from the third detection pass on, schedule the
  terminal pass when a pass's *surviving* new sources (counted after dedup and
  after that pass's pruning) are at most `min_growth` times the catalog.
  Detection has a long tail -- late passes keep turning up a handful of marginal
  sources -- and every one of them costs a full re-fit of the entire catalog, so
  stopping early is beneficial.  The rule is relative so that the pass count does
  not grow with the image's source count, as an absolute count (crowdsource's
  `fewstars`) does: on simulated Roman images of 0.5k to 50k sources, growth
  after passes 2, 3 and 4 was 10-25%, 1-5% and 0.1-1.2%, so the default stops
  after 4 or 5 passes.  `min_growth = 0` always runs `max_iter` passes.
- `freeze_positions_final::Bool = false`: hold `(y, x)` fixed on the terminal
  pass, fitting only fluxes (and local pedestals, where fit).  crowdsource does
  this (`tpsfderiv = False` when `titer == lastiter`); with a real LM optimizer it
  should not be needed.  With `background_covariance`, the finalize step also leaves
  positions where they are.
- `background_covariance::Bool = false`: account for spatially correlated
  background structure (nebulosity, filaments, confusion from unresolved sources)
  in the final errors and fluxes.  The per-pixel weights assume independent noise,
  so on structured backgrounds the reported errors can be too small by a large
  factor (about 4x on a WISE nebulosity test at 1 source per 100 pixels) and each
  source's flux carries the local background error the mesh cannot follow.

  After the terminal pass, the covariance of the residual background is fitted per
  `bkg_rms_box_size` mesh cell as a PSF-shaped (confusion-like) term plus a smooth
  term.  Each source then gets one Gauss-Newton step, against the final residual
  with its neighbors held fixed, of its free parameters over its `fit_rad` stamp,
  weighted by `N + Σ_B`, where `N` is the pixel noise from `inv_var` and `Σ_B` is
  that covariance restricted to the core within `background_covariance_rad` pixels
  of the anchor.  The smooth term also lets each source's fit absorb a
  local offset of the background level under its core.  Its errors are the usual
  neighbor-marginalized errors plus the variance this adds, and the returned model
  and residual are re-rendered at the new parameters.  The residual still shows
  the background structure: it is marginalized per source, not rendered.  Costs
  roughly 10 µs per source at `background_covariance_rad = 3`, 45 µs at 5 and
  165 µs at 7, plus ~20 ns per image pixel for the covariance estimate.
- `background_covariance_rad::Real = fit_rad`: half-width of the core over which
  `background_covariance` keeps `Σ_B`, rounded up like `fit_rad` and at most
  `fit_rad`.  The default solves the step under the full `N + Σ_B` over the
  `fit_rad` stamp.  Smaller values are cheaper, but leave out the background
  covariance outside the core, which matters for PSFs with extended wings.
- `model_rad::Union{Symbol, Real} = :auto`: half-width of the box each source's
  model is rendered/subtracted over -- distinct from the `fit_rad` fitting box
  (DAOPHOT's PSF radius vs fitting radius).  `fit_rad` can safely be kept small
  (~1-1.5 FWHM: it only sets which pixels constrain a source, and fitting a
  fixed normalized PSF over a truncated core is unbiased, just slightly noisier)
  as long as `model_rad` reaches out to where the PSF is below the noise, so a
  bright star's wings are subtracted from its neighbors' cores.  With a single
  radius (`model_rad == fit_rad`) a truncated stamp leaves bright wings
  unmodeled and neighboring free fluxes absorb them, biasing bright stars low in
  crowded fields.

  `:auto` sets `model_rad` per source: the smallest radius at which that
  source's wing surface brightness (from the PSF curve of growth) drops below
  `model_rad_nsigma` times the background noise (from the fit weights), so faint
  sources cost little and bright ones reach far.  A scalar applies one value to
  every source, used as given.  Both forms are floored at `ceil(fit_rad)`, since
  the fitting box has to sit inside the model box; only `:auto` is capped, at
  `ceil(model_rad_max)`.
- `model_rad_max::Union{Nothing, Real} = nothing`: hard cap on the **auto**
  `model_rad` (and hence on the size of the internal render buffers).  `nothing`
  uses the PSF's own extent, `PSF.box_half_width(psf, 20)`: a tabulated PSF's
  stamp half-width (beyond which it renders zeros), ±10 FWHM for an analytic model.  It bounds the `:auto` search
  only and is ignored for a scalar `model_rad`, which sizes the buffers itself.
- `model_rad_nsigma::Real = 0.5`: the auto threshold, in units of the
  background per-pixel noise.  Larger values give smaller `model_rad`.
- `spread_model_fwhm::Union{Nothing, Real} = nothing`: FWHM of the reference
  exponential disk for `spread_model`; `nothing` derives it from the PSF's
  effective area (see [`MultiPassPhotResult`](@ref)).
- `show_trace::Bool = false`: print progress to stdout.  A `setup` section, then
  per pass a header with background and detection statistics, the fitter's
  progress lines, a pruning summary and a wall-clock split, then a `finalize`
  section, then a summary table.  The same numbers are returned whether or not
  tracing is on (`pass_history`, `t_setup`, `t_finalize`).

  Every phase of the call is timed and every timed phase is counted into the
  summary's total, so that total is comparable with the caller's own wall clock
  rather than silently omitting work: `setup` (validation, the long-lived state,
  the `inv_var` copy, seeding the catalog), the five per-pass steps
  (`bkg`/`detect`/`fit`/`prune`/`render`), and `finalize` (the validity gate,
  covariance, morphology and diagnostics).  `setup` scales with the image,
  `finalize` with the catalog.
"""

const _MULTIPASS_DOC_RETURNS = """
# Returns

A `NamedTuple`:

- `phot::MultiPassPhotResult`: the fit for the final catalog.  Its `residual` is
  `image - background - model`.  Every row is a source that was actually fit:
  this function owns its catalog and drops unfittable sources rather than
  masking them, so there is no per-source validity flag;
  `n_failed`/`failure_msgs` report what was dropped and why.  For the fitting
  effort the run spent, sum `n_lin` over `pass_history` below --
  linearizations for the simultaneous fitter, sweeps through the source list for
  the sequential one -- which is not the same as `n_detection_passes`.

  !!! note
      The terminal pass does not prune, so the returned catalog can contain
      sources that fall below `prune_snr_min` on their final fit -- they passed
      the cut on the previous pass and were then re-fit.  Sources with non-finite
      or non-positive flux are still removed by the final gate.  Apply a
      significance cut on the returned `flux`/`flux_err` if you need one.

  Its `morphology` field holds one [`measure_star_shape_ref`](@ref) result per
  source, aligned index-for-index with the photometry and with `pixel`,
  `significance` and `flux` merged in.  Measured on
  **neighbor-subtracted** cutouts: each source's own model is added back into
  the residual, so its aperture moments are not contaminated by the light of
  its neighbors.

  Each entry also carries a populated `psf_ref` block: every statistic
  recomputed on the noiseless render at the same sub-pixel phase, weights and
  anchor.  Prefer the comparison against `psf_ref` (ratio for the concentration
  measures, difference for the ellipticity components) over the raw value; it
  cancels the pixel-phase and PSF-width dependence that otherwise dominates
  these statistics' scatter.  The raw values are kept because they are what you
  inspect to validate the PSF model itself: structure remaining in the
  *normalized* quantity is model error, structure only in the raw one is not.
  Which comparison each statistic takes is tabulated under "PSF-normalized
  statistics" in the Centroid Refinement and Morphology manual page.
- `background::NamedTuple`: the final pass's full-resolution maps,
  `(; background, background_rms)`, from the `bkg_box_size` and
  `bkg_rms_box_size` meshes.
- `detection::MatchedFilterResult`: the result of the last pass that actually
  ran detection.  The terminal pass skips detection, so this is normally from the
  pass before it.
- `pass_number::Vector{Int}`: the pass on which each surviving source was first
  detected (crowdsource's `passno`).
- `n_detection_passes::Int`: number of detection passes actually run.
- `converged::Bool`: whether the loop exited on the no-new-sources test rather
  than on `max_iter`.
- `n_pruned::Int`: total sources discarded across all passes, for every reason
  (`:snr`, `:close`, `:no_pixels`, `:nonfinite`), not only the two pruning cuts.
  `pass_history`'s `n_pruned_snr` / `n_pruned_close` / `n_pruned_nopix` break it
  down per pass.
- `pass_history::Vector{<:NamedTuple}`: one report per pass, with every
  detection, fitting, pruning and timing counter the run produced.  The fitting
  counters always include `n_lin`, `n_trials`, `n_accepted`, `cost_start` and
  `cost_end`; their meaning per fitter is given under that
  function's fitting keywords.  Populated regardless of `show_trace`.  Its six timing
  fields -- `t_background`, `t_detect`, `t_geom`, `t_fit`, `t_prune`, `t_render` --
  sum to that pass's wall time, where `t_geom` is the weights and stamp geometry and
  `t_fit` is the fitter alone.
- `fit_timing::NamedTuple` (inside each `pass_history` entry): `t_fit` broken down by
  sub-step, with fields chosen per fitter and documented under it.  These target the
  major fit cost centers, so some small computation is left out; 
  they sum to slightly less than `t_fit` but the difference should be small.
- `t_setup::Float64`: seconds spent before the first pass (validation, the
  long-lived state, the `inv_var` copy, seeding the catalog).  Scales with the
  image.
- `t_finalize::Float64`: seconds spent after the last pass (the final validity
  gate, covariance, morphology, diagnostics).  Scales with the catalog, and is
  typically the larger of the two.

  `t_setup + sum(pass timings) + t_finalize` is the whole call, so it can be
  compared against an `@elapsed` around it without an unexplained remainder.
"""

# ==============================================================================
# Driver
# ==============================================================================

"""
    AbstractMultipassFitter

The one stage of the multi-pass pipeline that differs between fitters:  how a
pass moves the catalog's parameters, and how the final errors are computed.
`_fit_all_stars_multipass` owns everything else -- background,
detection, seeding, stamp geometry, pruning, the final validity gate,
diagnostics and morphology -- and talks to a fitter only through these methods:

- `initial_fit_state(fitter, FT)`: state carried from one pass to the next (the
  simultaneous fitter's damping factor; `nothing` for the sequential one).
- `fit_pass(fitter, data, w, geom, catalog, psf, plan, o, state; ny, nx, pass,
  n_new, freeze_positions, move, show_trace)`: one pass over the whole catalog.
  `move = false` must leave every parameter where it is and only rebuild what
  finalization reads; the final validity gate uses it after dropping sources.
- `source_errors(fitter, fit, psf, plan)`: calculates marginalized
  parameter uncertainties `(; y_err, x_err, flux_err, bkg_err)` for `fit.catalog`.
- `empty_pass_stats(fitter, state, FT)`: the `stats` fields `fit_pass` would
  have produced, for a pass whose catalog is empty.
- `n_free_per_source(fitter, plan)`: parameters fit per source, used for the
  diagnostics' degrees of freedom.
- `min_stamp_pixels(fitter, plan)`: usable stamp pixels a source needs to stay
  in the catalog.
- `_finalize_derivatives!(Jt, fitter, fit, psf, plan, j)`: for `background_covariance`,
  fills `Jt` (`S2 x p`) with source `j`'s weighted derivatives `sqrt(w) ∂m/∂θ` over
  its stamp at `fit.theta`.  Called after `source_errors`, which a fitter may rely on.
- `_errors_include_pedestal(fitter)`: whether `source_errors` marginalizes a
  per-source pedestal; the background-covariance step then solves for one too.

`fit_pass` returns a `NamedTuple` with at least:

- `catalog`: the fitted catalog.
- `theta`: its `(y, x, flux)` parameter vector in `plan` order.
- `model`: `ny x nx`, the render at `theta` over each source's `model_R` box,
  without any per-source pedestal.
- `model_R`, `geom`, `data`, `w`, `render_buf`, `render_scratch`: what the
  render and the diagnostics were built from.
- `state`: the state for the next pass.
- `stats`: a `NamedTuple` for the pass report, starting with `n_lin`,
  `n_trials`, `n_accepted`, `cost_start`, `cost_end`, and including a
  nested `fit_timing` of this fitter's own sub-step timings.  The keys are the
  fitter's to choose but must not change within a run, and `empty_pass_stats` must
  offer the same ones zeroed.
"""
abstract type AbstractMultipassFitter end

"""
    _fit_all_stars_multipass(fitter, image, psf, sources, fit_rad; kws...)

The multi-pass driver behind [`fit_all_stars_multipass`](@ref) and
[`fit_all_stars_simultaneous_multipass`](@ref).  Everything here is independent
of how a pass fits; see `AbstractMultipassFitter` for the interface and
the public functions for the keyword arguments.
"""
function _fit_all_stars_multipass(
        fitter::AbstractMultipassFitter,
        image::AbstractMatrix{T},
        psf::AbstractPSFModel,
        sources,
        fit_rad::Real;
        # --- background ---
        bkg_box_size::Integer = 20,
        bkg_box_size_coarse::Integer = 8 * bkg_box_size,
        bkg_coarse_passes::Integer = 0,
        bkg_rms_box_size::Integer = bkg_box_size,
        bkg_estimator = SExtractorBackground(),
        bkg_rms_estimator = MADStdRMS(),
        bkg_kws::NamedTuple = (;),
        bkg_mask::Union{Nothing, AbstractMatrix{Bool}} = nothing,
        coverage_mask::Union{Nothing, AbstractMatrix{Bool}} = nothing,
        # --- detection ---
        detection_kernel::Union{Nothing, AbstractMatrix} = nothing,
        kernel_rad::Integer = 5,
        detect_sigma::Real = 5.0,
        normalize_zerosum::Bool = true,
        min_separation::Real = 1.5,
        blend_threshold::Union{Nothing, Real} = nothing,
        blend_threshold_initial::Union{Nothing, Real} = isnothing(blend_threshold) ? nothing : 2.0,
        blend_passes::Integer = 2,
        # --- pruning ---
        prune::Bool = true,
        prune_snr_min::Real = 3 * detect_sigma / 5,
        prune_separation::Real = 1.0,
        # --- morphology ---
        morph_half_width::Union{Nothing, Integer} = nothing,
        # --- fitting ---
        fixed::NamedTuple = (;),
        inv_var::Union{Nothing, AbstractMatrix} = nothing,
        spread_model_fwhm::Union{Nothing, Real} = nothing,
        model_rad::Union{Symbol, Real} = :auto,
        model_rad_max::Union{Nothing, Real} = nothing,
        model_rad_nsigma::Real = 0.5,
        max_step::Real = 1.0,
        max_iter::Integer = 10,
        min_growth::Real = 0.01,
        freeze_positions_final::Bool = false,
        background_covariance::Bool = false,
        background_covariance_rad::Real = fit_rad,
        show_trace::Bool = false,
    ) where {T}

    FT = float(T)
    t_setup_start = time()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    max_iter > 0 || throw(ArgumentError("max_iter must be positive"))
    min_growth >= 0 || throw(ArgumentError("min_growth must be non-negative"))
    (model_rad === :auto || (model_rad isa Real && model_rad > 0)) ||
        throw(ArgumentError("model_rad must be :auto or a positive real, got $(repr(model_rad))"))
    (model_rad_max === nothing || model_rad_max >= fit_rad) || throw(ArgumentError("model_rad_max must be >= fit_rad"))
    model_rad_nsigma > 0 || throw(ArgumentError("model_rad_nsigma must be positive"))
    max_step >= 0 || throw(ArgumentError("max_step must be non-negative"))
    fit_rad > 0 || throw(ArgumentError("fit_rad must be positive"))
    bkg_coarse_passes >= 0 || throw(ArgumentError("bkg_coarse_passes must be non-negative"))
    bkg_box_size > 0 || throw(ArgumentError("bkg_box_size must be positive"))
    bkg_box_size_coarse > 0 || throw(ArgumentError("bkg_box_size_coarse must be positive"))
    bkg_rms_box_size > 0 || throw(ArgumentError("bkg_rms_box_size must be positive"))
    kernel_rad > 0 || throw(ArgumentError("kernel_rad must be positive"))
    # This function owns the background model.  A fixed nonzero pedestal on top
    # of it would be rendered once per source footprint and accumulate wherever
    # footprints overlap; a *free* local pedestal is the sequential fitter's
    # business and never enters the rendered model.
    if haskey(fixed, :bkg) && !iszero(fixed.bkg)
        throw(ArgumentError("fixed.bkg must be zero (or omitted): this function owns the " *
            "background model, and a nonzero per-source pedestal is added once per source " *
            "footprint, accumulating wherever footprints overlap.  Got $(repr(fixed.bkg))."))
    end
    ny, nx = size(image)
    if inv_var !== nothing
        size(inv_var) == size(image) || throw(ArgumentError("`inv_var` must be the same size as `image`"))
    end
    if bkg_mask !== nothing
        size(bkg_mask) == size(image) || throw(ArgumentError("`bkg_mask` must be the same size as `image`"))
    end

    # ------------------------------------------------------------------
    # The immutable plans: free parameters, options, detection kernel
    # ------------------------------------------------------------------
    plan = FitPlan(psf, merge(fixed, (; bkg = zero(FT))))
    fixed_iv = inv_var === nothing ? nothing : Matrix{FT}(inv_var)

    # A pixel `inv_var` declares unusable is kept out of the mesh statistics too,
    # on the same test the `inv_var` contract uses everywhere else.
    bkg_mask_resolved = if fixed_iv === nothing
        bkg_mask
    else
        bad = map(v -> !(isfinite(v) && v > 0), fixed_iv)
        # Overly safe guard; an `inv_var` with no usable pixel at all `all(bad)` should
        # still reach the empty-catalog path, so we ignore `inv_var` and return bkg_mask
        # because otherwise `Background2D` would throw on a fully excluded mesh.
        all(bad) ? bkg_mask : (bkg_mask === nothing ? bad : bad .| bkg_mask)
    end

    # The PSF is evaluated once at the image center, and everything that needs
    # a PSF scale -- the detection kernel, the morphology box, the SHARP footprint,
    # the moment window, the `spread_model` reference disk -- derives from this one
    # evaluation.  A spatially varying PSF would need one per region.
    yc, xc = (ny + 1) ÷ 2, (nx + 1) ÷ 2
    m_center = ConstructionBase.setproperties(psf,
        (; y = FT(yc), x = FT(xc), flux = one(FT), bkg = zero(FT)))
    psf_fwhm = FT(PSF.effective_fwhm(m_center))

    kernel = if detection_kernel === nothing
        R = Int(kernel_rad)
        Matrix{FT}(PSF.render!(Matrix{FT}(undef, 2R + 1, 2R + 1), m_center,
                               (yc - R):(yc + R), (xc - R):(xc + R)))
    else
        Matrix{FT}(detection_kernel)
    end

    # The morphology box defaults to 3σ of the `GaussianWindow` the aperture
    # moments are tapered by, where the taper has fallen to ~1%. The window size
    # is floored at 7x7.
    morph_hw = if morph_half_width !== nothing
        Int(morph_half_width)
    elseif isfinite(psf_fwhm) && psf_fwhm > 0
        max(3, ceil(Int, 3 * psf_fwhm / FT(2 * sqrt(2 * log(2)))))
    else
        3
    end

    # Blend gating converts a `matched_filter` flux estimate into a peak amplitude
    # with `maximum(kernel)`, which only means anything for a positive template.  A
    # rendered kernel always is, but a user-supplied kernel may not be 
    # (it could be a zero-sum or difference kernel), and the gate would silently pass or reject everything.
    if (blend_threshold !== nothing || blend_threshold_initial !== nothing) && maximum(kernel) <= 0
        throw(ArgumentError("blend gating (`blend_threshold`/`blend_threshold_initial`) needs a " *
                            "detection kernel with a positive peak; this one has maximum = " *
                            "$(maximum(kernel))"))
    end

    R_fit = round(Int, round(fit_rad, RoundUp))
    R_cov = round(Int, round(background_covariance_rad, RoundUp))
    0 < R_cov <= R_fit || throw(ArgumentError("background_covariance_rad must be positive and at most fit_rad"))
    o = (;
        # background
        bkg_box_size = Int(bkg_box_size), bkg_box_size_coarse = Int(bkg_box_size_coarse),
        bkg_coarse_passes = Int(bkg_coarse_passes), bkg_rms_box_size = Int(bkg_rms_box_size),
        bkg_estimator, bkg_rms_estimator, bkg_kws, bkg_mask = bkg_mask_resolved, coverage_mask,
        fixed_inv_var = fixed_iv,
        # detection
        kernel, detect_sigma = FT(detect_sigma), normalize_zerosum,
        min_separation = FT(min_separation),
        blend_threshold = blend_threshold === nothing ? nothing : FT(blend_threshold),
        blend_threshold_initial = blend_threshold_initial === nothing ? nothing : FT(blend_threshold_initial),
        blend_passes = Int(blend_passes),
        morph_half_width = morph_hw, psf_fwhm,
        # fit
        R_fit, R_cap = ceil(Int, model_rad === :auto ? something(model_rad_max, max(PSF.box_half_width(psf, 20), fit_rad)) : max(float(model_rad), float(fit_rad))),
        model_rad, model_rad_nsigma = FT(model_rad_nsigma), max_step = FT(max_step),
        freeze_positions_final, background_covariance, R_cov,
    )

    min_pix = min_stamp_pixels(fitter, plan)

    # ------------------------------------------------------------------
    # Run state: plain locals plus two accumulators
    # ------------------------------------------------------------------
    catalog = Catalog{FT}(sources, psf)
    disc = Discards{FT}()
    history = NamedTuple[]
    # Zeros to start, so pass 1 estimates the background on the raw image
    # even with a warm-start catalog.
    model = zeros(FT, ny, nx)
    state = initial_fit_state(fitter, FT)
    fit = nothing
    bkg = nothing
    mfr = nothing

    t_setup = time() - t_setup_start
    show_trace && _trace_setup(t_setup)

    last_pass = false
    converged = false
    criterion = "max_iter"
    n_detection_passes = 0
    pass_run = 0

    # Main loop over detection and fitting passes
    for pass in 1:(max_iter + 1)
        pass_run = pass
        show_trace && _trace_pass_header(pass, max_iter, last_pass)

        # --- background, RMS, weights, residual ---
        t0 = time()
        bkg = estimate_background_multipass(image, model, pass, o)
        bkg_median = _sample_quantiles(bkg.background, (0.5,), FT)[1]
        rms_p10, rms_median, rms_p90 = _sample_quantiles(bkg.rms, (0.1, 0.5, 0.9), FT)
        t_background = time() - t0
        # The `_trace_*` printers only read fields, so each gets exactly the ones
        # that exist at the point it is called -- which is what keeps the trace in
        # the order the work happened rather than all of it after the pass.
        show_trace && _trace_background((; bkg_box = bkg.box, bkg_coarse = bkg.coarse,
            bkg_rms_box = o.bkg_rms_box_size, bkg_median, rms_median, rms_p10, rms_p90))

        # --- detect, gate, dedup, seed, append ---
        t0 = time()
        det = if last_pass
            (; catalog, mfr, n_peaks = 0, n_blend_rejected = 0, n_dup_catalog = 0,
               n_dup_discarded = 0, n_new = 0)
        else
            n_detection_passes += 1
            detect_sources(catalog, disc, bkg, model, pass, o)
        end
        catalog = det.catalog
        det.mfr === nothing || (mfr = det.mfr)
        t_detect = time() - t0
        (show_trace && !last_pass) && _trace_detection((; det.n_peaks, det.n_blend_rejected,
            det.n_dup_catalog, det.n_dup_discarded, det.n_new, n_catalog = length(catalog)))

        n_pruned_nopix = 0
        n_pruned_snr = 0
        n_pruned_close = 0
        t_geom = 0.0
        t_fit = 0.0
        t_prune = 0.0
        t_render = 0.0
        stats = empty_pass_stats(fitter, state, FT)

        if isempty(catalog)
            fill!(model, zero(FT))
        else
            # --- weights and stamp geometry ---
            # Timed apart from the fit so that `t_fit` is exactly `fit_pass`
            t0 = time()
            data, w = pass_weights(image, bkg, FT)
            # A source without enough usable pixels -- off image, masked, or
            # non-finite parameters -- leaves the catalog here rather than being
            # carried through the fit as a validity mask, so the fit sees a dense
            # `1:length(catalog)`.  Rebuilding the geometry after the drop is one
            # cheap pass over the survivors and cannot get the pairing wrong,
            # which compacting its columns in place could.
            geom = stamp_geometry(catalog, w, R_fit, ny, nx; min_pixels = min_pix)
            if !all(geom.ok)
                n_pruned_nopix = count(!, geom.ok)
                catalog = drop!(disc, catalog, geom.ok, :no_pixels, pass)
                geom = stamp_geometry(catalog, w, R_fit, ny, nx; min_pixels = min_pix)
            end
            t_geom = time() - t0

            # ...and that drop can empty the catalog, which is why this is asked
            # twice rather than once at the top of the pass.
            if isempty(catalog)
                fill!(model, zero(FT))
            else
                # --- fit ---
                t0 = time()
                fit = fit_pass(fitter, data, w, geom, catalog, psf, plan, o, state;
                    ny, nx, pass, n_new = det.n_new,
                    freeze_positions = last_pass && freeze_positions_final, show_trace)
                t_fit = time() - t0
                state = fit.state
                stats = fit.stats
                catalog = fit.catalog

                # --- prune ---
                t0 = time()
                if !last_pass && prune
                    pr = prune_mask(catalog, prune_snr_min, prune_separation)
                    n_pruned_snr, n_pruned_close = pr.n_snr, pr.n_close
                    # Before the catalog shrinks, while `pr.keep` still indexes
                    # `fit`: take the pruned sources back out of the model the fit
                    # already rendered, instead of re-rendering the survivors.
                    subtract_sources!(fit, psf, plan, .!pr.keep, ny, nx)
                    catalog = drop!(disc, catalog, pr.keep, pr.reasons, pass)
                end
                t_prune = time() - t0
                (show_trace && !last_pass) && _trace_prune((; n_pruned_snr, n_pruned_close,
                    n_pruned_nopix, n_new = det.n_new, n_catalog = length(catalog),
                    n_new_surviving = count(==(pass), catalog.pass)))

                # --- carry the model forward ---
                # `fit.model` is already the render at the final `theta`, minus
                # anything just pruned.  Timed in its own substep so the trace
                # stays comparable with the re-rendering formulation.
                t0 = time()
                copyto!(model, fit.model)
                t_render = time() - t0
            end
        end

        n_new_surviving = count(==(pass), catalog.pass)
        report = (; pass, last_pass, bkg_box = bkg.box, bkg_rms_box = o.bkg_rms_box_size,
                    bkg_coarse = bkg.coarse, bkg_median, rms_median, rms_p10, rms_p90,
                    n_peaks = det.n_peaks, n_blend_rejected = det.n_blend_rejected,
                    n_dup_catalog = det.n_dup_catalog, n_dup_discarded = det.n_dup_discarded,
                    n_new = det.n_new, n_catalog = length(catalog), stats...,
                    n_pruned_snr, n_pruned_close, n_pruned_nopix, n_new_surviving,
                    t_background, t_detect, t_geom, t_fit, t_prune, t_render)
        push!(history, report)
        show_trace && _trace_timing(report)

        # Schedule a terminal pass rather than exiting here, so the last fit sees
        # the final catalog.
        last_pass && break
        # growth after passes 1 and 2 is always large, so the rule starts at pass 3; `<=`
        # so a pass that adds nothing to an empty catalog stops too
        if pass >= 3 && min_growth > 0 && n_new_surviving <= min_growth * length(catalog)
            last_pass = true
            converged = true
            criterion = "n_new_surviving = $n_new_surviving <= min_growth x catalog = $min_growth x $(length(catalog))"
        elseif pass == max_iter
            last_pass = true
            converged = false
            criterion = "max_iter budget = $max_iter"
        end
    end

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------
    t_finalize_start = time()

    # Final gate on non-finite or non-positive flux.  Dropping changes the source
    # set the fit was built for, so the fit is rebuilt without moving anything
    # rather than compacted.
    if !isempty(catalog)
        # Local binding prevents boxing of catalog from list comprehension
        cy, cx, cf = catalog.y, catalog.x, catalog.flux
        ok = [isfinite(cy[j]) && isfinite(cx[j]) && isfinite(cf[j]) && cf[j] > 0
              for j in eachindex(cy)]
        if !all(ok)
            catalog = drop!(disc, catalog, ok, :nonfinite, pass_run)
            if !isempty(catalog)
                data, w = pass_weights(image, bkg, FT)
                geom = stamp_geometry(catalog, w, R_fit, ny, nx; min_pixels = min_pix)
                if !all(geom.ok)
                    catalog = drop!(disc, catalog, geom.ok, :no_pixels, pass_run)
                    geom = stamp_geometry(catalog, w, R_fit, ny, nx; min_pixels = min_pix)
                end
                if !isempty(catalog)
                    fit = fit_pass(fitter, data, w, geom, catalog, psf, plan, o, state;
                        ny, nx, pass = pass_run, move = false)
                    catalog = fit.catalog
                    copyto!(model, fit.model)
                end
            end
        end
    end

    n_failed = count(r -> r === :no_pixels || r === :nonfinite, disc.reason)
    failure_msgs = String[]
    for k in eachindex(disc.reason)
        (disc.reason[k] === :no_pixels || disc.reason[k] === :nonfinite) || continue
        length(failure_msgs) < 10 || break
        push!(failure_msgs, "source at (y = $(disc.y[k]), x = $(disc.x[k])) " *
              "excluded on pass $(disc.pass[k]) ($(disc.reason[k]))")
    end

    if isempty(catalog) || fit === nothing
        # `model` may still hold sources the validation above discarded; with no
        # sources the correct model is identically zero.
        isempty(catalog) && fill!(model, zero(FT))
        residual = @. FT(image) - bkg.background - model
        phot = MultiPassPhotResult(FT[], FT[], FT[], FT[], FT[], FT[], FT[], FT[],
            FT[], FT[], FT[], FT[], FT[], FT[], FT[],
            n_failed, failure_msgs, residual, NamedTuple[])
        return (; phot, background = (; background = bkg.background, background_rms = bkg.rms), detection = mfr,
                  pass_number = Int[], n_detection_passes, converged,
                  n_pruned = length(disc), pass_history = history,
                  t_setup, t_finalize = time() - t_finalize_start)
    end

    phot = finalize_multipass(fitter, image, psf, fit, bkg, plan, o, model,
        spread_model_fwhm, n_failed, failure_msgs)

    t_finalize = time() - t_finalize_start
    if show_trace
        _trace_finalize(t_finalize)
        _trace_summary(history, converged, criterion, t_setup, t_finalize)
    end
    return (; phot, background = (; background = bkg.background, background_rms = bkg.rms), detection = mfr,
              pass_number = copy(catalog.pass), n_detection_passes,
              converged, n_pruned = length(disc), pass_history = history, t_setup, t_finalize)
end

# ==============================================================================
# Finalization
# ==============================================================================

# ------------------------------------------------------------------------------
# Background covariance (`background_covariance = true`)
# ------------------------------------------------------------------------------

# The PSF's scale for the background covariance: about 0.75 FWHM, and at least 3 pixels.
_sigma_psf_radius(psf_fwhm) = isfinite(psf_fwhm) && psf_fwhm > 0 ? max(3, ceil(Int, 0.75 * psf_fwhm)) : 3

# Lag range, per axis, over which Σ_B's parameters are fitted: twice the PSF radius, so
# the PSF-shaped term can be told from the smooth one.  It does not depend on the core or
# `fit_rad`, which only set how far the tables built from the fit must reach.
_sigma_b_fit_lags(psf_fwhm) = 2 * _sigma_psf_radius(psf_fwhm)

# Pixels the background covariance is measured on: positive weight, and at least one
# pixel away from anywhere a source's model exceeds `nsig` times the pixel noise.
function _covariance_valid(model::AbstractMatrix, w::AbstractVector, nsig)
    ny, nx = size(model)
    src = falses(ny, nx)
    @inbounds for i in eachindex(w)
        w[i] > 0 && model[i] > nsig / sqrt(w[i]) && (src[i] = true)
    end
    valid = reshape(w .> 0, ny, nx)
    @inbounds for x in 1:nx, y in 1:ny
        src[y, x] || continue
        for xx in max(1, x - 1):min(nx, x + 1), yy in max(1, y - 1):min(ny, y + 1)
            valid[yy, xx] = false
        end
    end
    return valid
end

# `inv(H)` through a column-equilibrated, ridged Cholesky (the same `1e-12 * tr`
# ridge `_source_errors!` uses), or `nothing` when it fails.
function _eq_inv(H::AbstractMatrix{FT}) where {FT}
    s = sqrt.(diag(H))
    all(v -> isfinite(v) && v > 0, s) || return nothing
    Hn = H ./ (s .* s')
    tr = sum(diag(Hn))
    for k in axes(Hn, 1)
        Hn[k, k] += max(FT(1.0e-12), eps(FT)) * tr
    end
    F = cholesky!(Symmetric(Hn); check = false)
    issuccess(F) || return nothing
    return inv(F) ./ (s .* s')
end

"""
    _background_covariance_step!(model, fitter, fit, psf, plan, o, errs; move_positions = true)
        -> (; theta, errs, bkg)

The finalize step for `background_covariance = true`: per-source errors and one
Gauss-Newton step that account for correlated background structure, then a
re-render of `model` at the new parameters.

1. **Σ_B.**  The residual `data - model` is masked wherever a source's model
   exceeds half the pixel noise (dilated by one pixel), and
   [`Background._background_covariance`](@ref) fits the parametric background
   covariance `Σ_B(Δ) = a A_psf(Δ) + b exp(-|Δ|²/2ℓ²)` per `bkg_rms_box_size` mesh
   cell, at lags up to `±Lf = 2 max(3, ceil(0.75 FWHM))`, over a window of half-width
   `max(1.5 · bkg_rms_box_size, 2.5 Lf)`, with `ℓ` from the grid `2Lf × {1/3, …, 16/3}`.
   The fit depends on the PSF only, not on the core or `fit_rad`; each cell's `Σ_B`
   table is then built out to the `±2Rs` the core needs.  `A_psf` is the PSF
   autocorrelation ([`PSF._psf_acf`](@ref)), cropped at `max(fit_rad, Lf / 2)`.
2. **Per source**, over its full `fit_rad` stamp, in whitened form
   (`J̃ = sqrt(w) ∂m/∂θ` from `_finalize_derivatives!`, `r̃ = sqrt(w) (data - model)`):
   `Σ̃ = I + W^{1/2} Σ_B W^{1/2}` with `Σ_B` kept only for pixel pairs both within
   the Σ core of half-width `Rs = background_covariance_rad` about the anchor
   (the whole stamp at the default `Rs = fit_rad`).  That block is positive
   semidefinite, and it makes `Σ̃` block diagonal, so only the core needs a dense
   Cholesky.  The source's free parameters are solved for with neighbors held
   fixed, plus a pedestal over the whole stamp only when the fitter fits one itself (`_errors_include_pedestal`):
   - errors: the fitter's `errs` (neighbor-marginalized, under `W`) plus the
     increment `(J̃'Σ̃⁻¹J̃)⁻¹ - (J̃'J̃)⁻¹` on the diagonal, positive semidefinite
     since `Σ ⪰ N`.
   - step: `δ = (J̃'Σ̃⁻¹J̃)⁻¹ J̃'Σ̃⁻¹ r̃`, computed for every source from the
     same residual; position steps are capped at `max_step`, and dropped when
     `move_positions` is `false`.  A fitted pedestal is reported as `bkg`.
3. `model` is re-rendered at the new parameters.

No explicit pedestal is added: where the smooth term's `ℓ` is long compared with
the core, `Σ_B` is close to `b 1 1'` there, which marginalizes a core-wide
offset with prior variance `b`, so the local level is corrected where the
background is structured and left alone on a flat sky.  A free pedestal would
also absorb the wing light of an imperfect PSF model as background.

A source whose system is not positive definite keeps its parameters, errors and
`bkg`.
"""
function _background_covariance_step!(model::AbstractMatrix{FT}, fitter, fit, psf, plan::FitPlan, o, errs;
                                      move_positions::Bool = true) where {FT}
    ny, nx = size(model)
    # The step solves for exactly the fitter's own parameters: a pedestal column only
    # when the fitter fits one, so both terms of the error increment cover the same set.
    ped = _errors_include_pedestal(fitter)
    n, p = length(fit.catalog), plan.p
    q = p + ped
    geom = fit.geom
    S2 = geom.S2
    w = fit.w
    resid = fit.data .- vec(model)

    Rs = o.R_cov
    L = 2Rs   # the largest offset between two core pixels
    Lf = _sigma_b_fit_lags(o.psf_fwhm)
    box = o.bkg_rms_box_size
    # One autocorrelation table serves both the fit and the core's tables, so it reaches the
    # longer of the two lag ranges, and the profile is never cropped short of the fitted lags.
    prep = PSF._psf_acf(ConstructionBase.setproperties(psf, plan.fixed), max(L, Lf), max(o.R_fit, cld(Lf, 2)))
    bc = Background._background_covariance(reshape(resid, ny, nx), _covariance_valid(model, w, FT(0.5)),
        reshape(w, ny, nx), box, Lf, (y, x) -> PSF._psf_acf_at(prep, y, x);
        half_width = max(1.5 * box, 2.5 * Lf))

    core = [abs(geom.dy_off[mi]) <= Rs && abs(geom.dx_off[mi]) <= Rs for mi in 1:S2]
    ncmax = count(core)
    Jt = Matrix{FT}(undef, S2, p)
    Xc = Matrix{FT}(undef, ncmax, q)
    rc = Vector{FT}(undef, ncmax)
    sw_c = Vector{FT}(undef, ncmax)
    dy_c = Vector{Int}(undef, ncmax)
    dx_c = Vector{Int}(undef, ncmax)
    M = Matrix{FT}(undef, ncmax, ncmax)
    H = Matrix{FT}(undef, q, q)
    H0 = Matrix{FT}(undef, q, q)
    g = Vector{FT}(undef, q)
    xrow = Vector{FT}(undef, q)
    step_cols = move_positions ? (1:q) : [k for k in 1:q if k > p || plan.grad_col[k] == 3]

    # Every source in a mesh cell shares that cell's table.
    lag_cache = Dict{Int, Matrix{FT}}()
    theta = copy(fit.theta)
    y_err, x_err, flux_err = copy(errs.y_err), copy(errs.x_err), copy(errs.flux_err)
    bkg, bkg_err = copy(fit.catalog.bkg), copy(errs.bkg_err)
    for j in 1:n
        _finalize_derivatives!(Jt, fitter, fit, psf, plan, j)
        fill!(H, zero(FT)); fill!(H0, zero(FT)); fill!(g, zero(FT))
        nc = 0
        @inbounds for mi in 1:S2
            fi = geom.pixels[mi, j]
            fi == 0 && continue
            sw = sqrt(w[fi])
            for k in 1:p
                xrow[k] = Jt[mi, k]
            end
            ped && (xrow[q] = sw)
            r = sw * resid[fi]
            for c in 1:q, b in 1:q
                H0[b, c] += xrow[b] * xrow[c]
            end
            if core[mi]
                nc += 1
                for k in 1:q
                    Xc[nc, k] = xrow[k]
                end
                rc[nc], sw_c[nc], dy_c[nc], dx_c[nc] = r, sw, geom.dy_off[mi], geom.dx_off[mi]
            else
                for c in 1:q
                    g[c] += xrow[c] * r
                    for b in 1:q
                        H[b, c] += xrow[b] * xrow[c]
                    end
                end
            end
        end
        if nc > 0
            ay, ax = geom.anchor_y[j], geom.anchor_x[j]
            T = get!(() -> Background._sigma_b_lags(bc, ay, ax, L), lag_cache, Background._cell_id(bc, ay, ax))
            @inbounds for c in 1:nc, b in 1:nc
                M[b, c] = sw_c[b] * sw_c[c] * T[dy_c[b] - dy_c[c] + L + 1, dx_c[b] - dx_c[c] + L + 1] + (b == c)
            end
            F = cholesky!(Symmetric(view(M, 1:nc, 1:nc), :L); check = false)
            issuccess(F) || continue
            Zc = view(Xc, 1:nc, :)
            zr = view(rc, 1:nc)
            ldiv!(F.L, Zc)
            ldiv!(F.L, zr)
            mul!(H, Zc', Zc, one(FT), one(FT))
            mul!(g, Zc', zr, one(FT), one(FT))
        end
        C = _eq_inv(H)
        C0 = _eq_inv(H0)
        (C === nothing || C0 === nothing) && continue
        base = (j - 1) * p
        for k in 1:p
            gc = plan.grad_col[k]
            e = gc == 1 ? y_err : gc == 2 ? x_err : flux_err
            e[j] = sqrt(max(zero(FT), e[j]^2 + C[k, k] - C0[k, k]))
        end
        δ = if move_positions
            C * g
        else
            Cs = _eq_inv(H[step_cols, step_cols])
            Cs === nothing && continue
            d = zeros(FT, q)
            d[step_cols] .= Cs * g[step_cols]
            d
        end
        if move_positions && plan.k_y !== nothing && plan.k_x !== nothing
            st = hypot(δ[plan.k_y], δ[plan.k_x])
            st > o.max_step && (δ[plan.k_y] *= o.max_step / st; δ[plan.k_x] *= o.max_step / st)
        end
        for k in 1:p
            theta[base + k] += δ[k]
        end
        # `model` is pedestal-free, so the step's pedestal is the whole pedestal.
        if ped
            bkg[j] = δ[q]
            bkg_err[j] = sqrt(max(zero(FT), C[q, q]))
        end
    end

    _render_model!(vec(model), psf, plan.free_names_val, plan.fixed, theta, p, fit.model_R,
        geom.anchor_y, geom.anchor_x, ny, nx, trues(n), fit.render_buf, fit.render_scratch)
    return (; theta, errs = (; y_err, x_err, flux_err, bkg_err), bkg)
end

# Sub-view of a stamp rendered over `(yr_u, xr_u)` covering the inner box
# `(yr, xr)`, which must be contained in it.  Both boxes come from
# `_clamp_inds` on concentric ranges, so containment is structural.
function _inner_view(rend, yr_u::AbstractUnitRange, xr_u::AbstractUnitRange,
                     yr::AbstractUnitRange, xr::AbstractUnitRange)
    oy = first(yr) - first(yr_u) + 1
    ox = first(xr) - first(xr_u) + 1
    return view(rend, oy:(oy + length(yr) - 1), ox:(ox + length(xr) - 1))
end


# Per-source half of `finalize_multipass`: one render over the union of the
# diagnostics and morphology boxes, the goodness-of-fit diagnostics on the inner
# fit box, then the morphology on the `morph_hw` box.  `ctx` carries everything
# that does not vary with the source.
#
# A named function rather than the body of a `do` block inside
# `finalize_multipass`: the trailing `(; ...)` merge is constant-folded only when
# the optimizer sees a small enough unit, and inlined into the driver it fell
# back to a generic runtime `merge`, costing 42 allocations per source (measured
# at 54 MB over 11k sources, a 48% finalize slowdown).
function _finalize_source(ctx, m, j::Int, ay::Int, ax::Int, R_sub::Int, significance)
    FT = eltype(ctx.render_buf)
    image_bs, residual = ctx.image_bs, ctx.residual
    yr_u, xr_u = _clamp_inds((ay - ctx.R_u):(ay + ctx.R_u),
                             (ax - ctx.R_u):(ax + ctx.R_u), image_bs)
    rend = PSF.render!(ctx.render_buf, m, yr_u, xr_u, ctx.render_scratch)

    # We evaluate fit quality diagnostics on the same box the fit actually used,
    # `stamp_geometry`'s `anchor +- R_fit`. This runs before the
    # `bkg` pedestal comes off `rend`, since `_star_diagnostics!` expects the
    # rendered model with its pedestal and subtracts it itself.
    yr, xr = _clamp_inds((ay - ctx.R_fit):(ay + ctx.R_fit),
                         (ax - ctx.R_fit):(ax + ctx.R_fit), image_bs)
    if !isempty(yr) && !isempty(xr)
        ms = _inner_view(rend, yr_u, xr_u, yr, xr)
        gs = ctx.spread_kernel === nothing ? nothing :
            correlate!(view(ctx.g_stamp, axes(ms)...), ms, ctx.spread_kernel, :zero)
        rv = view(residual, yr, xr)
        if !iszero(m.bkg)
            # A free local pedestal belongs to this source's fit but never to the
            # rendered model, so the fit's own residual is `residual - bkg`.
            rv = view(ctx.resid_buf, 1:length(yr), 1:length(xr))
            rv .= view(residual, yr, xr) .- FT(m.bkg)
        end
        _star_diagnostics!(ctx.diag, j, m, view(image_bs, yr, xr), rv,
            ms, gs, view(ctx.fit_iv, yr, xr), ctx.p)
    end

    rend .-= FT(m.bkg)   # `rend` is now the noiseless reference source
    yr_m, xr_m = _clamp_inds((ay - ctx.morph_hw):(ay + ctx.morph_hw),
                             (ax - ctx.morph_hw):(ax + ctx.morph_hw), image_bs)
    rend_m = _inner_view(rend, yr_u, xr_u, yr_m, xr_m)
    nym, nxm = length(yr_m), length(xr_m)

    # Isolated cutout: this star added back into the all-sources-removed
    # residual.  Neighbor light is gone; neighbor *noise* is not.
    clean = view(ctx.clean_buf, 1:nym, 1:nxm)
    clean .= view(residual, yr_m, xr_m)
    # Add back only where this source's model was actually subtracted.  Past
    # `model_R` the star's own wings were never removed, so they are already in
    # `residual` and rendering further would double-count them.
    iy = intersect(yr_m, (ay - R_sub):(ay + R_sub))
    ix = intersect(xr_m, (ax - R_sub):(ax + R_sub))
    if !isempty(iy) && !isempty(ix)
        ry = (first(iy) - first(yr_m) + 1):(last(iy) - first(yr_m) + 1)
        rx = (first(ix) - first(xr_m) + 1):(last(ix) - first(xr_m) + 1)
        view(clean, ry, rx) .+= view(rend_m, ry, rx)
    end

    # Anchor on the brightest pixel within +-1 of the fit anchor: `centroid_poly`
    # fits a quadratic and needs a local maximum.  The search range is built from
    # the anchor, not from the running best, so the neighborhood cannot drift.
    ci = ay - first(yr_m) + 1
    cj = ax - first(xr_m) + 1
    i0, j0, best = ci, cj, FT(-Inf)
    for i in max(1, ci - 1):min(nym, ci + 1), k in max(1, cj - 1):min(nxm, cj + 1)
        v = clean[i, k]
        if isfinite(v) && v > best
            best, i0, j0 = v, i, k
        end
    end

    # `morph_half_width < R_fit` can clamp the box to nothing for a source whose
    # anchor drifted off the frame.  Everything below degenerates to `NaN` on an
    # empty cutout; only this reduction would throw.
    height = isempty(rend_m) ? FT(NaN) : maximum(rend_m)
    shapes = measure_star_shape_ref(clean, rend_m, i0, j0, height;
        inv_var = ctx.morph_w === nothing ? nothing : view(ctx.morph_w, yr_m, xr_m),
        sharp_half_width = ctx.sharp_hw, window = ctx.morph_window,
        y_offset = first(yr_m) - 1, x_offset = first(xr_m) - 1)
    return (;
        pixel = CartesianIndex(i0 + first(yr_m) - 1, j0 + first(xr_m) - 1),
        significance,
        flux = FT(m.flux),
        shapes...,
    )
end

"""
    finalize_multipass(fitter, image, psf, fit, bkg, plan, o, model,
                       spread_model_fwhm, n_failed, failure_msgs) -> MultiPassPhotResult

Turn the converged fit into the returned photometry: per-source errors from the
fitter's [`source_errors`](@ref), then one pass over `fit.catalog` computing both
the goodness-of-fit diagnostics and the morphology.  Only the errors depend on
the fitter.

Split out of the driver because it is one verb applied once, and because it is
the only part of the run that scales with the catalog rather than with the
image; keeping it here leaves the pass loop readable in one screen.
"""
function finalize_multipass(fitter::AbstractMultipassFitter, image, psf, fit, bkg, plan::FitPlan, o,
                            model, spread_model_fwhm, n_failed, failure_msgs)
    catalog = fit.catalog
    FT = eltype(catalog.y)
    ny, nx = size(image)
    n_src = length(catalog)
    p = plan.p
    errs = source_errors(fitter, fit, psf, plan)
    theta, bkg_src = fit.theta, catalog.bkg
    if o.background_covariance
        lpi = _background_covariance_step!(model, fitter, fit, psf, plan, o, errs;
            move_positions = !o.freeze_positions_final)
        theta, errs, bkg_src = lpi.theta, lpi.errs, lpi.bkg
    end

    # --- per-source diagnostics and morphology ---
    image_bs = reshape(fit.data, ny, nx)
    diag = _diagnostic_sinks(FT, n_src)

    residual = image_bs .- model
    fit_iv = reshape(fit.w, ny, nx)
    # Background-only weights, not source-inclusive.
    # Inverse-variance weighting is right for estimating a mean and wrong for
    # weighting a moment.  Where the variance tracks the signal, `1/var` is the
    # *anti*-matched filter -- it downweights the core by the source's own
    # Poisson term, and for a bright star it inverts the weight profile
    # entirely, so the moment sum measures the square cutout's geometry instead
    # of the source's. The wings are where the star/galaxy signal lives,
    # but the way to weight them up is a profile (Gaussian) window, not `1/var`.
    #
    # These stay the variance of the *data* even though the morphology runs on
    # neighbor-subtracted cutouts: removing a neighbor's model removes its
    # signal, not the Poisson noise of the photons it contributed.  `inv_var`'s
    # mask reaches here for free -- `detect_inv_var` is already zeroed wherever
    # the caller's map is.
    morph_iv = bkg.detect_inv_var
    morph_hw = o.morph_half_width

    # The PSF's Gaussian-effective width, used for the `spread_model` reference disk
    # (unless overridden by `spread_model_fwhm`), the SHARP footprint,
    # and the Gaussian-windowed morphological moments.
    psf_fwhm = o.psf_fwhm
    spread_fwhm = spread_model_fwhm === nothing ? psf_fwhm : FT(spread_model_fwhm)
    # Resolved to tuple form once, which stops `correlate!` re-running its
    # separability test -- an SVD for a matrix kernel -- on every source
    spread_kernel = isfinite(spread_fwhm) && spread_fwhm > 0 ?
        _canonicalize(_exp_disk_kernel_bandlimited(spread_fwhm, FT; half = o.R_fit)) : nothing
    # DAOPHOT's SHARP footprint scales with the PSF, not with the detection
    # kernel, and not with `spread_fwhm`, which the user may override.
    sharp_hw = _sharp_half_width(psf_fwhm)
    # Aperture-moment window, matched to the PSF to maximize sensitivity 
    # to small departures from the PSF (see `GaussianWindow`).
    # Built once: the tables are indexed by integer offset from the anchor,
    # so every source reuses them.
    morph_window = _morph_window(psf_fwhm)

    # One render per source over the union of the diagnostics and morphology
    # boxes.  Both are centered on the fit anchor: the diagnostics box has to be
    # the one the fit minimized over, and centering the morphology box anywhere
    # else would slide it off the footprint this source's model was subtracted
    # over.
    S_fit = 2 * o.R_fit + 1
    R_u = max(o.R_fit, morph_hw)
    S_u = 2 * R_u + 1
    render_buf = Matrix{FT}(undef, S_u, S_u)
    # Sized for the union box rather than reusing `fit.render_scratch`, which is
    # built for the largest *model* box and need not cover `morph_half_width`.
    render_scratch = PSF._render_scratch(psf, S_u, FT)
    g_stamp = Matrix{FT}(undef, S_fit, S_fit)
    resid_buf = Matrix{FT}(undef, S_fit, S_fit)
    clean_buf = Matrix{FT}(undef, S_u, S_u)

    # Loop-invariant context, bundled so the per-source worker takes a readable
    # argument list.
    ctx = (; image_bs, residual, fit_iv, morph_w = morph_iv, render_buf, render_scratch,
             g_stamp, resid_buf, clean_buf, spread_kernel, R_fit = o.R_fit, R_u, morph_hw,
             sharp_hw, morph_window, p = n_free_per_source(fitter, plan), diag)
    rows = map(1:n_src) do j
        m = PSF.model_from_vector(psf, plan.free_names_val,
                                  view(theta, (j - 1) * p + 1:j * p), plan.fixed)
        # A per-source pedestal is zero unless the fitter fits one locally.
        iszero(bkg_src[j]) || (m = ConstructionBase.setproperties(m, (; bkg = bkg_src[j])))
        _finalize_source(ctx, m, j, fit.geom.anchor_y[j], fit.geom.anchor_x[j],
                         fit.model_R[j], FT(catalog.flux_snr[j]))
    end
    # Converting `rows` to a StructArray makes the memory backing struct-of-arrays, so
    # entries like `morphology.sharpness` are plain Vectors in memory, which makes
    # building tables simpler and more efficient.  `unwrap` recurses into the nested blocks
    # (`core`, `aperture`, `psf_ref`) so those become Vectors too; without it only the top
    # level is split and `morphology.core.compactness_core` fails.  Indexing still
    # returns the original row, so `morphology[j]` is unchanged.
    morphology = StructArray(rows; unwrap = t -> t <: NamedTuple)

    # `pass_weights` zeroes `data` wherever `image - background` is not finite, so
    # `residual` is finite at those pixels rather than absent. This is required by the
    # loop above, since `_moments2` guards on the weight and not on the value
    # and one `NaN` would poison every cutout touching it.  But the returned residual is
    # must not report a value where there was no datum, so those pixels are restored now
    # that the loop is done.
    @inbounds for i in eachindex(residual)
        d = FT(image[i]) - bkg.background[i]
        isfinite(d) || (residual[i] = d - model[i])
    end

    y, x, flux = copy(catalog.y), copy(catalog.x), copy(catalog.flux)
    if theta !== fit.theta
        for j in eachindex(y), k in 1:p
            v = theta[(j - 1) * p + k]
            gc = plan.grad_col[k]
            gc == 1 ? (y[j] = v) : gc == 2 ? (x[j] = v) : (flux[j] = v)
        end
    end
    return MultiPassPhotResult(
        y, x, errs.y_err, errs.x_err, flux, errs.flux_err,
        copy(bkg_src), errs.bkg_err, diag.chisq, diag.qfit,
        diag.qfit_expected, diag.qfit_z, diag.crowding, diag.spread_model,
        diag.spread_model_err, n_failed, failure_msgs, residual, morphology)
end


"""
    to_table(result; extra...) → StructArray

Flatten the return of [`fit_all_stars_multipass`](@ref) or
[`fit_all_stars_simultaneous_multipass`](@ref) into a plain columnar table with one
row per source in catalog order.  This is intended to be what you write to disk,
as opposed to `result` itself, which is a deep nested schema containing more detailed
information useful for diagnosing issues but not typically worth saving.

The returned `StructArray` satisfies the Tables.jl interface, so it can be passed
directly to any output sink (Parquet2.jl, CSV.jl, HDF5.jl, etc.), and `getcolumn`
hands back the underlying `Vector` with no copy.

# Arguments
- `result`: the full `NamedTuple` returned by either multipass fitter.

# Keyword arguments
- `extra...`: additional columns to append, each a vector as long as the catalog.
  They are added after the built-in columns, in the order given, and are stored by
  reference like the rest.  This is the intended way to carry derived quantities the
  package cannot compute itself, such as calibrated magnitudes, crossmatch
  identifiers or user flags, into the same table.  A name matching a built-in column
  *replaces* it and emits a warning to ensure you do not replace built-in columns
  unintentionally.  This can be used to rewrite `flux` and
  `flux_err` in calibrated units, if desired.  A vector of the wrong
  length raises an error from `StructArray`.

# Returns

A `StructArray` of 33 columns, plus any passed through `extra`.  Positions, fluxes
and goodness-of-fit statistics
are copied through unchanged from [`MultiPassPhotResult`](@ref); see that docstring
for their definitions.

- `y`, `x`, `y_err`, `x_err`: fitted centroid and its 1-sigma errors.  These are
  the PSF-fit positions; the quadratic-fit and center-of-mass centroids that
  `morphology` also carries are not included.
- `flux`, `flux_err`, `bkg`, `bkg_err`: fitted flux and local pedestal, if any.
- `pass_number::Vector{Int}`: the pass that first detected each source.
- `significance`: detection signal-to-noise, the statistic pruning acts on.
- `chisq`, `qfit`, `qfit_expected`, `qfit_z`, `crowding`, `spread_model`,
  `spread_model_err`: goodness-of-fit and blend diagnostics.

The morphology columns are **PSF-referenced**; each statistic is combined with the
same measurement made on a noiseless render of that source's own model, canceling
the phase and PSF-width dependence of the parameters, making a fixed threshold
portable between images.  The right combination differs by statistic, so it is applied
here rather than left to the caller.  See "PSF-normalized statistics" in the Centroid
Refinement and Morphology manual page.

Ratios, `value / reference`, which read 1 for a PSF-like source:

- `sharpness`, `sharpness_err`
- `curvature_core`, `curvature_core_err`: from `normalized_curvature`.
- `compactness_core`, `compactness_core_err`
- `compactness_aperture`, `compactness_aperture_err`

Differences, `value - reference`, which read 0 for a PSF-like source.  The
ellipticity components are signed and pass through zero, so a ratio would be
unbounded for a round PSF:

- `ellipticity1_core`, `ellipticity2_core`: no errors, `centroid_poly` does not
  report them for the core ellipticities.
- `ellipticity1_aperture`, `ellipticity1_aperture_err`
- `ellipticity2_aperture`, `ellipticity2_aperture_err`

Already reference-corrected by [`measure_star_shape_ref`](@ref) and copied through as-is:

- `ellipticity_sq_resid`, `ellipticity_sq_resid_err`

Each error follows its own value through that combination: a difference leaves the
error alone, since the reference is noiseless and adds no variance, while a ratio
divides it by the same reference.  So every `value ± err` pair here is consistent,
and the fractional error is preserved exactly.

!!! note "Ratio columns can diverge"
    The references are measured, not assumed, and `normalized_curvature` in
    particular is signed and can cross zero.  Where it approaches zero the ratio
    and its error both blow up.  This is real information about a pathological
    source rather than a numerical artifact, so it is not clipped; check the tails
    before cutting on these columns.

The columns copied through unchanged alias `result`'s own vectors rather than
copying them, so mutating one in place is visible in `result`.  The morphology
columns are freshly allocated by the combination above.

Throws an `ArgumentError` if the run finished with no sources, since `morphology`
has no columns to read in that case.

# Examples
```julia
res = fit_all_stars_simultaneous_multipass(image, psf, fwhm)
tbl = to_table(res)
tbl.sharpness            # a Vector, no copy
tbl[1]                   # the first source as a flat NamedTuple
count(<(1.2), tbl.sharpness)

# append derived columns the package cannot compute itself
tbl = to_table(res; ABmag = mags, ABmag_err = mag_errs)
```
"""
function to_table(result; extra...)
    phot = result.phot
    morph = phot.morphology
    isempty(morph) &&
        throw(ArgumentError("`result` has no sources, so `morphology` carries no columns " *
                            "to build a table from; guard with `isempty(result.phot.y)`"))
    # Nested blocks are unwrapped in the `StructArray`, so these are Vectors already
    # and naming them copies nothing.  `psf_ref` mirrors the absolute blocks field for
    # field, which is what lets each statistic pair with its own reference.
    core, aper = morph.core, morph.aperture
    cr, ar = morph.psf_ref.core, morph.psf_ref.aperture
    cols = (;
        # Position and photometry
        y = phot.y, x = phot.x, y_err = phot.y_err, x_err = phot.x_err,
        flux = phot.flux, flux_err = phot.flux_err,
        bkg = phot.bkg, bkg_err = phot.bkg_err,
        pass_number = result.pass_number, significance = morph.significance,
        # Goodness of fit
        chisq = phot.chisq, qfit = phot.qfit, qfit_expected = phot.qfit_expected,
        qfit_z = phot.qfit_z, crowding = phot.crowding,
        spread_model = phot.spread_model, spread_model_err = phot.spread_model_err,
        # PSF-referenced morphology.  Concentration measures take a ratio, the signed
        # ellipticity components a difference, and each error follows its own value:
        # a ratio divides the error by the same reference, a difference leaves it alone.
        sharpness = morph.sharpness ./ morph.psf_ref.sharpness,
        sharpness_err = morph.sharpness_err ./ morph.psf_ref.sharpness,
        curvature_core = core.normalized_curvature ./ cr.normalized_curvature,
        curvature_core_err = core.normalized_curvature_err ./ cr.normalized_curvature,
        compactness_core = core.compactness_core ./ cr.compactness_core,
        compactness_core_err = core.compactness_core_err ./ cr.compactness_core,
        compactness_aperture = aper.compactness_aperture ./ ar.compactness_aperture,
        compactness_aperture_err = aper.compactness_aperture_err ./ ar.compactness_aperture,
        ellipticity1_core = core.ellipticity1_core .- cr.ellipticity1_core,
        ellipticity2_core = core.ellipticity2_core .- cr.ellipticity2_core,
        ellipticity1_aperture = aper.ellipticity1_aperture .- ar.ellipticity1_aperture,
        ellipticity1_aperture_err = aper.ellipticity1_aperture_err,
        ellipticity2_aperture = aper.ellipticity2_aperture .- ar.ellipticity2_aperture,
        ellipticity2_aperture_err = aper.ellipticity2_aperture_err,
        # Already PSF-referenced by `measure_star_shape_ref`, which is why this one is
        # not rebuilt from its components: the debiasing is not a ratio or a difference.
        ellipticity_sq_resid = morph.ellipticity_sq_resid,
        ellipticity_sq_resid_err = morph.ellipticity_sq_resid_err,
    )
    # `merge` would silently drop the built-in, which is occasionally what the caller
    # wants (e.g. rewriting `flux` in calibrated units), so warn rather than throw.
    for k in keys(extra)
        haskey(cols, k) && @warn "`to_table` extra column `$k` replaces the built-in " *
            "column of the same name"
    end
    # `StructArray` raises on any length or shape mismatch among the columns, so
    # `extra` needs no separate size check here.
    return StructArray(merge(cols, values(extra)))
end